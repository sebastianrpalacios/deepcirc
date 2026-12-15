import networkx as nx
import pickle
from dgd.utils.utils5 import calculate_truth_table_v2
from pathlib import Path
from IPython.display import display, Markdown
import os
import subprocess
from datetime import datetime
from dgd.utils.hdl import *
import re
import shutil
import io, contextlib
from tqdm.notebook import tqdm
import glob

REPO_ROOT = Path(__file__).resolve().parents[1]  
ABC_PATH = REPO_ROOT / "libs" / "abc" / "abc"
AIGTOAIG_PATH = REPO_ROOT / "libs" / "aiger" / "aigtoaig"  

def graph_to_list(G):
    num_nodes = G.number_of_nodes()    
    edges = list(G.edges())    
    node_attrs = {node: G.nodes[node].get('type', None) for node in G.nodes()}    
    return [num_nodes, edges, node_attrs]

def parse_symbol_names(lines, num_inputs, num_outputs):
    input_names = {}
    output_names = {}    
    start_index = 1 + num_inputs + num_outputs  
    for line in lines[start_index:]:
        if line.startswith('c'):  
            break
        if line.startswith('i'):  
            parts = line.strip().split()
            if len(parts) >= 2:
                index = int(parts[0][1:])  
                name = parts[1]
                input_names[index] = name
        elif line.startswith('o'): 
            parts = line.strip().split()
            if len(parts) >= 2:
                index = int(parts[0][1:])  
                name = parts[1]
                output_names[index] = name                
    return input_names, output_names

def save_graph_pickle(G, filename):
    graph_list = graph_to_list(G)
    with open(filename, 'wb') as f:
        pickle.dump(graph_list, f)

def rename_nodes_to_integers(G, preferred_input_order=None):
    new_G = nx.DiGraph()

    input_nodes = [node for node in G.nodes()
                   if G.nodes[node].get('type') == 'input']

    if preferred_input_order is not None:
        ordered_inputs = [name for name in preferred_input_order if name in input_nodes]

        missing = set(input_nodes) - set(ordered_inputs)
        if missing:
            print(f"Warning: the following input nodes are in the graph but not in preferred_input_order: {missing}")
        input_nodes = ordered_inputs
    else:
        input_nodes.sort()

    other_nodes = [node for node in G.nodes()
                   if G.nodes[node].get('type') != 'input']

    mapping = {}
    counter = 0

    for node in input_nodes:
        mapping[node] = counter
        counter += 1

    for node in other_nodes:
        mapping[node] = counter
        counter += 1

    for old_name, new_name in mapping.items():
        new_G.add_node(new_name, **G.nodes[old_name])

    for u, v in G.edges():
        new_G.add_edge(mapping[u], mapping[v])

    return new_G, mapping


def analyze_graph_structure(G):

    analysis = {
        'total_nodes': G.number_of_nodes(),
        'total_edges': G.number_of_edges(),
        'input_nodes': len([n for n, attr in G.nodes(data=True) if attr.get('type') == 'input']),
        'output_nodes': len([n for n, attr in G.nodes(data=True) if attr.get('type') == 'output']),
        'internal_nodes': len([n for n, attr in G.nodes(data=True) if attr.get('type') not in ['input', 'output']]),
        'is_dag': nx.is_directed_acyclic_graph(G)
    }
    return analysis

def cleanup_graph_attributes(G):
    new_G = nx.DiGraph()    
    
    for node in G.nodes():
        new_G.add_node(node)
    
    for u, v in G.edges():
        new_G.add_edge(u, v)

    source_nodes = [node for node in new_G.nodes() if new_G.in_degree(node) == 0]   
    sink_nodes = [node for node in new_G.nodes() if new_G.out_degree(node) == 0]
    
    for node in source_nodes:
        new_G.nodes[node]['type'] = 'input'
    
    for node in sink_nodes:
        new_G.nodes[node]['type'] = 'output'    
    return new_G

def simplify_consecutive_inverters(G):

    new_G = G.copy()
    simplified = True
    
    while simplified:
        simplified = False
        inverter_nodes = [node for node, attrs in new_G.nodes(data=True) 
                         if attrs.get('type') == 'inverter']
        
        for inv_node in inverter_nodes:
            predecessors = list(new_G.predecessors(inv_node))
            successors = list(new_G.successors(inv_node))
            
            if len(predecessors) != 1 or len(successors) != 1:
                continue
            
            pred = predecessors[0]
            succ = successors[0]
            
            if new_G.nodes[succ].get('type') == 'inverter':
                final_successors = list(new_G.successors(succ))
                if len(final_successors) == 1:
                    final_succ = final_successors[0]
                    
                    new_G.add_edge(pred, final_succ)
                    new_G.remove_node(inv_node)
                    new_G.remove_node(succ)
                    simplified = True
                    break  
    
    return new_G

def convert_aig_to_nig(G):
    new_G = G.copy()
    
    and_gates = []
    for node, attrs in G.nodes(data=True):
        if attrs.get('type') == 'gate':
            incoming_edges = list(G.in_edges(node))
            if len(incoming_edges) == 2:
                and_gates.append((node, incoming_edges))
    
    inv_counter = 0
    
    for gate_node, incoming_edges in and_gates:
        for edge in incoming_edges:
            source, target = edge
            
            inv_node = f"nor_inv{inv_counter}"
            inv_counter += 1
            
            new_G.add_node(inv_node, type='inverter', subtype='nor_input')
            
            new_G.remove_edge(source, target)
            
            new_G.add_edge(source, inv_node)
            new_G.add_edge(inv_node, target)
            
        new_G.nodes[gate_node]['gate_type'] = 'nor'
    
    return new_G

def aiger_to_networkx(file_path):
    G = nx.DiGraph()
    
    with open(file_path, 'r') as file:
        lines = file.readlines()
        
    if not lines:
        raise ValueError(f"The file {file_path} is empty or could not be read.")

    header = lines[0].strip().split()
    if len(header) < 6 or not header[0].startswith('aag'):
        raise ValueError("Invalid AIGER header format")
        
    M = int(header[1])  
    I = int(header[2])  
    L = int(header[3])  
    O = int(header[4])  
    A = int(header[5])  

    input_names, output_names = parse_symbol_names(lines, I, O)

    var_to_node = {}
    current_line = 1

    input_vars = []
    for i in range(I):
        input_val = int(lines[current_line + i].strip())
        input_var = input_val // 2
        input_vars.append(input_var)

        node_id = input_names.get(i, f"i{i}")
        G.add_node(node_id, type='input', aiger_var=input_var)
        var_to_node[input_var] = node_id
    
    current_line += I

    output_connections = []
    for i in range(O):
        output_val = int(lines[current_line + i].strip())
        output_var = output_val // 2
        output_is_inverted = (output_val % 2 == 1)
        node_id = output_names.get(i, f"o{i}")
        G.add_node(node_id, type='output')
        output_connections.append((output_var, output_is_inverted, node_id))

    current_line += O

    for i in range(A):
        line = lines[current_line + i].strip()
        if line.startswith('c'):
            break
            
        parts = line.split()
        if len(parts) != 3:
            continue
            
        gate_val, in1_val, in2_val = map(int, parts)
        
        gate_var = gate_val // 2
        node_id = f"g{i}"
        G.add_node(node_id, type='gate', aiger_var=gate_var)
        var_to_node[gate_var] = node_id
        
        in1_var = in1_val // 2
        in2_var = in2_val // 2
        in1_is_inverted = (in1_val % 2 == 1)
        in2_is_inverted = (in2_val % 2 == 1)
        
        if in1_var in var_to_node:
            G.add_edge(var_to_node[in1_var], node_id, inverted=in1_is_inverted)
        if in2_var in var_to_node:
            G.add_edge(var_to_node[in2_var], node_id, inverted=in2_is_inverted)

    for output_var, is_inverted, output_node in output_connections:
        if output_var in var_to_node:
            G.add_edge(var_to_node[output_var], output_node, inverted=is_inverted)

    return G, var_to_node

def replace_inverted_edges(G):

    new_G = nx.DiGraph()
    
    for node, attrs in G.nodes(data=True):
        new_G.add_node(node, **attrs)
    
    inv_counter = 0
    
    for u, v, data in G.edges(data=True):
        if data.get('inverted', False):
            inv_node = f"inv{inv_counter}"
            new_G.add_node(inv_node, type='inverter')
            inv_counter += 1
            
            new_G.add_edge(u, inv_node, inverted=False)
            new_G.add_edge(inv_node, v, inverted=False)
        else:
            new_G.add_edge(u, v, **data)    
    return new_G

def verilog_to_sop_variable_input(input_filename, output_filename="output.v"):
    
    with open(input_filename, 'r') as file:
        verilog_code = file.read()
    
    module_name_match = re.search(r"module\s+([a-zA-Z0-9_]+)\s*\(", verilog_code)
    if not module_name_match:
        raise ValueError("Module name not found in the input Verilog file.")
    module_name = module_name_match.group(1)
    
    case_inputs_match = re.search(r"case\s*\(\{\s*([^}]+)\}\)", verilog_code)
    if not case_inputs_match:
        raise ValueError("Could not find a 'case({ ... })' statement in the Verilog code.")
    
    input_names = [inp.strip() for inp in case_inputs_match.group(1).split(',')]
    N = len(input_names)  
    
    pattern = rf"{N}'b([01]{{{N}}}):\s*\{{?Y\}}?\s*=\s*1'b([01]);"
    case_statements = re.findall(pattern, verilog_code)
    
    if not case_statements:
        raise ValueError(
            f"No lines of the form {N}'bxxxx: Y=1'bx found. "
            "Check that N matches the number of inputs in case."
        )
    
    truth_table = []
    for bits, outbit in case_statements:
        row = {}
        for i, name in enumerate(input_names):
            row[name] = int(bits[i])
        row['Y'] = int(outbit)
        truth_table.append(row)
    
    sop_terms = []
    for row in truth_table:
        if row['Y'] == 1:
            product_parts = []
            for name in input_names:
                if row[name] == 1:
                    product_parts.append(name)
                else:
                    product_parts.append(f"~{name}")
            term = f"({' & '.join(product_parts)})"
            sop_terms.append(term)
    
    if sop_terms:
        sop_expression = " | ".join(sop_terms)
    else:
        sop_expression = "1'b0"  
    
    inputs_decl = ", ".join(input_names)
    
    verilog_sop_code = (
        f"module {module_name}(Y, {inputs_decl});\n"
        f"  input {inputs_decl};\n"
        "  output Y;\n"
        f"  assign Y = {sop_expression};\n"
        "endmodule\n"
    )
    
    with open(output_filename, "w") as file:
        file.write(verilog_sop_code)
    
    print(
        f"SOP Verilog code written to {output_filename} with module name '{module_name}'. "
        f"Detected {N} inputs: {input_names}"
    )

def convert_verilog_to_aig(input_folder, abc_path="~/abc/abc", output_folder=None):
    
    abc_path = os.path.expanduser(abc_path)
    
    if output_folder is None:
        output_folder = input_folder
    else:
        os.makedirs(output_folder, exist_ok=True)

    verilog_files = glob.glob(os.path.join(input_folder, "*.v"))
    total_files = len(verilog_files)
    print(f"Total number of verilog files: {total_files}")
    
    failed_files = []

    for v_file in tqdm(verilog_files, desc="Processing Verilog Files", unit="file"):
        try:
            with open(v_file, "r") as f:
                f.read(10)
        except Exception as e:
            print(f"Warning: Could not read file {v_file}: {e}")
            failed_files.append(v_file)
            continue  

        base_name = os.path.basename(v_file)
        name_no_ext = os.path.splitext(base_name)[0]
        output_file = os.path.join(output_folder, f"{name_no_ext}.aig")
        
        command = f'{abc_path} -c "read_verilog \\"{v_file}\\"; strash; write_aiger -s \\"{output_file}\\""'
        
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"Converted {v_file} to {output_file}")
        else:
            print(f"Error converting {v_file}: {result.stderr}")
            failed_files.append(v_file)
    
    if failed_files:
        print("\nThe following files could not be found, opened, or converted:")
        for file in failed_files:
            print(file)

def sop_then_aig_reuse_convert_verilog_to_aig(
    input_filename,
    abc_path="~/abc/abc",
    output_root=None,   
    final_dir_same_as_root = True
):
    input_filename = os.path.abspath(os.path.expanduser(input_filename))    
    base = os.path.splitext(os.path.basename(input_filename))[0]

    if output_root is None:
        output_root = os.path.dirname(input_filename)

    output_root = os.path.abspath(os.path.expanduser(output_root))


    if final_dir_same_as_root:
        final_dir = output_root
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_dir = os.path.join(output_root, f"NIG_seed_{stamp}")        
    
    os.makedirs(final_dir, exist_ok=True)

    sop_v_path = os.path.join(final_dir, f"{base}.v")
    verilog_to_sop_variable_input(input_filename, output_filename=sop_v_path)

    convert_verilog_to_aig(
        input_folder=final_dir,
        abc_path=abc_path,
        output_folder=final_dir
    )

    expected_aig = os.path.join(final_dir, f"{base}.aig")

    return {
        "final_dir": final_dir,
        "sop_verilog": sop_v_path,
        "aig": expected_aig,
        "aig_exists": os.path.exists(expected_aig),
    }


def verilog_to_nig(input_filename, output_folder, abc_path = ABC_PATH, aigtoaig_path = AIGTOAIG_PATH):

    input_filename = os.path.abspath(os.path.expanduser(input_filename))
    output_folder = os.path.abspath(os.path.expanduser(output_folder))
    abc_path = os.path.abspath(os.path.expanduser(abc_path))
    aigtoaig_path = os.path.abspath(os.path.expanduser(aigtoaig_path))

    os.makedirs(output_folder, exist_ok=True)

    res = sop_then_aig_reuse_convert_verilog_to_aig(
        input_filename=input_filename,
        abc_path=abc_path,
        output_root=output_folder,
    )

    print(res)

    aig_in = os.path.abspath(os.path.expanduser(res["aig"]))
    out_folder = os.path.abspath(os.path.expanduser(res["final_dir"]))
    os.makedirs(out_folder, exist_ok=True)

    aig_out = os.path.join(out_folder, "TEST.aig")

    command = (
        f'"{abc_path}" -c '
        f'"read_aiger \\"{aig_in}\\"; '
        f'print_stats; '
        f'write_aiger -s \\"{aig_out}\\""'
    )

    result = subprocess.run(command, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        tqdm.write("ABC failed!")
        tqdm.write(result.stderr if result.stderr else result.stdout)
        raise RuntimeError("ABC failed; see stdout/stderr above.")
    else:
        stdout_content = result.stdout

        match = re.search(r'\band\s*=\s*(\d+)', stdout_content)
        if match:
            num_and_nodes = int(match.group(1))
            tqdm.write(f"Number of AND nodes: {num_and_nodes}")

            with open(os.path.join(out_folder, "num_and_nodes.txt"), "w") as f:
                f.write(str(num_and_nodes))
        else:
            tqdm.write("Number of AND nodes could not be found.")

    print("Loaded AIG:", aig_in)
    print("Wrote AIG:", aig_out)

    aig_in = res["aig"]
    aig_in = os.path.abspath(os.path.expanduser(aig_in))
    aag_out = os.path.splitext(aig_in)[0] + ".aag"

    cmd = f'"{aigtoaig_path}" "{aig_in}" "{aag_out}"'
    res_aig2aag = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if res_aig2aag.returncode != 0:
        print("aigtoaig failed!")
        print("STDERR:\n", res_aig2aag.stderr)
        print("STDOUT:\n", res_aig2aag.stdout)
        raise RuntimeError("aigtoaig failed; see stdout/stderr above.")
    else:
        print("Wrote:", aag_out)

    verilog_text = Path(input_filename).read_text()

    m = re.search(r"case\s*\(\{\s*([^}]+)\}\s*\)", verilog_text)
    if not m:
        raise ValueError(f"Could not find case({{ ... }}) in {input_filename}")

    input_names = [s.strip() for s in m.group(1).split(",") if s.strip()]
    expected_num_inputs = len(input_names)
    print(f"expected_num_inputs is {expected_num_inputs}")

    start_file_path = aag_out

    G, var_mapping = aiger_to_networkx(start_file_path)
    G_with_inverters = replace_inverted_edges(G)
    G_nig = convert_aig_to_nig(G_with_inverters)
    G_nig_simplified = simplify_consecutive_inverters(G_nig)

    G_final = cleanup_graph_attributes(G_nig_simplified)

    analysis = analyze_graph_structure(G_final)
    num_of_inputs = analysis["input_nodes"]

    if num_of_inputs != expected_num_inputs:
        msg = (
            f"Number of inputs ({num_of_inputs}) does not match expected "
            f"({expected_num_inputs}). Circuit not supported."
        )
        tqdm.write(msg)
        raise ValueError(msg)

    G_renamed, mapping = rename_nodes_to_integers(G_final, preferred_input_order=input_names)

    out_dir = os.path.dirname(os.path.abspath(os.path.expanduser(aag_out)))
    base = os.path.splitext(os.path.basename(aag_out))[0]

    out_path = os.path.join(out_dir, f"{base}_NIG_unoptimized.pkl")
    save_graph_pickle(G_renamed, out_path)

    tqdm.write(f"Saved: {out_path}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(out_dir, f"{base}_verilog_vs_truth_table_{stamp}.log")

    verilog_text = Path(input_filename).read_text()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tt_ret = calculate_truth_table_v2(G_renamed)
    printed_tt = buf.getvalue().strip()

    if printed_tt:
        truth_table_text = printed_tt
    elif tt_ret is not None:
        try:
            truth_table_text = tt_ret.to_string(index=False)
        except Exception:
            truth_table_text = str(tt_ret)
    else:
        truth_table_text = ("Warning: calculate_truth_table_v2 produced no output.")

    pairs = re.findall(r"\(([^)]+)\)\s*:\s*\(([^)]+)\)", truth_table_text)
    if pairs:
        stacked_lines = []
        for ins_str, outs_str in pairs:
             ins_bits = ", ".join(x.strip() for x in ins_str.split(","))
             outs_bits = ", ".join(
                 x.strip() for x in outs_str.split(",") if x.strip() != ""
             )
             stacked_lines.append(f"({ins_bits}) -> ({outs_bits})")
        truth_table_text = "\n".join(stacked_lines)

    verilog_pairs = re.findall(
        r"(\d+)'b([01]+)\s*:\s*\{?\s*Y\s*\}?\s*=\s*1'b([01])\s*;",
        verilog_text,
    )

    verilog_tt = {}
    if verilog_pairs:
        N_verilog = int(verilog_pairs[0][0])
        for N_str, bits, y in verilog_pairs:
            if len(bits) != int(N_str):
                continue
            verilog_tt[tuple(int(b) for b in bits)] = int(y)
    else:
        N_verilog = None

    computed_tt = {}
    computed_pairs = re.findall(
        r"\(\s*([0-9,\s]+)\s*\)\s*->\s*\(\s*([0-9,\s]+)\s*\)",
        truth_table_text,
    )

    if computed_pairs:
        for ins_str, outs_str in computed_pairs:
            ins = tuple(
                int(x.strip()) for x in ins_str.split(",") if x.strip() != ""
            )
            outs = [x.strip() for x in outs_str.split(",") if x.strip() != ""]
            if len(outs) == 0:
                continue
            computed_tt[ins] = int(outs[0])
    else:
        raw_pairs = re.findall(
            r"\(([^)]+)\)\s*:\s*\(([^)]+)\)",
            truth_table_text,
        )
        for ins_str, outs_str in raw_pairs:
            ins = tuple(
                int(x.strip()) for x in ins_str.split(",") if x.strip() != ""
            )
            out0 = outs_str.split(",")[0].strip()
            if out0 != "":
                computed_tt[ins] = int(out0)

    keys_union = set(verilog_tt.keys()) | set(computed_tt.keys())
    mismatches = []
    missing_in_verilog = []
    missing_in_computed = []

    for k in sorted(keys_union):
        if k not in verilog_tt:
            missing_in_verilog.append(k)
            continue
        if k not in computed_tt:
            missing_in_computed.append(k)
            continue
        if verilog_tt[k] != computed_tt[k]:
            mismatches.append((k, verilog_tt[k], computed_tt[k]))

    match_ok = (
        len(mismatches) == 0
        and len(missing_in_verilog) == 0
        and len(missing_in_computed) == 0
    )

    check_lines = []
    check_lines.append(f"CHECK RESULT: {'MATCH' if match_ok else 'MISMATCH'}")
    check_lines.append(f"Verilog rows parsed: {len(verilog_tt)}")
    check_lines.append(f"Computed rows parsed: {len(computed_tt)}")
    if N_verilog is not None:
        check_lines.append(f"Verilog N (from case items): {N_verilog}")
    check_lines.append(f"Mismatched rows: {len(mismatches)}")
    check_lines.append(f"Missing rows in Verilog: {len(missing_in_verilog)}")
    check_lines.append(
        f"Missing rows in computed table: {len(missing_in_computed)}"
    )

    max_show = 10
    if mismatches:
        check_lines.append(
            "\nExamples of mismatches (input -> verilog vs computed):"
        )
        for k, v_y, c_y in mismatches[:max_show]:
            check_lines.append(f"  {k} -> {v_y} vs {c_y}")

    if missing_in_verilog:
        check_lines.append("\nExamples missing in Verilog:")
        for k in missing_in_verilog[:max_show]:
            check_lines.append(f"  {k}")

    if missing_in_computed:
        check_lines.append("\nExamples missing in computed:")
        for k in missing_in_computed[:max_show]:
            check_lines.append(f"  {k}")

    check_report = "\n".join(check_lines)

    with open(log_path, "w") as f:
        f.write("-" * 90 + "\n")
        f.write("RUN LOG: VERILOG vs TRUTH TABLE CHECK\n")
        f.write(f"Timestamp: {stamp}\n")
        f.write(f"Run folder: {out_dir}\n")
        f.write(f"Verilog file: {input_filename}\n")
        f.write(f"AAG file: {aag_out}\n")
        f.write("-" * 90 + "\n\n")

        f.write("VERILOG SOURCE\n\n")
        f.write(verilog_text if verilog_text.endswith("\n") else verilog_text + "\n")

        f.write("\n" + "-" * 90 + "\n\n")
        f.write("TRUTH TABLE \n\n")
        f.write(
            truth_table_text
            if truth_table_text.endswith("\n")
            else truth_table_text + "\n"
        )

        f.write("\n" + "-" * 90 + "\n\n")
        f.write("MATCH CHECK (Verilog case vs computed truth table)\n\n")
        f.write(check_report + "\n")

    tqdm.write(f"Wrote log: {log_path}")
    
    if not match_ok:

        raise ValueError(
            "Verilog vs computed truth table MISMATCH.\n"
            f"Log written to: {log_path}\n"
            f"Summary:\n{check_report}"
        )       

    return out_path

