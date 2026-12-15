import pickle, time
import matplotlib.pyplot as plt
import networkx as nx
import itertools
import re
from pathlib import Path
import pandas as pd
from typing import List, Dict
from tqdm import tqdm  
import numpy as np  
import json   
import argparse   
import itertools, networkx as nx

from dgd.environments.drl3env_loader6_main import _compute_truth_key
from dgd.environments.drl3env_loader6_main import _canonical_graph_transform as _apply_implicit_or

from dgd.utils.utils5 import (
    calculate_truth_table_v2,
    energy_score_general,
    simulate_signal_propagation_binary,
    plot_circuit_layered,
    write_tt_files,
    binary_truth_table
)

from dgd.utils.verification import *

def _extract_seed_files(meta):
    seeds = meta.get("cli", {}).get("flags", {}).get("seed_files")
    if isinstance(seeds, str):
        seeds = [seeds]
    if isinstance(seeds, list) and seeds:
        return [str(p) for p in seeds]

    for key in ("seed_files", "seed_file"):
        if key in meta:
            val = meta[key]
            return [val] if isinstance(val, str) else list(val)
    seeds = []
    
    for tok in meta.get("cli", {}).get("raw", []):
        if isinstance(tok, str) and tok.endswith("_NIG_unoptimized.pkl"):
            seeds.append(tok)
    return seeds

def energies_from_metadata(json_file):
    with open(json_file, "r") as f:
        meta = json.load(f)

    paths = _extract_seed_files(meta)
    if not paths:
        print("No 'seed_files' found in", json_file)
        return

    rows = []
    for fp in tqdm(paths, desc="Processing NIGs", unit="NIG"):
        G = load_graph_pickle(fp)        
        
        E_orig, _ = energy_score_general(G)

        canon = _apply_implicit_or(G)
        E_canon, _ = energy_score_general(canon)

        hex_id = Path(fp).name.split("_")[0]
        rows.append((hex_id, E_orig, E_canon))

    df = pd.DataFrame(rows, columns=["truth_table_hex", "E_original", "E_canonical"])

    return df

def load_registry(pkl_file):
    with open(pkl_file, "rb") as f:
        saved = pickle.load(f)

    registry = {}
    for h, bucket in saved.items():
        restored = []
        for canon_nl, orig_nl, e in bucket:
            canon = nx.node_link_graph(canon_nl)
            orig  = nx.node_link_graph(orig_nl)
            restored.append((canon, orig, e))
        registry[h] = restored
    return registry

def registry_size(reg):
    length = sum(len(b) for b in reg.values())
    print(f"Registry length: {length}")
    return length

def fast_registry_size(pkl_file):
    with open(pkl_file, "rb") as f:
        saved = pickle.load(f)        
    return sum(len(bucket) for bucket in saved.values())


def draw_pair(canon, orig, h, e, seed=42):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, g, ttl in zip(axes, (canon, orig), ("canonical", "original")):
        pos = nx.spring_layout(g, seed=seed)
        nx.draw(g, pos, ax=ax, with_labels=True, node_size=100, font_size=7)
        ax.set_title(ttl)
    fig.suptitle(f"hash={h}   energy={e:.3f}", fontsize=10)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def remove_redundant_edges(g):
    g = g.copy()
    tt_ref = calculate_truth_table_v2(g)
    changed = True
    while changed:
        changed = False
        for u, v in list(g.edges()):
            g_tmp = g.copy()
            g_tmp.remove_edge(u, v)
            if calculate_truth_table_v2(g_tmp) == tt_ref:
                g.remove_edge(u, v)
                changed = True
    return g

def unique_by_isomorphism(graphs):
    uniq = []
    for g in graphs:
        if not any(nx.is_isomorphic(g, h) for h in uniq):
            uniq.append(g)
    return uniq

def plot_graphs(graphs, cols=3, seed=42):
    rows = (len(graphs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = axes.ravel()
    for ax, g in zip(axes, graphs):
        pos = nx.spring_layout(g, seed=seed)
        nx.draw(g, pos, ax=ax, with_labels=True, node_size=100, font_size=7)
        ax.set_title(f"nodes={g.number_of_nodes()}  edges={g.number_of_edges()}")
    for ax in axes[len(graphs):]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def prune_and_plot_optimal(reg, verbose = True):

    flat = [(e, canon) for bucket in reg.values() for canon, _, e in bucket]
    best_energy = min(e for e, _ in flat)
    best_graphs = [canon for e, canon in flat if e == best_energy]
    if verbose: print(f"Optimal energy: {best_energy:.4f}   raw count: {len(best_graphs)}")

    pruned = [remove_redundant_edges(g) for g in best_graphs]

    unique = unique_by_isomorphism(pruned)
    if verbose: print(f"{len(unique)} unique graph(s) remain after pruning + iso check.\n")

    if verbose:
        for idx, g in enumerate(unique, 1):
            plt.figure(figsize=(4, 4))
            pos = nx.spring_layout(g, seed=42)
            nx.draw(g, pos, with_labels=True, node_size=100, font_size=7)
            plt.title(f"Graph {idx}   nodes={g.number_of_nodes()}  edges={g.number_of_edges()}")
            plt.show()

            tt = calculate_truth_table_v2(g)
            print(f"Truth table for Graph {idx}:")
            for inputs, out in sorted(tt.items()):
                print(f"  {inputs}  →  {out[0]}")
            print()

    return unique

def prune_and_plot_optimal_v2(reg, verify_canon_transformation = True, verbose = True):

    flat = [(e, canon, orig)           
            for bucket in reg.values()
            for canon, orig, e in bucket]
    
    best_energy = min(e for e, _, _ in flat)
    
    best_pairs = [(canon, orig) for e, canon, orig in flat if e == best_energy]
    best_graphs = [canon for e, canon, orig in flat if e == best_energy]
    if verbose: print(f"Optimal energy: {best_energy:.4f}   raw count: {len(best_graphs)}")

    for canon, orig in best_pairs:
        if verify_canon_transformation:
            rebuilt_canon = _apply_implicit_or(orig.copy())
            if not nx.is_isomorphic(rebuilt_canon, canon):
                print("Mismatch: stored canon ≠ _apply_implicit_or(orig)")
            else:
                if verbose: print("Stored canon = _apply_implicit_or(orig)")

    pruned = [remove_redundant_edges(g.copy()) for g in best_graphs]

    unique = unique_by_isomorphism(pruned)
    if verbose: print(f"{len(unique)} unique graph(s) remain after pruning + iso check.\n")

    if verbose:
        for idx, g in enumerate(unique, 1):
            plt.figure(figsize=(4, 4))
            pos = nx.spring_layout(g, seed=42)
            nx.draw(g, pos, with_labels=True, node_size=100, font_size=7)
            plt.title(f"Graph {idx}   nodes={g.number_of_nodes()}  edges={g.number_of_edges()}")
            plt.show()

            tt = calculate_truth_table_v2(g)
            print(f"Truth table for Graph {idx}:")
            for inputs, out in sorted(tt.items()):
                print(f"  {inputs}  →  {out[0]}")
            print()

    return unique

def energies_from_log(txt_file):
    pat = re.compile(r"^\s*(?:\Selected)\s+(.*_NIG_unoptimized\.pkl)$")
    paths = [m.group(1).strip() for line in open(txt_file)
             if (m := pat.match(line))]
    if not paths:
        print("No circuit paths found in the file."); return

    rows = []
    for fp in tqdm(paths, desc="Processing circuits", unit="circuit"):
        G = load_graph_pickle(fp)
        
        E_orig, _ = energy_score_general(G)

        canon = _apply_implicit_or(G)
        E_canon, _ = energy_score_general(canon)

        hex_id = Path(fp).name.split("_")[0]
        rows.append((hex_id, E_orig, E_canon))

    df = pd.DataFrame(rows, columns=["truth_table_hex", "E_original","E_canonical"])

    print(f"\nEnergy summary ({len(rows)} circuits):\n")
    print(f"{'hex':<6} │ {'orig':>8} │ {'canon':>8}")
    print("───────┼──────────┼──────────")
    for h, e1, e2 in rows:
        print(f"{h:<6} │ {e1:8.3f} │ {e2:8.3f}")
 
    return df              
      
def load_graph_pickle(filename):
    num_nodes, edges, node_attrs = pickle.load(open(filename, "rb"))
    G = nx.DiGraph()
    for n, attr in node_attrs.items():
        G.add_node(n, type=attr) if attr is not None else G.add_node(n)
    G.add_edges_from(edges)
    return G

def _all_truth_keys_for_graph(g):
    inputs = [n for n in g if g.in_degree(n) == 0]
    keys   = set()
    for perm in itertools.permutations(inputs):
        g_perm = nx.relabel_nodes(g, dict(zip(inputs, perm)), copy=True)
        keys.add(_compute_truth_key(g_perm))
    return keys

def _format_truth_table(tt):
    rows = sorted(tt.items(), key=lambda kv: kv[0])
    lines = [f"  {inp}  →  {out}" for inp, out in rows]
    return "\n".join(lines)

def verify_hex_consistency(
    sim_hex_all,
    tt_hex_all,
    initial_size_of_graph_hex,
    circuit_hex,
):

    if len(sim_hex_all) != len(tt_hex_all):
        raise ValueError(
            f"List-length mismatch: sim_hex_all has {len(sim_hex_all)} items, "
            f"tt_hex_all has {len(tt_hex_all)} items."
        )

    all_ok = True
    for idx, (sim_h, tt_h) in enumerate(zip(sim_hex_all, tt_hex_all)):
        if not (
            sim_h == tt_h
            == initial_size_of_graph_hex
            == circuit_hex
        ):
            print(
                f"[Mismatch @ index {idx}] "
                f"sim={sim_h}, tt={tt_h}, "
                f"initial={initial_size_of_graph_hex}, circuit={circuit_hex}"
            )
            all_ok = False

    if all_ok:
        print("All hex strings agree across lists and with both reference strings.")
        

def parse_args():
    p = argparse.ArgumentParser(description="Process registry outputs")
    p.add_argument(
        "--run_dir",
        required=True,
        help="Full run directory path (e.g. .../0x34/seed_1)"
    )
    p.add_argument(
        "--hex_ID",
        required=True,
        help="Circuit hex ID (e.g. 0x34). Used for metadata/logging."
    )
    p.add_argument(
        "--mode",
        required=True,
        choices=["scratch", "fine-tune", "zero-shot"],
        help="Design mode"
    )
    return p.parse_args()

def main():

    args = parse_args()
    
    mode = args.mode
    
    summary_rows = []
    

    run_dir = Path(args.run_dir).expanduser().resolve()
    circuit_hex = args.hex_ID

    output_folder = run_dir / "registry_processed"
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / "registry_processed.csv"

    print("circuit_hex:", circuit_hex)
    print("run_dir:", run_dir)
    print("output_file:", output_file)
        
    print(f"Circuit hex is {circuit_hex}")  


    run_dir = Path(run_dir)

    if not run_dir.exists():
        raise FileNotFoundError(f"run_dir not found: {run_dir}")
    

    if mode == "scratch" or mode == "fine-tune":

        rx = re.compile(r"shared_registry_([\d_]+)\.pkl$")

        def tag_value(p: Path) -> int:
            """Return the numeric tag, e.g. '4_800' -> 4800."""
            m = rx.fullmatch(p.name)
            if not m:
                raise ValueError(f"Not a registry file: {p}")
            return int(m.group(1).replace("_", ""))

        final_path = run_dir / "final_shared_registry.pkl"

        if final_path.is_file():
            print("Using final registry:", final_path)
            pkl_path = final_path
        else:
            candidates = list(run_dir.glob("shared_registry_*.pkl"))
            if not candidates:
                raise FileNotFoundError(
                    f"No final_shared_registry.pkl or shared_registry_*.pkl found in {run_dir}"
                )
            else:
                latest = max(candidates, key=tag_value)
                print("Latest snapshot:", latest, "steps =", tag_value(latest))
                pkl_path = latest
    
    elif mode == "zero-shot":
        try:
            pkl_path = next(p for p in run_dir.glob("*shared_registry.pkl") if p.is_file())
            print("Found:", pkl_path)
        except StopIteration:
            print("No *shared_registry.pkl found in", run_dir)  
    else:
        raise ValueError(f"Unknown mode: {mode}")              

    registry  = load_registry(pkl_path)


    unique_graphs = prune_and_plot_optimal_v2(registry)

    res1 = prune_and_plot_optimal(registry, verbose=False)         
    res2 = prune_and_plot_optimal_v2(registry, verbose=False)       

    assert len(res1) == len(res2), "different number of graphs returned"

    for g in res1:
        if not any(nx.is_isomorphic(g, h) for h in res2):
            raise AssertionError("at least one graph in res1 is missing from res2")

    for h in res2:
        if not any(nx.is_isomorphic(h, g) for g in res1):
            raise AssertionError("at least one graph in res2 is missing from res1")

    print("Prune_and_plot_optimal and prune_and_plot_optimal_v2 give the same set of graphs")

    log_file = run_dir / "selected_graphs.txt"
    run_metadata_path = run_dir.parent / "run_metadata.json"

    if mode == "scratch" or mode == "fine-tune":
        print(f"Using selected graphs log: {log_file}")
        energies_from_log_df = energies_from_log(str(log_file))
        
    elif mode == "zero-shot":
        print(f"Using metadata: {run_metadata_path}")
        energies_from_log_df = energies_from_metadata(run_metadata_path)

    else:
        raise FileNotFoundError(
            "Neither run_metadata.json nor selected_graphs.txt found.\n"
            f"Checked:\n - {run_metadata_path}\n - {log_file}"
    )

    initial_size_of_graph_hex =  energies_from_log_df.loc[0, 'truth_table_hex']
    initial_size_of_graph = energies_from_log_df.loc[0, 'E_canonical']

    output_dir = run_dir / "optimal_topologies"
    output_dir.mkdir(parents=True, exist_ok=True)
    energies_from_log_df.to_csv(output_dir/"sizes_of_unoptimized_graphs_logged_in_selected_graphs.csv", index=False) 

    output_dir = run_dir / "optimal_topologies"
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_to_check_inputs = unique_graphs[0]
    input_nodes = [node for node in graph_to_check_inputs.nodes() if graph_to_check_inputs.in_degree(node) == 0]
    num_inputs = len(input_nodes)
    print(f"Number of inputs is {num_inputs}")   

    input_signals_list_binary = binary_truth_table(num_inputs)

    sim_hex_all = []   
    tt_hex_all  = []   

    for G_current in unique_graphs:
        sim_raw = simulate_signal_propagation_binary(G_current, input_signals_list_binary)
        tt_raw  = calculate_truth_table_v2(G_current)

        sim_outputs = [list(d.values())[0] for d in sim_raw]       
        tt_outputs  = [v[0]              for v in tt_raw.values()] 

        if len(sim_outputs) != len(tt_outputs):
            raise ValueError(
                f"Length mismatch: {len(sim_outputs)} simulation cases "
                f"vs {len(tt_outputs)} truth-table cases."
            )

        sim_bits = ''.join(str(b) for b in sim_outputs)
        tt_bits  = ''.join(str(b) for b in tt_outputs)

        sim_bits_padded = sim_bits.zfill((len(sim_bits) + 3) // 4 * 4)
        tt_bits_padded  = tt_bits .zfill((len(tt_bits ) + 3) // 4 * 4)

        sim_hex_digits = len(sim_bits_padded) // 4
        tt_hex_digits  = len(tt_bits_padded) // 4

        sim_hex = '0x' + format(int(sim_bits_padded, 2), f'0{sim_hex_digits}X')
        tt_hex  = '0x' + format(int(tt_bits_padded , 2), f'0{tt_hex_digits}X')

        sim_hex_all.append(sim_hex)
        tt_hex_all.append(tt_hex)

        print(f"\nGraph {G_current}:")
        print(f"  Simulation outputs (hex):    {sim_hex}")
        print(f"  Truth-table outputs (hex):   {tt_hex}")

        all_match = True
        n_inputs  = len(next(iter(tt_raw)))        

        for idx, (s, t) in enumerate(zip(sim_outputs, tt_outputs)):
            if s != t:
                input_bits = tuple(int(b) for b in f"{idx:0{n_inputs}b}")
                print(f"  Input {input_bits}: simulation={s}, truth_table={t}")
                all_match = False

        if all_match:
            print("  Output patterns match.")
        else:
            print("  Finished comparison — mismatches listed above.")

    for g_idx, G_current in enumerate(unique_graphs):
        result = validate_dag(G_current, 1, raise_on_error=True, plot_on_error=True)
        print(result)

    verify_hex_consistency(
        sim_hex_all,
        tt_hex_all,
        initial_size_of_graph_hex,
        circuit_hex,
    )

    output_dir = run_dir / "optimal_topologies"
    output_dir.mkdir(parents=True, exist_ok=True)

    for g_idx, G_current in enumerate(unique_graphs):
        tt_folder = output_dir/ f"{initial_size_of_graph_hex}_optimal_topology_{g_idx}_tt"  
        tt = calculate_truth_table_v2(G_current)
        write_tt_files(G_current, tt, tt_folder)

    hex_rows = []
    for idx, (sim_h, tt_h) in enumerate(zip(sim_hex_all, tt_hex_all)):
        hex_rows.append({
            "circuit_hex": circuit_hex,
            "graph_index": idx,
            "sim_hex": sim_h,
            "tt_hex": tt_h,
            "eq_sim_tt": (sim_h == tt_h),
            "eq_sim_initial": (sim_h == initial_size_of_graph_hex),
            "eq_tt_initial": (tt_h == initial_size_of_graph_hex),
            "eq_sim_circuit": (sim_h == circuit_hex),
            "eq_tt_circuit": (tt_h == circuit_hex),
            "all_equal": (sim_h == tt_h == initial_size_of_graph_hex == circuit_hex),
        })

    hex_df = pd.DataFrame(hex_rows)
    hex_csv = output_dir / f"verify_hex_consistency_{circuit_hex}.csv"
    hex_df.to_csv(hex_csv, index=False)
    print(f"Saved verify_hex_consistency results to {hex_csv}")

    _verify_all_ok = bool(hex_df["all_equal"].all())
    _verify_num_mismatches = int((~hex_df["all_equal"]).sum())   


    number_of_smallest_ML_circuits = len(unique_graphs)
    
    smallest_ML_size = energy_score_general(unique_graphs[0])[0]
            
    print("Summary: ")
    print(f"Initial graph hex:                      {initial_size_of_graph_hex}")
    print(f"Initial graph size decimal:             {initial_size_of_graph}")
    print(f"number_of_smallest_ML_circuits:         {number_of_smallest_ML_circuits}")
    print(f"Smallest ML size found:                 {smallest_ML_size}")

    summary_rows.append({
        "circuit_hex": circuit_hex,
        "initial_size_of_graph_hex": initial_size_of_graph_hex,
        "initial_size_of_graph": initial_size_of_graph,
        "number_of_smallest_ML_circuits": number_of_smallest_ML_circuits,     
        "smallest_ML_size": smallest_ML_size,
        "verify_hex_all_equal": _verify_all_ok,
        "verify_hex_num_mismatches": _verify_num_mismatches,
    })   

    output_dir = run_dir / "optimal_topologies"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "optimal_topologies.pkl", "wb") as f:
        pickle.dump(unique_graphs, f)        
        
    output_dir = run_dir / "optimal_topologies"
    output_dir.mkdir(parents=True, exist_ok=True)

    for g_idx, G_current in enumerate(unique_graphs):
        plot_circuit_layered(
            G_current,
            outdir=output_dir,
            name=f'{initial_size_of_graph_hex}_optimal_topology_{g_idx}',
            fmt="pdf",
            rankdir="LR",
            show_in_notebook=False,
            compact=True,         
            gv_size="6,4!",            
            gv_dpi=None,                 
            gv_margin="0.05",
            gv_pad="0.05"
        )        

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_file, index=False)
    print(f"Saved per-circuit summary to {output_file}")

    try:
        script_name = Path(__file__).name
    except NameError:
        script_name = "interactive_session_or_notebook"

    metadata = {
        "run_dir": str(run_dir),
        "circuit_hex": circuit_hex,
        "output_folder": str(output_folder),
        "output_file": str(output_file),
        "script_name": script_name,
    }

    metadata_path = output_file.with_suffix(".metadata.json")

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved metadata to {metadata_path}")
    

if __name__ == "__main__":
    main()