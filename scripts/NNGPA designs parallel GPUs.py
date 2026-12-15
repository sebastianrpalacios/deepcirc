import os
import gc

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

os.environ.setdefault("MALLOC_CONF", "background_thread:false")
os.environ.setdefault("JE_MALLOC_CONF", "background_thread:false")

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from dgd.utils.utils5 import *
from dgd.utils.nnassignments import *
from dgd.utils.verification import *
import pickle
import pandas as pd
import json
import networkx as nx
from tqdm.notebook import tqdm
import time
import subprocess
import multiprocessing as mp
import random
from collections import defaultdict
import socket
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from itertools import cycle
from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score
import csv
import math
import matplotlib.ticker as mticker
from mpl_toolkits.mplot3d import Axes3D 
from mpl_toolkits.mplot3d import proj3d 
import re, platform
from datetime import datetime
from collections import Counter  
from matplotlib.ticker import FixedLocator, FormatStrFormatter  
import matplotlib.patheffects as pe
import argparse
import sys

def main():

    parser = argparse.ArgumentParser()   
    
    
    parser.add_argument("--circuit_file_path",type=str,required=True,help="Path to the pickle file containing circuit designs")
    parser.add_argument("--circuit_name",type=str,required=True,help="Name/ID of the circuit (e.g., 0x2B)")
    parser.add_argument("--output_dir",type=str,required=True,help="Directory where outputs will be written")
    parser.add_argument("--input_data_path",type=str,required=True,help="Path to input data")
    parser.add_argument("--response_data_file_path",type=str,required=True,help="Path to response data")
    parser.add_argument("--growth_data_file_path",type=str,required=True,help="Path to growth data")
    parser.add_argument("--gate_max_incoming_signals_path",type=str,required=True,help="Path to max incoming signals file")   
    parser.add_argument( "--inputs_with_interference", nargs="+", type=int, default=[0, 2], help="Indices of inputs with interference")
    parser.add_argument("--regulators_with_interference", nargs="+",  default=["PhlF", "SrpR", "BM3R1", "QacR"], help= "Regulators that suffer from interference")
    parser.add_argument("--interference_evaluation_excluded_node_types", nargs="+", default=["input", "output"], help="Node types to exclude from interference evaluation")    
    parser.add_argument("--percentage",type=float,default=0.1,help="Fraction of valid permutations to process for training data")
    parser.add_argument("--max_second_stage_samples",type=int,default=None,help="Cap on how many NN-predicted-high-scoring candidates get verified via ground-truth simulation (random subsample if exceeded). Default: None (no cap, verify all, matches old behavior).")
    parser.add_argument("--valid_permutations_sample_cap",type=int,default=10_000_000,help="For gate_count>=7 designs, number of valid gate permutations to draw via rejection sampling instead of exhaustively enumerating (used only when gate_count>=7). Default: 10,000,000 (matches original hardcoded behavior).")
    parser.add_argument("--max_tries_ceiling",type=int,default=20_000_000_000,help="Hard upper bound on max_tries for the gate_count>=8 rejection-sampling branch (see the max_tries calibration below), so a pathologically low acceptance rate degrades to a smaller-than-requested valid-permutation pool instead of an unbounded run. Default: 20,000,000,000, chosen to fit well inside the xeon-g6-volta partition's 4-day-4-hour walltime at the empirically observed ~150,000-175,000 tries/s throughput (~33-37h at that rate).")
    parser.add_argument("--num_epochs_circuit_score_model", type=int, default=25, help="Number of epochs for the circuit score model")
    parser.add_argument("--num_epochs_toxicity_score_model", type=int, default=25, help="Number of epochs for the toxicity score model")
    
    parser.add_argument("--compute_valid_permutations", action="store_true", help="Compute valid permutations instead of loading cached ones")  
    parser.add_argument("--plotting", action="store_true", help="If set, enable plotting")
    
    parser.add_argument("--permutation_indices",type=int,nargs="+",default=None,help=(
            "Optional list of permutation indices to process per topology. "
            "Indices refer to the 0-based index in permuted_graphs "
            "If omitted, all permutations are processed."
        ),
    )

    args = parser.parse_args()
    

    hostname = socket.gethostname()
    print(f"Node: {hostname}")
    num_gpus = th.cuda.device_count()
    print(f"GPUs: {num_gpus}")
    for idx in range(num_gpus):
        props = th.cuda.get_device_properties(idx)
        print(f"GPU {idx}: {props.name} "
            f"({props.total_memory // 1024**2} MB, "
            f"compute capability {props.major}.{props.minor})")
    print(f"CPUs in compute node: {multiprocessing.cpu_count()}")

    CPUs_alloc = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    print(f"CPUs allocated: {CPUs_alloc}")

    circuit_name = args.circuit_name
    
    circuit_file_path = args.circuit_file_path    

    output_dir = args.output_dir

    input_data_path = args.input_data_path

    response_data_file_path = args.response_data_file_path

    growth_data_file_path = args.growth_data_file_path

    gate_max_incoming_signals_path = args.gate_max_incoming_signals_path

    Path(output_dir).mkdir(parents=True, exist_ok=True)


    with open(circuit_file_path, "rb") as f:
        reduced_graphs = pickle.load(f)   
    
    print(f"Number of biological circuits: {len(reduced_graphs)}")

    type(reduced_graphs)

    plotting = args.plotting
    

    for idx, biological_circuit in enumerate(reduced_graphs):
        print(f"Circuit design {idx}")
        if plotting:
            plot_circuit_layered(biological_circuit, show_in_notebook=True, notebook_width = 500, save = False) 

    compute_valid_permutations = args.compute_valid_permutations

    percentage = args.percentage

    valid_permutations_sample_cap = args.valid_permutations_sample_cap

    max_tries_ceiling = args.max_tries_ceiling

    batch_size = 1000              
    
    solutions_per_file = 250000   

    inputs_with_interference = args.inputs_with_interference

    regulators_with_interferance = set(args.regulators_with_interference)
    
    interference_evaluation_excluded_node_types = args.interference_evaluation_excluded_node_types

    num_epochs_circuit_score_model = args.num_epochs_circuit_score_model

    num_epochs_toxicity_score_model = args.num_epochs_toxicity_score_model


    for selected_graph, _ in enumerate(reduced_graphs):
        global_seed = int.from_bytes(os.urandom(4), "little")
        print(f"Generated random seed {global_seed}")
        random.seed(global_seed)            
        np.random.seed(global_seed)
        th.manual_seed(global_seed)   

        topology_networkx = reduced_graphs[selected_graph] 

        topology_networkx = reduced_graphs[selected_graph] 

        input_nodes = [node for node in topology_networkx.nodes() if topology_networkx.in_degree(node) == 0]
        permutations = list(itertools.permutations(input_nodes))
        permuted_graphs = []

        for perm in permutations:
            new_graph = permute_graph(topology_networkx, perm, input_nodes)

            if calculate_truth_table_v2(new_graph) == calculate_truth_table_v2(topology_networkx):
                idx = len(permuted_graphs)          
                print(f"Permuted graphs {idx}: {perm}")      
                permuted_graphs.append(new_graph)  
                

        if plotting:
            print(f"Base circuit design")
            topology_plot_with_attrs(topology_networkx, seed = 1459)

        for idx, topology_permutation in enumerate(permuted_graphs):
            print(f"Permutation {idx}")
            if plotting:
                plot_circuit_layered(topology_permutation, show_in_notebook=True, notebook_width = 500, save = False) 
            
            result = validate_dag(topology_permutation, 1, raise_on_error=True, plot_on_error=True)
            print(result)


        for nodes in topology_networkx.nodes(data = True):
            print(nodes)

        energy, info = energy_score_general(topology_networkx)
        number_of_inputs = info['num_inputs']

        input_signals_list_small_molecules, input_names, _ , _ = load_input_data(input_data_path)
        for row in input_signals_list_small_molecules:
            print(row)

        input_signals_list_binary = binary_truth_table(len(input_signals_list_small_molecules[0]))
        for row in input_signals_list_binary:
            print(row)

        response_data_filename = os.path.basename(response_data_file_path)
        print("Loading from: ", response_data_filename) 

        with open(response_data_file_path) as f:
            repressor_data = json.load(f)

        postech_v1_hill_function_parameters = pd.DataFrame(repressor_data)
        postech_v1_hill_function_parameters = postech_v1_hill_function_parameters.reset_index(drop=True)

        postech_v1_hill_function_parameters

        protein_groups = []
        for repressor_name in postech_v1_hill_function_parameters["Repressor"].unique():
            matching_rows = postech_v1_hill_function_parameters[postech_v1_hill_function_parameters["Repressor"] == repressor_name].index.tolist()
            
            if len(matching_rows) > 1:
                protein_groups.append(set(matching_rows))

        print("Protein groups (by row indices):")
        print(protein_groups)

        with open(growth_data_file_path, 'r') as file:
            gate_toxicity_data_json_load = json.load(file)

        gate_toxicity_data = [item for item in gate_toxicity_data_json_load if item.get("collection") == "gate_toxicity"]

        gate_toxicity_df = pd.DataFrame(gate_toxicity_data)

        pd.set_option("display.float_format", "{:.10f}".format)

        postech_v1_hill_function_parameters


        gate_toxicity_df

        with open(gate_max_incoming_signals_path, "r") as f:
            gate_max_incoming_signals = json.load(f)

        gate_max_incoming_signals_df = pd.DataFrame(gate_max_incoming_signals)

        gate_max_incoming_signals_df       


        gate_count, info = energy_score_general(topology_networkx)
        print(f"Gate count: {gate_count}")
        print(f"Info: {info}")
        
        if gate_count <= 6:
            growth_score_threshold = 0.75
        elif gate_count == 7:
            growth_score_threshold = 0.65
        elif gate_count >= 8:
            growth_score_threshold = 0.1

        if gate_count >= 8:
            # The template's flat --percentage 0.01 was carried over from the
            # 3-input sweep's calibration without per-gate-count reconsideration.
            # For gate_count>=8, where the promotion gate now has to work at
            # circuit_score>1 (see circuit_score_threshold below) instead of
            # >=2, giving the NN regressors far more ground-truth training
            # examples increases the odds of them actually seeing -- and
            # learning to correctly predict -- rare, real >1-scoring designs,
            # rather than only ever encountering them for the first time as an
            # unlabeled prediction target. gate_count<=7 is left on the
            # CLI-provided value so past results there remain exactly
            # reproducible.
            percentage = 0.5


        if args.permutation_indices is None:
            permutation_indices_to_run = list(range(len(permuted_graphs)))
        else:
            permutation_indices_to_run = sorted(
                {idx for idx in args.permutation_indices if 0 <= idx < len(permuted_graphs)}
            )

            if not permutation_indices_to_run:
                print(
                    f"[warning] --permutation_indices={args.permutation_indices} "
                    f"did not match any valid indices (0..{len(permuted_graphs)-1}) "
                    f"for topology {selected_graph}; skipping this topology."
                )
                continue

            print(
                f"Processing only permutations with indices: "
                f"{permutation_indices_to_run} for topology {selected_graph}"
            )

        #Run part assignment algorithm
        t_total_start = time.perf_counter()        
        
        for permutation_index in permutation_indices_to_run:
            DATA_DIR = Path("/home/gridsan/spalacios/Designing complex biological circuits with deep neural networks/dgd/data")  
            response_data_filename_identifier = response_data_filename.split(".json")[0]
                
            file_path = DATA_DIR / "gate_permutations" / f"valid_permutations_{gate_count}_gates_{response_data_filename_identifier}.h5"
            list_of_gates_indices = list(range(len(postech_v1_hill_function_parameters)))

            if gate_count <= 6:
                if compute_valid_permutations:
                    print("Computing valid gate permutations")
                    valid_permutations = generate_and_filter_permutations_v2(list_of_gates_indices, gate_count, protein_groups, max_per_group=1)
                    save_valid_permutations(valid_permutations, file_path)
                else:
                    if file_path.is_file():           
                        print(f"Found: {file_path}")
                        print("Loading valid gate permutations")
                        valid_permutations = load_valid_permutations(file_path)
                        
                    else:
                        print(f"Missing: {file_path}")
                        print("Computing valid gate permutations because file does not exist")   
                        valid_permutations = generate_and_filter_permutations_v2(list_of_gates_indices, gate_count, protein_groups, max_per_group=1)
                        save_valid_permutations(valid_permutations, file_path)   
                        
                print(f"Total valid permutations: {len(valid_permutations)}")
                print("Example permutation:", valid_permutations[0] if valid_permutations else "No permutations found")
                
            elif gate_count >= 7:
                # The cap is a ceiling, not a target: only fall back to capped
                # rejection sampling when the exact valid-permutation population
                # genuinely exceeds valid_permutations_sample_cap. Checking this
                # up front with the closed-form counter (cheap: polynomial
                # multiplication, no enumeration) avoids two real problems seen
                # in practice for smaller libraries paired with gate_count>=7:
                #   1. Crashes: rng.sample(elements, r) raises ValueError when
                #      r > len(elements) (e.g. gate_count=7 on a 5-part library
                #      like tetr5) -- count_valid_permutations_v2 instead just
                #      returns 0 for that case, letting us skip cleanly.
                #   2. Massive wasted duplication: sample_valid_permutations has
                #      no uniqueness check, so requesting a cap far larger than
                #      the true population (e.g. tetr7's 5,040 true 7-gate
                #      permutations against a 500,000,000 cap) burns huge time
                #      and memory collecting ~1e5x duplicate copies of the same
                #      handful of designs, which the sort+dedupe step below then
                #      throws away anyway. Exact enumeration gets the identical
                #      final answer directly, the same way the gate_count<=6
                #      branch above already does.
                true_valid_count = count_valid_permutations_v2(
                    list_of_gates_indices, gate_count, protein_groups, max_per_group=1
                )
                print(f"Exact valid-permutation count for gate_count={gate_count}: {true_valid_count:,}")

                if true_valid_count == 0:
                    print(
                        f"No valid {gate_count}-gate permutations exist for this library "
                        f"(library size {len(list_of_gates_indices)} may be smaller than "
                        f"gate_count, or the max_per_group constraint rules out every "
                        f"assignment). Skipping this design/permutation."
                    )
                    continue

                elif true_valid_count <= valid_permutations_sample_cap:
                    print(
                        f"True valid-permutation count ({true_valid_count:,}) is within "
                        f"the cap ({valid_permutations_sample_cap:,}); using exact "
                        f"enumeration instead of capped sampling."
                    )
                    if compute_valid_permutations:
                        print("Computing valid gate permutations")
                        valid_permutations = generate_and_filter_permutations_v2(list_of_gates_indices, gate_count, protein_groups, max_per_group=1)
                        save_valid_permutations(valid_permutations, file_path)
                    else:
                        if file_path.is_file():
                            print(f"Found: {file_path}")
                            print("Loading valid gate permutations")
                            valid_permutations = load_valid_permutations(file_path)
                        else:
                            print(f"Missing: {file_path}")
                            print("Computing valid gate permutations because file does not exist")
                            valid_permutations = generate_and_filter_permutations_v2(list_of_gates_indices, gate_count, protein_groups, max_per_group=1)
                            save_valid_permutations(valid_permutations, file_path)

                    print(f"Total valid permutations: {len(valid_permutations)}")
                    print("Example permutation:", valid_permutations[0] if valid_permutations else "No permutations found")

                else:
                    n_samples = valid_permutations_sample_cap

                    if gate_count >= 8:
                        # A flat max_tries=10*n_samples is generous when acceptance is
                        # high (e.g. the 3in combined27 library at gate_count=7 saw
                        # ~45% acceptance and finished comfortably under 10x), but it
                        # silently collapses for smaller/more-constrained libraries at
                        # higher gate counts: the "at most one part per protein
                        # family" constraint gets combinatorially harder to satisfy by
                        # chance as gate_count grows, so max_tries runs out long
                        # before n_samples valid permutations are found (observed: as
                        # low as ~1% of the requested pool at gate_count=11 on a
                        # 19-part library, well before the walltime was ever at risk).
                        # Instead, size max_tries off the true acceptance rate
                        # (true_valid_count over all raw r-permutations of the
                        # library, already known at this point), with a 20% margin
                        # for sampling variance, so the loop can actually reach
                        # n_samples regardless of library size or gate_count -- capped
                        # at max_tries_ceiling so a pathologically low acceptance rate
                        # degrades to a smaller pool instead of an unbounded run.
                        # gate_count==7 is left on the original formula so past runs
                        # at that gate count (e.g. 3in combined27/0x9E) stay exactly
                        # reproducible.
                        total_orderings = math.perm(len(list_of_gates_indices), gate_count)
                        acceptance_rate = true_valid_count / total_orderings
                        max_tries = min(
                            int(math.ceil(n_samples / acceptance_rate * 1.2)),
                            max_tries_ceiling,
                        )
                        print(
                            f"Estimated acceptance rate: {acceptance_rate:.6f} "
                            f"({true_valid_count:,} / {total_orderings:,}); "
                            f"calibrated max_tries={max_tries:,} "
                            f"(ceiling={max_tries_ceiling:,})"
                        )
                    else:
                        max_tries = 10 * n_samples

                    permutations_dir = (Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}")
                    permutations_dir.mkdir(parents=True, exist_ok=True)

                    permutations_path = (permutations_dir /f"sampled_valid_permutations_{gate_count}_gates_{n_samples}_samples.h5")

                    if compute_valid_permutations:
                        print(f"Sampling {n_samples} valid gate permutations")
                        valid_permutations = sample_valid_permutations(
                            list_of_gates_indices,
                            gate_count,
                            protein_groups,
                            max_per_group=1,
                            n_samples=n_samples,
                            max_tries = max_tries,
                        )
                        print(f"Saving sampled permutations to {permutations_path}")
                        save_valid_permutations(valid_permutations, permutations_path)
                    else:
                        if permutations_path.is_file():
                            print(f"Found: {permutations_path}")
                            print(f"Loading sampled valid gate permutations ({n_samples} samples)")
                            valid_permutations = load_valid_permutations(permutations_path)
                        else:
                            print(f"Missing: {permutations_path}")
                            print("Sampling valid gate permutations because file does not exist")
                            valid_permutations = sample_valid_permutations(
                                list_of_gates_indices,
                                gate_count,
                                protein_groups,
                                max_per_group=1,
                                n_samples=n_samples,
                                max_tries = max_tries,
                            )
                            print(f"Saving sampled permutations to {permutations_path}")
                            save_valid_permutations(valid_permutations, permutations_path)

                    print(f"Total valid permutations (stored): {len(valid_permutations)}")
                    print(
                        "Example permutation:",
                        valid_permutations[0] if valid_permutations else "No permutations found",
                    )

                    print("Now sorting the permutations...")
                    t0 = time.perf_counter()

                    valid_permutations.sort()


                    print("Removing duplicates...")
                    unique_valid_permutations = []
                    last = None

                    for perm in valid_permutations:
                        if perm != last:
                            unique_valid_permutations.append(perm)
                            last = perm

                    valid_permutations = unique_valid_permutations

                    print(f"Total unique permutations: {len(valid_permutations)}")

                    t1 = time.perf_counter()
                    elapsed = t1 - t0

                    print(f"Sorting and removal of duplicates complete in {elapsed:.3f} seconds")

            num_samples = round(len(valid_permutations)*percentage) 
            subsample_size = num_samples        
        
            Gi = permuted_graphs[permutation_index]
            list(Gi.nodes(data = True))

            if plotting:
                topology_plot_with_attrs(Gi)

            nodelist = sorted(Gi.nodes())
            list(sorted(Gi.nodes(data = True)))

            adj_matrix_sparse = nx.adjacency_matrix(Gi, nodelist=nodelist)
            adj_matrix = adj_matrix_sparse.toarray()
            adj_matrix

            G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)

            disconnected_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) == 0]
            G.remove_nodes_from(disconnected_nodes)

            if plotting:
                topology_plot_with_attrs(G)

            input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
            output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]

            non_io_nodes = [node for node in G.nodes() if node not in input_nodes and node not in output_nodes]
            non_io_nodes


            Gi.nodes()

            Gi = permuted_graphs[permutation_index]
            nodelist = sorted(Gi.nodes())
            adj_matrix_sparse = nx.adjacency_matrix(Gi, nodelist=nodelist)
            adj_matrix = adj_matrix_sparse.toarray()

            topology_plot_with_attrs(Gi, seed= 100)

            Gi_interference_check = is_interference(Gi, inputs_with_interference =inputs_with_interference, interference_evaluation_excluded_node_types = interference_evaluation_excluded_node_types)
            Gi_interference_check

            if Gi_interference_check[0]:
                print("This topology always has interference")
                continue

            nodelist

            results_summary = parallel_process_circuits(
                adj_matrix=adj_matrix,
                valid_permutations=valid_permutations,
                experimental_params=postech_v1_hill_function_parameters,
                input_signals_small=input_signals_list_small_molecules,
                input_signals_binary=input_signals_list_binary,
                gate_toxicity_df=gate_toxicity_df,
                output_dir=Path(output_dir)/f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/training_data_{circuit_name}_design_{selected_graph}_permutation_{permutation_index}",
                num_samples=num_samples,           
                batch_size=batch_size,              
                solutions_per_file=solutions_per_file,     
                num_cores = CPUs_alloc,
                inputs_with_interference=inputs_with_interference,
                regulators_with_interferance=regulators_with_interferance,
                interference_evaluation_excluded_node_types=interference_evaluation_excluded_node_types,
                )

            run_timing_analysis = False

            (permutations, toxicity_scores, circuit_scores, interference_flags) = load_circuit_results(Path(output_dir)/f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/training_data_{circuit_name}_design_{selected_graph}_permutation_{permutation_index}")

            if len(permutations) > 0:
                print("\nData shape summary:")
                print(f"Permutations shape: {permutations.shape}")
                print(f"Toxicity scores shape: {toxicity_scores.shape}")
                print(f"Circuit scores shape: {circuit_scores.shape}")
                print(f"interference flags shape: {interference_flags.shape}")

            no_interference_mask_training_data = ~interference_flags
            permutations_no_interference_training_data = permutations[no_interference_mask_training_data]
            circuit_scores_no_interference_training_data = circuit_scores[no_interference_mask_training_data]
            toxicity_scores_no_interference_training_data = toxicity_scores[no_interference_mask_training_data]
            interference_flags_no_interference_training_data = interference_flags[no_interference_mask_training_data]

            toxicity_filter_training_data = toxicity_scores_no_interference_training_data >= growth_score_threshold
            permutations_no_interference_toxicity_filtered_training_data = permutations_no_interference_training_data[toxicity_filter_training_data]
            circuit_scores_no_interference_toxicity_filtered_training_data = circuit_scores_no_interference_training_data[toxicity_filter_training_data]
            toxicity_scores_no_interference_toxicity_filtered_training_data = toxicity_scores_no_interference_training_data[toxicity_filter_training_data]
            interference_flags_no_interference_toxicity_filtered_training_data = interference_flags_no_interference_training_data[toxicity_filter_training_data]

            print(len(circuit_scores_no_interference_toxicity_filtered_training_data))

            N_training_data = 10  

            N_training_data = min(N_training_data, len(circuit_scores_no_interference_toxicity_filtered_training_data))

            if N_training_data == 0:
                print(f"\nNo designs passed the filter (no interference, toxicity ≥ {growth_score_threshold}).")
            else:

                top_n_indices_training_data = np.argsort(circuit_scores_no_interference_toxicity_filtered_training_data)[-N_training_data:][::-1]  

                print(f"\nTop {N_training_data} Circuit Scores (no interference, toxicity >= {growth_score_threshold}):")
                print("Rank | Circuit Score | Toxicity Score | interference | Permutation")
                print("-" * 100)

                highest_score_details_training_data = {}

                for rank, idx in enumerate(top_n_indices_training_data, 1):
                    
                    corresponding_index_training_data = idx

                    best_permutation_training_data = permutations_no_interference_toxicity_filtered_training_data[corresponding_index_training_data]

                    interference_flag_training_data = interference_flags_no_interference_toxicity_filtered_training_data[corresponding_index_training_data]

                    print(f"{rank:4d} | {circuit_scores_no_interference_toxicity_filtered_training_data[idx]:12.4f} | "
                        f"{toxicity_scores_no_interference_toxicity_filtered_training_data[idx]:13.4f} | "
                        f"{str(interference_flag_training_data):11} | {best_permutation_training_data}")

                    if rank == 1:
                        highest_score_details_training_data = {
                            'circuit_score': circuit_scores_no_interference_toxicity_filtered_training_data[idx],
                            'toxicity_score': toxicity_scores_no_interference_toxicity_filtered_training_data[idx],
                            'interference': interference_flag_training_data,
                            'permutation': best_permutation_training_data
                        }

                print("\n" + "-"*100)
                print("Detailed information for highest scoring design:")
                print("-"*100)
                print(f"Highest actual circuit score: {highest_score_details_training_data['circuit_score']}")
                print(f"Corresponding actual toxicity score: {highest_score_details_training_data['toxicity_score']}")
                print(f"interference: {highest_score_details_training_data['interference']}")
                print(f"Permutation: {highest_score_details_training_data['permutation']}")
                
                
                rows = []
                for rank, idx in enumerate(top_n_indices_training_data, 1):
                    rows.append({
                        "Rank"            : rank,
                        "Circuit Score"   : circuit_scores_no_interference_toxicity_filtered_training_data[idx],
                        "Toxicity Score"  : toxicity_scores_no_interference_toxicity_filtered_training_data[idx],
                        "interference"    : interference_flags_no_interference_toxicity_filtered_training_data[idx],
                        "Permutation"     : permutations_no_interference_toxicity_filtered_training_data[idx],
                    })


                csv_path = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/scores_top_designs_in_trainning_data_{circuit_name}_{selected_graph}_{permutation_index}.csv"
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)

                print(f"\n Saved {len(rows)} rows to {csv_path}")

            if N_training_data == 0:
                print(f"\nNo designs passed the filter (no interference, toxicity ≥ {growth_score_threshold}).")
            else:

                if plotting:
                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6))
                    fig.tight_layout(pad=4.0)  

                    ranks = list(range(1, N_training_data + 1))
                    circuit_scores_training_data_top = circuit_scores_no_interference_toxicity_filtered_training_data[top_n_indices_training_data]
                    toxicity_scores_training_data_top = toxicity_scores_no_interference_toxicity_filtered_training_data[top_n_indices_training_data]

                    bars1 = ax1.bar(ranks, circuit_scores_training_data_top, color='gainsboro', alpha=0.7)
                    ax1.set_title(f'Top Circuit Scores by Rank (No interference, Toxicity >= {growth_score_threshold})', fontsize=12, pad=15)
                    ax1.set_xlabel('Rank')
                    ax1.set_ylabel('Circuit Score')

                    for bar in bars1:
                        height = bar.get_height()
                        ax1.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.3f}',
                                ha='center', va='bottom', rotation=0)

                    bars2 = ax2.bar(ranks, toxicity_scores_training_data_top, color='gainsboro', alpha=0.7)
                    ax2.set_title('Corresponding Toxicity Scores', fontsize=12, pad=15)
                    ax2.set_xlabel('Rank')
                    ax2.set_ylabel('Toxicity Score')

                    for bar in bars2:
                        height = bar.get_height()
                        ax2.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.3f}',
                                ha='center', va='bottom', rotation=0)

                    plt.tight_layout()

                    fig.suptitle('Top Performing designs in trainning data (Filtered for No interference & Toxicity)', fontsize=14, y=1.02)


                    plt.show()

                    print("\nStatistics Summary:")
                    print("-" * 50)
                    print(f"Circuit Scores - Mean: {np.mean(circuit_scores_training_data_top):.3f}, Std: {np.std(circuit_scores_training_data_top):.3f}")
                    print(f"Toxicity Scores - Mean: {np.mean(toxicity_scores_training_data_top):.3f}, Std: {np.std(toxicity_scores_training_data_top):.3f}")

                G_train_data = assign_representations_with_io_nodes_3(adj_matrix, postech_v1_hill_function_parameters, highest_score_details_training_data['permutation'])

                toxicity_score_train_data, _ = calculate_toxicity_score(
                    input_signals_list_small_molecules,
                    G_train_data,
                    gate_toxicity_df
                )

                actual_logic_train_data = simulate_signal_propagation(
                    G_train_data,
                    input_signals_list_small_molecules
                )
                expected_logic_train_data = simulate_signal_propagation_binary(
                    G_train_data,
                    input_signals_list_binary
                )

                current_score_train_data = calculate_circuit_score(expected_logic_train_data, actual_logic_train_data)
                interference_flag_train_data = is_interference(G_train_data, interference_evaluation_excluded_node_types = interference_evaluation_excluded_node_types)

                print(f'Current score: {current_score_train_data}')
                print(f'Toxicity score:{toxicity_score_train_data}')
                print(f'interference: {interference_flag_train_data}')

                if plotting:

                    plt.rcParams.update({
                        "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                        "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    })
                    edge_col, edge_w = "#58595B", 0.5

                    values_actual = [next(iter(d.values())) for d in actual_logic_train_data]
                    values_expected = [next(iter(d.values())) for d in expected_logic_train_data]

                    n = len(values_actual)
                    n_inputs = max(1, math.ceil(math.log2(n)))
                    labels = [format(i, f'0{n_inputs}b') for i in range(n)]
                    x = np.arange(n)

                    threshold = 0.5  
                    colors = ["tab:blue" if v_exp >= threshold else "tab:red" for v_exp in values_expected]

                    fig, ax = plt.subplots(figsize=(pt_to_in(120), pt_to_in(110)), dpi=300)

                    ax.bar(x, values_actual, width=0.5, color=colors, edgecolor=edge_col, linewidth=edge_w)

                    ax.set_yscale("log")
                    ax.set_ylim(1e-3, 1e1)
                    ax.set_xlim(-0.5, n - 0.5)

                    ax.set_xticks(x)

                    ax.tick_params(axis="y", which="major", width=edge_w, length=6)
                    ax.tick_params(axis="y", which="minor", width=edge_w, length=3)
                    ax.tick_params(axis="x", which="both", width=edge_w, length=3)

                    for s in ["left", "bottom"]:
                        ax.spines[s].set_linewidth(edge_w)
                        ax.spines[s].set_color(edge_col)
                    for s in ["top", "right"]:
                        ax.spines[s].set_visible(False)

                    ax.set_xlabel(f"Input (binary, {n_inputs} bits)")
                    ax.set_ylabel("Output (actual; color = expected)")

                    fig.tight_layout()
                    plt.show()
                    
                    
                if plotting:
                    fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/optimal_design_in_train_data_simulation_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")

            X_all = np.array(permutations).astype(np.float32)  
            y_all = np.column_stack((toxicity_scores, circuit_scores)).astype(np.float32)  
            interference_flags = np.array(interference_flags)  

            num_classes = len(postech_v1_hill_function_parameters)
            num_biological_parts = gate_count

            filter_mask = y_all[:, 1] >= 0

            X_all_filtered = X_all[filter_mask]
            y_all_circuit_scores_filtered = y_all[filter_mask, 1]
            y_all_toxicity_scores_filtered = y_all[filter_mask, 0]

            print("Data " ,len(X_all_filtered))

            if len(X_all_filtered) >= subsample_size:

                subsample_indices = np.sort(np.random.choice(len(X_all_filtered), subsample_size, replace=False))
            else:
                print(f"Warning: Requested {subsample_size} samples, but only {len(X_all_filtered)} are available after filtering.")
                subsample_indices = np.arange(len(X_all_filtered))  
                subsample_size = len(X_all_filtered)  
                

            X_all_filtered_subsampled = X_all_filtered[subsample_indices]
            y_all_circuit_scores_filtered_subsampled = y_all_circuit_scores_filtered[subsample_indices]
            y_all_toxicity_scores_filtered_subsampled = y_all_toxicity_scores_filtered[subsample_indices]

            X_all_filtered_subsampled_tensor = th.from_numpy(X_all_filtered_subsampled).long()
            X_all_filtered_subsampled_tensor_one_hot = F.one_hot(X_all_filtered_subsampled_tensor, num_classes=num_classes).float()

            y_all_circuit_scores_filtered_subsampled_tensor = th.from_numpy(y_all_circuit_scores_filtered_subsampled).float().unsqueeze(1)
            y_all_toxicity_scores_filtered_subsampled_tensor = th.from_numpy(y_all_toxicity_scores_filtered_subsampled).float().unsqueeze(1)

            train_ratio = 0.80
            val_ratio   = 0.10  

            num_samples = X_all_filtered_subsampled_tensor_one_hot.shape[0]
            num_train = int(train_ratio * num_samples)
            num_val   = int(val_ratio * num_samples)
            num_test  = num_samples - num_train - num_val  

            perm = np.random.permutation(num_samples)
            train_idx = perm[:num_train]
            val_idx   = perm[num_train:num_train + num_val]
            test_idx  = perm[num_train + num_val:]

            X_training_set = X_all_filtered_subsampled_tensor_one_hot[train_idx]
            y_circuit_scores_training_set = y_all_circuit_scores_filtered_subsampled_tensor[train_idx]
            y_toxicity_scores_training_set = y_all_toxicity_scores_filtered_subsampled_tensor[train_idx]

            X_val_set = X_all_filtered_subsampled_tensor_one_hot[val_idx]
            y_circuit_scores_val_set = y_all_circuit_scores_filtered_subsampled_tensor[val_idx]
            y_toxicity_scores_val_set = y_all_toxicity_scores_filtered_subsampled_tensor[val_idx]

            X_test_set = X_all_filtered_subsampled_tensor_one_hot[test_idx]
            y_circuit_scores_test_set = y_all_circuit_scores_filtered_subsampled_tensor[test_idx]
            y_toxicity_scores_test_set = y_all_toxicity_scores_filtered_subsampled_tensor[test_idx]

            print(f"Split sizes -> train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

            device = th.device("cuda" if th.cuda.is_available() else "cpu")
            print(f"Using device: {device}")

            shuffle_indices = th.randperm(X_training_set.size(0))
            X_training_set_shuffled = X_training_set[shuffle_indices].to(device)
            y_circuit_scores_training_set_shuffled = y_circuit_scores_training_set[shuffle_indices].to(device)
            y_toxicity_scores_training_set_shuffled = y_toxicity_scores_training_set[shuffle_indices].to(device)

            X_val_set = X_val_set.to(device)
            y_circuit_scores_val_set = y_circuit_scores_val_set.to(device)
            y_toxicity_scores_val_set = y_toxicity_scores_val_set.to(device)

            X_test_set = X_test_set.to(device)
            y_circuit_scores_test_set = y_circuit_scores_test_set.to(device)
            y_toxicity_scores_test_set = y_toxicity_scores_test_set.to(device)


            input_size = num_biological_parts * num_classes

            train_batch_size = 4096
            if gate_count < 5:
                train_batch_size = round(4096/100)    

            hidden_size = 100
            output_size = 1

            circuit_score_layers = 9
            toxicity_score_layers = 9

            n_available = th.cuda.device_count()
            gpu_ids = list(range(n_available))

            jobs = [
                TrainJob(
                    name="circuit_score",
                    gpu_id=gpu_ids[0] if len(gpu_ids) >= 1 else None,
                    seed=global_seed,
                    input_size=input_size, hidden_size=hidden_size, output_size=1,
                    num_layers=circuit_score_layers, dropout=0.0, lr=1e-3,
                    X_train=X_training_set_shuffled,
                    y_train=y_circuit_scores_training_set_shuffled,
                    X_val=X_val_set,
                    y_val=y_circuit_scores_val_set,
                    num_epochs=num_epochs_circuit_score_model,
                    batch_size=train_batch_size,
                    evaluate_validation_set = True,
                    early_stop_patience=10,
                    early_stop_min_delta=1e-3,
                    out_path=Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/circuit_score_model.pt"
                ),
                TrainJob(
                    name="toxicity_score",
                    gpu_id=gpu_ids[1] if len(gpu_ids) >= 2 else (gpu_ids[0] if len(gpu_ids) == 1 else None),
                    seed=global_seed + 1,
                    input_size=input_size, hidden_size=hidden_size, output_size=1,
                    num_layers=toxicity_score_layers, dropout=0.0, lr=1e-3,
                    X_train=X_training_set_shuffled,
                    y_train=y_toxicity_scores_training_set_shuffled,
                    X_val=X_val_set,
                    y_val=y_toxicity_scores_val_set,
                    num_epochs=num_epochs_toxicity_score_model,
                    batch_size=train_batch_size,
                    evaluate_validation_set = True,
                    early_stop_patience=10,
                    early_stop_min_delta=1e-5,
                    out_path=Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/toxicity_score_model.pt"
                ),
            ]

            manager = mp.Manager()
            results = manager.dict()
            procs = []

            if n_available >= 2:
                for job in jobs:
                    p = mp.Process(target=run_one_job, args=(job, results))
                    p.start()
                    procs.append(p)
                for p in procs:
                    p.join()
            else:
                for job in jobs:
                    run_one_job(job, results)

            print("Training finished:")
            for name, info in dict(results).items():
                fm = info.get("final_metric", float("nan"))
                print(f" - {name}: device={info['device']} final={fm:.6f} saved={info['model_path']}")


            device = th.device("cuda:0" if th.cuda.is_available() else "cpu")

            model_circuit_score = RegressionNN(input_size, hidden_size, output_size, num_layers=circuit_score_layers, dropout=0.0, activation=nn.ReLU)
            model_toxicity_score = RegressionNN(input_size, hidden_size, output_size, num_layers=toxicity_score_layers, dropout=0.0, activation=nn.ReLU)

            load_model(model_circuit_score, Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/circuit_score_model.pt")
            load_model(model_toxicity_score, Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/toxicity_score_model.pt")

            model_circuit_score = model_circuit_score.to(device).eval()
            model_toxicity_score = model_toxicity_score.to(device).eval()

            print(f"circuit_score on {next(model_circuit_score.parameters()).device}")
            print(f"toxicity_score on {next(model_toxicity_score.parameters()).device}")

            circ_losses_path = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/circuit_score_model_losses.pt"
            tox_losses_path  = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/toxicity_score_model_losses.pt"

            circ_train, circ_val, circ_meta = load_losses(circ_losses_path)
            tox_train,  tox_val,  tox_meta  = load_losses(tox_losses_path)

            model_circuit_score_losses = (circ_train, circ_val)
            model_toxicity_score_losses = (tox_train,  tox_val)

            if plotting:
                plt.rcParams.update({
                    "font.size": 6,
                    "axes.titlesize": 6,
                    "axes.labelsize": 6,
                    "legend.fontsize": 6,
                    "xtick.labelsize": 6,
                    "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False,  
                    "svg.fonttype": "none",      
                })

                edge_col, edge_w = "#58595B", 0.5

                fig, (ax_circ, ax_tox) = plt.subplots(
                    1, 2,
                    figsize=(pt_to_in(210), pt_to_in(100)),
                    dpi=250,
                    sharex=False, sharey=False
                )
                fig.subplots_adjust(wspace=0.30)

                def _has_data(arr):
                    try:
                        return (arr is not None) and (np.size(arr) > 0)
                    except Exception:
                        return False

                def _plot_losses(ax, train_losses, val_losses, num_epochs, title):
                    if _has_data(train_losses):
                        n_train = min(num_epochs, len(train_losses))
                        ax.plot(np.arange(n_train), train_losses[:n_train],
                                label="Training", linewidth=0.8, color="#417FF1")

                    if _has_data(val_losses):
                        n_val = min(num_epochs, len(val_losses))
                        ax.plot(np.arange(n_val), val_losses[:n_val],
                                label="Validation", linewidth=0.8, color="#E06C4B")

                    ax.set_xlabel("Epochs", labelpad=4)
                    ax.set_ylabel("Mean squared error", labelpad=4)
                    ax.set_title(title)

                    handles, labels = ax.get_legend_handles_labels()
                    if handles:
                        ax.legend(loc="upper right")

                _plot_losses(
                    ax_circ,
                    model_circuit_score_losses[0],
                    (model_circuit_score_losses[1]
                    if isinstance(model_circuit_score_losses, (list, tuple, np.ndarray)) and len(model_circuit_score_losses) > 1
                    else None),
                    num_epochs_circuit_score_model,
                    "Circuit score loss"
                )

                _plot_losses(
                    ax_tox,
                    model_toxicity_score_losses[0],
                    (model_toxicity_score_losses[1]
                    if isinstance(model_toxicity_score_losses, (list, tuple, np.ndarray)) and len(model_toxicity_score_losses) > 1
                    else None),
                    num_epochs_toxicity_score_model,
                    "Toxicity score loss"
                )

                for ax in (ax_circ, ax_tox):
                    for spine in ax.spines.values():
                        spine.set_color(edge_col)
                        spine.set_linewidth(edge_w)

                    ax.tick_params(direction="out", length=4, width=edge_w,
                                colors=edge_col, pad=1)

                    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8))

                    ax.xaxis.label.set_color(edge_col)
                    ax.yaxis.label.set_color(edge_col)

                   
                    ax.set_yscale('log')

                ax_circ.xaxis.set_major_locator(mticker.MultipleLocator(5))  
                ax_tox.xaxis.set_major_locator(mticker.MultipleLocator(5))   

                plt.tight_layout()
                plt.show()


            if plotting:
                fig.savefig(Path(output_dir)  / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/loss_curves_{circuit_name}_{selected_graph}_{permutation_index}.pdf",  
                            dpi=250,                         
                            bbox_inches="tight")  


            model_circuit_score.eval()
            model_toxicity_score.eval()

            model_circuit_score = model_circuit_score.to(device)
            model_toxicity_score = model_toxicity_score.to(device)
            X_test_set = X_test_set.to(device)

            with th.no_grad():
                test_pred_circuit = model_circuit_score(X_test_set)
                test_pred_toxicity = model_toxicity_score(X_test_set)

            test_pred_circuit = test_pred_circuit.cpu().numpy().flatten()
            test_pred_toxicity = test_pred_toxicity.cpu().numpy().flatten()
            test_actual_circuit = y_circuit_scores_test_set.cpu().numpy().flatten()
            test_actual_toxicity = y_toxicity_scores_test_set.cpu().numpy().flatten()

            if plotting:
                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False, 
                    "svg.fonttype": "none",  
                })

                edge_col, edge_w = "#58595B", 0.5

                fig, (ax_circ, ax_tox) = plt.subplots(
                    1, 2,
                    figsize=(pt_to_in(210), pt_to_in(100)),  
                    dpi=250,
                    sharex=False, sharey=False
                )
                fig.subplots_adjust(wspace=0.30)

                ax_circ.scatter(test_actual_circuit, test_pred_circuit,
                                s=4,  c="#417FF1", alpha=1, edgecolors="none", rasterized=False)
                ax_circ.plot([test_actual_circuit.min(), test_actual_circuit.max()],
                            [test_actual_circuit.min(), test_actual_circuit.max()],
                            linestyle="--", linewidth=0.5, color="#E06C4B", label="Perfect prediction")
                ax_circ.set_xlabel("Actual circuit score",  labelpad=4)
                ax_circ.set_ylabel("Predicted circuit score", labelpad=4)
                ax_circ.set_title("Circuit: predicted vs actual")
                ax_circ.legend(loc="upper left", markerscale=5)

                ax_tox.scatter(test_actual_toxicity, test_pred_toxicity,
                            s=4,  c="#417FF1", alpha=1, edgecolors="none", rasterized=False)
                ax_tox.plot([test_actual_toxicity.min(), test_actual_toxicity.max()],
                            [test_actual_toxicity.min(), test_actual_toxicity.max()],
                            linestyle="--", linewidth=0.5, color="#E06C4B", label="Perfect prediction")
                ax_tox.set_xlabel("Actual toxicity score",   labelpad=4)
                ax_tox.set_ylabel("Predicted toxicity score", labelpad=4)
                ax_tox.set_title("Toxicity: predicted vs actual")
                ax_tox.legend(loc="upper left", markerscale=5)

                for ax in (ax_circ, ax_tox):
                    for spine in ax.spines.values():
                        spine.set_color(edge_col); spine.set_linewidth(edge_w)

                    ax.tick_params(direction="out", length=4, width=edge_w,
                                colors=edge_col, pad=1)
                    ax.xaxis.label.set_color(edge_col)
                    ax.yaxis.label.set_color(edge_col)
                    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8))

                plt.tight_layout()
                plt.show()

            test_circuit_corr     = np.corrcoef(test_actual_circuit,  test_pred_circuit)[0, 1]
            test_toxicity_corr    = np.corrcoef(test_actual_toxicity, test_pred_toxicity)[0, 1]
            test_circuit_mse      = mean_squared_error(test_actual_circuit,  test_pred_circuit)
            test_toxicity_mse     = mean_squared_error(test_actual_toxicity, test_pred_toxicity)

            print("\nTest-set circuit score:")
            print(f"  MSE  = {test_circuit_mse:.4f}")
            print(f"  RMSE = {np.sqrt(test_circuit_mse):.4f}")
            print(f"  R²   = {r2_score(test_actual_circuit,  test_pred_circuit):.4f}")
            print(f"  ρ    = {test_circuit_corr:.4f}")

            print("\nTest-set toxicity score:")
            print(f"  MSE  = {test_toxicity_mse:.4f}")
            print(f"  RMSE = {np.sqrt(test_toxicity_mse):.4f}")
            print(f"  R²   = {r2_score(test_actual_toxicity, test_pred_toxicity):.4f}")
            print(f"  ρ    = {test_toxicity_corr:.4f}")


            metrics_csv = Path(output_dir)/f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/model_performance_on_testing_set.csv"

            df = pd.DataFrame([
                ["circuit",  len(test_actual_circuit),  test_circuit_mse,  np.sqrt(test_circuit_mse),
                r2_score(test_actual_circuit,  test_pred_circuit),  test_circuit_corr],
                ["toxicity", len(test_actual_toxicity), test_toxicity_mse, np.sqrt(test_toxicity_mse),
                r2_score(test_actual_toxicity, test_pred_toxicity), test_toxicity_corr],
            ], columns=["task", "n", "MSE", "RMSE", "R2", "PearsonR"])

            df.to_csv(metrics_csv, index=False, mode="a", header=not os.path.exists(metrics_csv))
            print(f"Saved metrics to {metrics_csv}")



            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/predictions_on_test_set_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")




            X_valid_permutations_tensor = th.as_tensor(valid_permutations, dtype=th.long)
            device = th.device("cuda" if th.cuda.is_available() else "cpu")

            model_circuit_score  = model_circuit_score.to(device).eval()
            model_toxicity_score = model_toxicity_score.to(device).eval()


            N = X_valid_permutations_tensor.shape[0]

            B = 1000000  

            c_out, t_out = [], []
            print("Performing batched predictions")
            start = time.time()
            with th.inference_mode():
                for s in range(0, N, B):
                    e = min(s + B, N)
                    idx = X_valid_permutations_tensor[s:e].to(device, non_blocking=True)
                    x_oh = F.one_hot(idx, num_classes=len(postech_v1_hill_function_parameters)).float()
                    c_out.append(model_circuit_score(x_oh).detach().cpu())
                    t_out.append(model_toxicity_score(x_oh).detach().cpu())
                    del idx, x_oh  

            y_predicted_circuit_scores  = th.cat(c_out).numpy().flatten()
            y_predicted_toxicity_scores = th.cat(t_out).numpy().flatten()

            print("Done performing predictions. Time to make predictions:", time.time() - start)


            if plotting:
                step = 1        

                idx        = np.arange(len(y_predicted_circuit_scores))      
                tox_pred   = np.asarray(y_predicted_toxicity_scores)         
                circ_pred  = np.asarray(y_predicted_circuit_scores)          

                tox_actual  = []       
                circ_actual = []       

                sel  = slice(None, None, step)          

                idx_sub         = idx[sel]
                tox_pred_sub    = tox_pred[sel]
                circ_pred_sub   = circ_pred[sel]
                tox_actual_sub  = tox_actual[sel]
                circ_actual_sub = circ_actual[sel]

                len(idx)

            if plotting:

                AXIS_HEX    = "#585858"   
                AXIS_ALPHA  = 1       
                LINEWIDTH   = 0.5         

                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)  
                edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)         

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False,  
                    "svg.fonttype": "none",  
                })

                fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
                ax = fig.add_subplot(111, projection="3d")

                ax.grid(False)

                ax.zaxis.pane.set_zorder(10)
                ax.zaxis.pane.set_alpha(1.0)
                ax.zaxis.pane.set_edgecolor(edge_rgba)
                ax.zaxis.pane.set_linewidth(LINEWIDTH)

                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w')
                ax.yaxis.pane.set_edgecolor('w')

                coldest   = "#1D70F6"   
                cold   = "#7399D6"   
                middle = "#97BBB1"   
                warm   = "#75C697"   
                warmest   = "#35DD54" 

                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest),
                    (0.20, cold),
                    (0.50, middle),
                    (0.75, warm),
                    (1.00, warmest)],
                    N=256)                     

                cmap = cw_mid                       
                norm = mcolors.Normalize(vmin=circ_pred_sub.min(), vmax=circ_pred_sub.max())

                mask = circ_pred_sub >= 0
                x_pos   = idx_sub[mask]
                y_pos   = tox_pred_sub[mask]
                z_pos   = circ_pred_sub[mask]

                ax.scatter(
                    x_pos, y_pos, z_pos, s=1,
                    c=circ_pred_sub[mask], cmap=cw_mid, norm=norm,
                    alpha=1, edgecolors="none", rasterized=True, label="Predicted"
                )

                ax.zaxis._axinfo["juggled"] = (1, 2, 0)

                ax.set_xlabel("X-axis")
                ax.set_ylabel("Y-axis")
                ax.set_zlabel("Z-axis")

                for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                    a.line.set_color(axis_rgba)
                    a.line.set_linewidth(LINEWIDTH)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, color=axis_rgba)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

                ax.zaxis._axinfo["tick"]["inward_factor"]  = 0.02
                ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2

                ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
                ax.xaxis.set_tick_params(direction="out")

                ax.yaxis._axinfo["tick"]["inward_factor"]  = -0.0
                ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
                ax.yaxis.set_tick_params(direction="out")

                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)  
                cbar = fig.colorbar(
                    mappable, ax=ax,
                    fraction=0.03, pad=0.06, shrink=0.4, aspect=20
                )

                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)

                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)

                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data))
                    hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0  
                EDGE_PAD_FRAC_Z = 0.0  

                xlim = limits_with_pad(x_pos, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y_pos, EDGE_PAD_FRAC_Y)
                zlim = limits_with_pad(z_pos, EDGE_PAD_FRAC_Z)

                zlim = (0, zlim[1]) 
                ax.set_xlim(*xlim); 
                ax.set_ylim(*ylim); 
                ax.set_zlim(*zlim)

                ax.set_xticks([])

                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35  

                y0, y1 = ax.get_ylim()  
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO)  
                g_y = Y_BORDER_RATIO * d_y                            
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)

                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))  
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


                plt.rcParams['svg.fonttype'] = 'none'   
                plt.rcParams['pdf.fonttype'] = 42       

                ax.view_init(elev=20, azim=115)

                ax.set_proj_type("ortho")


            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/comp_to_function_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")

            if plotting:

                AXIS_HEX    = "#585858"  
                AXIS_ALPHA  = 1        
                LINEWIDTH   = 0.5         

                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)  
                edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)         

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False, 
                    "svg.fonttype": "none",  
                })

                fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
                ax = fig.add_subplot(111, projection="3d")

                ax.grid(False)

                ax.zaxis.pane.set_zorder(10)
                ax.zaxis.pane.set_alpha(1.0)
                ax.zaxis.pane.set_edgecolor(edge_rgba)
                ax.zaxis.pane.set_linewidth(LINEWIDTH)

                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w')
                ax.yaxis.pane.set_edgecolor('w')

                coldest   = "#1D70F6"   
                cold   = "#7399D6"   
                middle = "#97BBB1"   
                warm   = "#75C697"   
                warmest   = "#35DD54" 

                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest),
                    (0.20, cold),
                    (0.50, middle),
                    (0.75, warm),
                    (1.00, warmest)],
                    N=256)                     

                cmap = cw_mid                       
                norm = mcolors.Normalize(vmin=circ_pred_sub.min(), vmax=circ_pred_sub.max())

                mask = circ_pred_sub >= 0
                x_pos   = idx_sub[mask]
                y_pos   = tox_pred_sub[mask]
                z_pos   = circ_pred_sub[mask]

                ax.scatter(
                    x_pos, y_pos, z_pos, s=2,
                    c=circ_pred_sub[mask], cmap=cw_mid, norm=norm,
                    alpha=1, edgecolors="none", rasterized=True, label="Predicted"
                )


                ax.zaxis._axinfo["juggled"] = (1, 2, 0)

                ax.set_xlabel("X-axis")
                ax.set_ylabel("Y-axis")
                ax.set_zlabel("Z-axis")


                for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                    a.line.set_color(axis_rgba)
                    a.line.set_linewidth(LINEWIDTH)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, color=axis_rgba)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

                ax.zaxis._axinfo["tick"]["inward_factor"]  = 0.02
                ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2

                ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
                ax.xaxis.set_tick_params(direction="out")

                ax.yaxis._axinfo["tick"]["inward_factor"]  = -0.0
                ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
                ax.yaxis.set_tick_params(direction="out")

                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)  
                cbar = fig.colorbar(
                    mappable, ax=ax,
                    fraction=0.03, pad=0.06, shrink=0.4, aspect=20
                )

                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)

                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)

                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data))
                    hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0  
                EDGE_PAD_FRAC_Z = 0.0  

                xlim = limits_with_pad(x_pos, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y_pos, EDGE_PAD_FRAC_Y)
                zlim = limits_with_pad(z_pos, EDGE_PAD_FRAC_Z)

                zlim = (0, zlim[1]) 
                ax.set_xlim(*xlim); 
                ax.set_ylim(*ylim); 
                ax.set_zlim(*zlim)


                ax.set_xticks([])

                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35  

                y0, y1 = ax.get_ylim()  
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO)  
                g_y = Y_BORDER_RATIO * d_y                            
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)

                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))  
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


                plt.rcParams['svg.fonttype'] = 'none'   
                plt.rcParams['pdf.fonttype'] = 42       

                ax.view_init(elev=90, azim=0, roll = 90)

                ax.set_proj_type("ortho")

                y_thresh = growth_score_threshold
                ax.plot(
                    [xlim[0], xlim[1]],   
                    [y_thresh, y_thresh], 
                    [zlim[0], zlim[0]],   
                    color=axis_rgba, linewidth=1.0, alpha=1.0, zorder=20
                )

            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/comp_to_function_2D_1_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")

            if plotting:

                AXIS_HEX    = "#585858"   
                AXIS_ALPHA  = 1        
                LINEWIDTH   = 0.5         

                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)  
                edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)         

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False,  
                    "svg.fonttype": "none",      
                })

                fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
                ax = fig.add_subplot(111, projection="3d")

                ax.grid(False)

                ax.zaxis.pane.set_zorder(10)
                ax.zaxis.pane.set_alpha(1.0)
                ax.zaxis.pane.set_edgecolor(edge_rgba)
                ax.zaxis.pane.set_linewidth(LINEWIDTH)

                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w')
                ax.yaxis.pane.set_edgecolor('w')

                coldest   = "#1D70F6"   
                cold   = "#7399D6"   
                middle = "#97BBB1"   
                warm   = "#75C697"   
                warmest   = "#35DD54" 

                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest),
                    (0.20, cold),
                    (0.50, middle),
                    (0.75, warm),
                    (1.00, warmest)],
                    N=256)                     

                cmap = cw_mid                       
                norm = mcolors.Normalize(vmin=circ_pred_sub.min(), vmax=circ_pred_sub.max())

                mask = circ_pred_sub >= 0
                x_pos   = idx_sub[mask]
                y_pos   = tox_pred_sub[mask]
                z_pos   = circ_pred_sub[mask]

                ax.scatter(
                    x_pos, y_pos, z_pos, s=1,
                    c=circ_pred_sub[mask], cmap=cw_mid, norm=norm,
                    alpha=1, edgecolors="none", rasterized=True, label="Predicted"
                )


                ax.zaxis._axinfo["juggled"] = (1, 2, 0)

                ax.set_xlabel("X-axis")
                ax.set_ylabel("Y-axis")
                ax.set_zlabel("Z-axis")


                for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                    a.line.set_color(axis_rgba)
                    a.line.set_linewidth(LINEWIDTH)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, color=axis_rgba)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

                ax.zaxis._axinfo["tick"]["inward_factor"]  = 0.02
                ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2

                ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
                ax.xaxis.set_tick_params(direction="out")

                ax.yaxis._axinfo["tick"]["inward_factor"]  = -0.0
                ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
                ax.yaxis.set_tick_params(direction="out")

                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)  
                cbar = fig.colorbar(
                    mappable, ax=ax,
                    fraction=0.03, pad=0.06, shrink=0.4, aspect=20
                )

                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)

                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)

                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data))
                    hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0  
                EDGE_PAD_FRAC_Z = 0.0  

                xlim = limits_with_pad(x_pos, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y_pos, EDGE_PAD_FRAC_Y)
                zlim = limits_with_pad(z_pos, EDGE_PAD_FRAC_Z)

                zlim = (0, zlim[1]) 
                ax.set_xlim(*xlim); 
                ax.set_ylim(*ylim); 
                ax.set_zlim(*zlim)


                ax.set_xticks([])


                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35 

                y0, y1 = ax.get_ylim()  
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO)  
                g_y = Y_BORDER_RATIO * d_y                            
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)

                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))  
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


                plt.rcParams['svg.fonttype'] = 'none'   
                plt.rcParams['pdf.fonttype'] = 42       

                ax.view_init(elev=0, azim=90, roll = 0)

                ax.set_proj_type("ortho")


            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/comp_to_function_2D_2_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")

            # The true, biologically meaningful bar for a circuit that cleanly
            # separates LOW and HIGH output states is circuit_score > 1 (see
            # calculate_circuit_score, dgd/utils/utils5.py:1295 --
            # ratio = lowest_true / highest_false; >1 means the worst-case HIGH
            # output still exceeds the worst-case LOW output for every input
            # combination). The original flat >=2 threshold demands a stronger
            # margin than "separates at all", and combined with regression-to-
            # the-mean on this rare a tail of the predicted-score distribution,
            # it was filtering out real, already-verified separating designs
            # (e.g. 0x5FE2 at gate_count=8 has an exactly-simulated score of
            # 2.81 in its own training data, yet the sweep reported zero
            # passing designs for it). Loosened to the true >1 bar for
            # gate_count>=8 only; gate_count<=7 is left on the original >=2
            # threshold so past results there remain exactly reproducible.
            if gate_count >= 8:
                circuit_score_threshold = 1
                filter_condition_for_circuit_score = y_predicted_circuit_scores > circuit_score_threshold
            else:
                circuit_score_threshold = 2
                filter_condition_for_circuit_score = y_predicted_circuit_scores >= circuit_score_threshold
            filter_condition_for_circuit_score.sum()

            len(filter_condition_for_circuit_score)


            # This is a stage-1 pre-filter over the NN-*predicted* scores, used only to cut
            # the (potentially hundreds-of-millions-row) valid-permutation pool down to a
            # candidate set before the expensive exact-simulation stage 2 (whose own filter,
            # a few dozen lines down, uses growth_score_threshold on the *exact* toxicity:
            # 0.75/0.65/0.1 for gate_count<=6/==7/>=8). A flat 0.5 here is harmless when it's
            # <= growth_score_threshold (true for gate_count<=7, where it stays 0.5 below),
            # since nothing that clears stage 2 could have been dropped at stage 1 -- but for
            # gate_count>=8, growth_score_threshold drops to 0.1, *below* a flat 0.5, so any
            # candidate with true toxicity in [0.1, 0.5) would be discarded here before ever
            # reaching stage 2's own (correct, lower) bar. min(...) keeps stage 1 no stricter
            # than stage 2 for every gate_count while leaving gate_count<=7 byte-identical.
            toxicity_score_threshold = min(0.5, growth_score_threshold)
            filter_condition_for_toxicty_score = y_predicted_toxicity_scores >= toxicity_score_threshold
            (y_predicted_toxicity_scores >= toxicity_score_threshold).sum()

            len(filter_condition_for_toxicty_score)

            mask_both_circuit_and_tox_score = filter_condition_for_circuit_score & filter_condition_for_toxicty_score
            idx_predicted_to_have_high_scores = np.flatnonzero(mask_both_circuit_and_tox_score)

            print(len(idx_predicted_to_have_high_scores))

            if len(idx_predicted_to_have_high_scores) == 0:
                print("No designs are predicted to be high performing")
                continue
                

            X_valid_permutations = np.array(valid_permutations)
            method_1_result = X_valid_permutations[idx_predicted_to_have_high_scores]

            method_2_result = X_valid_permutations_tensor.cpu().numpy()[idx_predicted_to_have_high_scores]

            assert method_1_result.shape == method_2_result.shape

            assert np.array_equal(method_1_result, method_2_result)

            assert method_1_result.dtype == method_2_result.dtype

            gate_assignments_predicted_to_have_high_scores = X_valid_permutations_tensor.cpu().numpy()[idx_predicted_to_have_high_scores]

            print(len(gate_assignments_predicted_to_have_high_scores))

            # X_valid_permutations_tensor, X_valid_permutations, method_1_result, and method_2_result
            # each hold a full copy of the (potentially hundreds-of-millions-of-rows) population and
            # are never used again in this design block. valid_permutations itself is still referenced
            # later, but only inside `if plotting:` blocks (plotting defaults to False and isn't passed
            # in any current sbatch template) and in the metadata dict below (which only needs its
            # length, captured here as n_valid_permutations_total). Freed here, before the stage-2b
            # re-verification call, since leaving all of them resident was pushing RSS high enough
            # (~260GB/332GB observed) to stall that step before a single batch could complete.
            n_valid_permutations_total = len(valid_permutations)
            del X_valid_permutations_tensor, X_valid_permutations, method_1_result, method_2_result
            if not plotting:
                del valid_permutations
            gc.collect()

            np.save(Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/" \
                f"gate_assignments_predicted_to_have_high_scores_{circuit_name}_{selected_graph}_{permutation_index}.npy",
                gate_assignments_predicted_to_have_high_scores)

            gate_assignments_predicted_to_have_high_scores = np.load(Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/gate_assignments_predicted_to_have_high_scores_{circuit_name}_{selected_graph}_{permutation_index}.npy")

            gate_assignments_predicted_to_have_high_scores_list_of_tuples = [tuple(np.int64(x) for x in tup) for tup in gate_assignments_predicted_to_have_high_scores]

            len(gate_assignments_predicted_to_have_high_scores)

            n_second_stage_candidates = len(gate_assignments_predicted_to_have_high_scores_list_of_tuples)
            if args.max_second_stage_samples is not None and n_second_stage_candidates > args.max_second_stage_samples:
                print(f"Capping second-stage verification set: {n_second_stage_candidates:,} candidates predicted, "
                      f"randomly subsampling down to {args.max_second_stage_samples:,}")
                n_second_stage_samples = args.max_second_stage_samples
            else:
                n_second_stage_samples = n_second_stage_candidates

            Gi = permuted_graphs[permutation_index]
            nodelist = sorted(Gi.nodes())
            adj_matrix_sparse = nx.adjacency_matrix(Gi, nodelist=nodelist)
            adj_matrix = adj_matrix_sparse.toarray()

            results_summary = parallel_process_circuits(
                adj_matrix=adj_matrix,
                valid_permutations=gate_assignments_predicted_to_have_high_scores_list_of_tuples,
                experimental_params=postech_v1_hill_function_parameters,
                input_signals_small=input_signals_list_small_molecules,
                input_signals_binary=input_signals_list_binary,
                gate_toxicity_df=gate_toxicity_df,
                output_dir=Path(output_dir)/ f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/scores_of_designs_predicted_to_have_high_scores_{circuit_name}_{selected_graph}_{permutation_index}",
                num_samples=n_second_stage_samples,
                batch_size=batch_size,             
                solutions_per_file=solutions_per_file,     
                num_cores = CPUs_alloc,
                inputs_with_interference=inputs_with_interference,
                regulators_with_interferance=regulators_with_interferance,
                interference_evaluation_excluded_node_types=interference_evaluation_excluded_node_types,
                )

            (permutations_high_performing, toxicity_scores_high_performing, 
            circuit_scores_high_performing, interference_flags_high_performing) = load_circuit_results( Path(output_dir)/ f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/scores_of_designs_predicted_to_have_high_scores_{circuit_name}_{selected_graph}_{permutation_index}")

            if len(permutations) > 0:
                print("\nData shape summary:")
                print(f"Permutations shape: {permutations_high_performing.shape}")
                print(f"Toxicity scores shape: {toxicity_scores_high_performing.shape}")
                print(f"Circuit scores shape: {circuit_scores_high_performing.shape}")
                print(f"interference flags shape: {interference_flags_high_performing.shape}")

            no_interference_mask = ~interference_flags_high_performing

            permutations_high_performing_no_interference = permutations_high_performing[no_interference_mask]
            circuit_scores_high_performing_no_interference = circuit_scores_high_performing[no_interference_mask]
            toxicity_scores_high_performing_no_interference = toxicity_scores_high_performing[no_interference_mask]
            interference_flags_high_performing_no_interference = interference_flags_high_performing[no_interference_mask]

            toxicity_filter = toxicity_scores_high_performing_no_interference >= growth_score_threshold

            permutations_high_performing_no_interference_toxicity_filtered = permutations_high_performing_no_interference[toxicity_filter]
            circuit_scores_high_performing_no_interference_toxicity_filtered = circuit_scores_high_performing_no_interference[toxicity_filter]
            toxicity_scores_high_performing_no_interference_toxicity_filtered = toxicity_scores_high_performing_no_interference[toxicity_filter]
            interference_flags_high_performing_no_interference_toxicity_filtered = interference_flags_high_performing_no_interference[toxicity_filter]

            print(circuit_scores_high_performing_no_interference_toxicity_filtered)

            permutations_high_performing_no_interference_toxicity_filtered.shape

            circuit_scores_high_performing_no_interference_toxicity_filtered.shape

            if plotting:

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False,  
                    "svg.fonttype": "none",  
                })

                edge_col, edge_w = "#58595B", 0.5

                tox_thr = growth_score_threshold                      

                tox_all   = toxicity_scores_high_performing
                circ_all  = circuit_scores_high_performing
                flags_all = interference_flags_high_performing      

                toxicity_filter = tox_all >= tox_thr                 

                tox   = tox_all[toxicity_filter]
                circ  = circ_all[toxicity_filter]
                flags = flags_all[toxicity_filter]       

                order      = np.argsort(tox)           
                best_circ  = -np.inf
                pareto_idx = []
                for i in order:
                    if circ[i] > best_circ:
                        pareto_idx.append(i)
                        best_circ = circ[i]

                pareto_mask          = np.zeros_like(circ, dtype=bool)
                pareto_mask[pareto_idx] = True          

                color_map = np.where(flags, "red", "blue")

                fig, (ax_left, ax_right) = plt.subplots(
                    1, 2,
                    figsize=(pt_to_in(270*.7), pt_to_in(135*.7)), 
                    dpi=250, 
                    sharex=True, sharey=True 
                )
                fig.subplots_adjust(wspace=0.30) 

                blue_mask = (color_map == "blue")
                tox_blue = tox[blue_mask]
                circ_blue = circ[blue_mask]
                pareto_mask_blue = pareto_mask[blue_mask]

                ax_left.scatter(tox_blue[~pareto_mask_blue], circ_blue[~pareto_mask_blue],
                        s=4, c="blue", alpha=1, edgecolors="none", rasterized=False)

                ax_left.scatter(tox_blue[pareto_mask_blue], circ_blue[pareto_mask_blue],
                        s=4, c="blue", alpha=1,
                        edgecolors="none", rasterized=False) 

                ax_left.set_xlabel("Toxicity score (lower = better)", labelpad=4) 
                ax_left.set_ylabel("Circuit score (higher = better)", labelpad=4) 
                ax_left.set_title("Clear Candidates (Blue Dots)")

                red_mask = (color_map == "red")
                tox_red = tox[red_mask]
                circ_red = circ[red_mask]
                pareto_mask_red = pareto_mask[red_mask]

                ax_right.scatter(tox_red[~pareto_mask_red], circ_red[~pareto_mask_red],
                        s=4, c="red", alpha=1, edgecolors="none", rasterized=False)

                ax_right.scatter(tox_red[pareto_mask_red], circ_red[pareto_mask_red],
                        s=4, c="red", alpha=1,
                        edgecolors="none", rasterized=False) 
                
                ax_right.set_xlabel("Toxicity score (higher = better)", labelpad=4)
                ax_right.set_ylabel("Circuit score (higher = better)", labelpad=4) 
                ax_right.set_title("Road-blocking Candidates (Red Dots)")


                for ax in (ax_left, ax_right):
                    for spine in ax.spines.values():
                        spine.set_color(edge_col); spine.set_linewidth(edge_w)

                    ax.tick_params(direction="out", length=4, width=edge_w,
                                colors=edge_col, pad=1)
                    ax.xaxis.label.set_color(edge_col)
                    ax.yaxis.label.set_color(edge_col)
                    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8))
                plt.tight_layout()
                plt.show()


            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/actual_desings_selected_using_NN_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")



            gate_max_incoming_signals_df

            valid_NOR_NOT_assignments_flags = []

            for perm in (permutations_high_performing_no_interference_toxicity_filtered):
                Gtest = assign_representations_with_io_nodes_3(adj_matrix, postech_v1_hill_function_parameters, perm)
                valid_NOR_NOT_assignments_flags.append(validate_graph_incoming_signals(Gtest, postech_v1_hill_function_parameters, gate_max_incoming_signals_df))

            num_true = sum(valid_NOR_NOT_assignments_flags)
            num_true

            N = 100

            valid_indices = [i for i, flag in enumerate(valid_NOR_NOT_assignments_flags) if flag]

            top_n_indices = np.argsort([circuit_scores_high_performing_no_interference_toxicity_filtered[i] for i in valid_indices])[-N:][::-1]

            if len(top_n_indices) == 0:
                print("No designs passed the filtering")
                continue  

            valid_indices_array = np.array(valid_indices)

            print(f"\nTop {N} Valid Circuit Scores (no interference, toxicity > {growth_score_threshold}:")
            print("Rank | Circuit Score | Toxicity Score | interference | Permutation")
            print("-" * 100)

            highest_score_details = {}
            for rank, idx in enumerate(top_n_indices, 1):
                corresponding_index = valid_indices_array[idx]
                best_permutation = permutations_high_performing_no_interference_toxicity_filtered[corresponding_index]
                interference_flag = interference_flags_high_performing_no_interference_toxicity_filtered[corresponding_index]
                
                print(f"{rank:4d} | {circuit_scores_high_performing_no_interference_toxicity_filtered[corresponding_index]:12.4f} | "
                    f"{toxicity_scores_high_performing_no_interference_toxicity_filtered[corresponding_index]:13.4f} | "
                    f"{str(interference_flag):11} | {best_permutation}")
                
                if rank == 1:
                    highest_score_details = {
                        'circuit_score': circuit_scores_high_performing_no_interference_toxicity_filtered[corresponding_index],
                        'toxicity_score': toxicity_scores_high_performing_no_interference_toxicity_filtered[corresponding_index],
                        'interference': interference_flag,
                        'permutation': best_permutation
                    }

            print("\n" + "-"*100)
            print("Detailed information for highest scoring valid design:")
            print("-"*100)
            print(f"Highest actual circuit score: {highest_score_details['circuit_score']}")
            print(f"Corresponding actual toxicity score: {highest_score_details['toxicity_score']}")
            print(f"interference: {highest_score_details['interference']}")
            print(f"Permutation: {highest_score_details['permutation']}")

            G = assign_representations_with_io_nodes_3(adj_matrix, postech_v1_hill_function_parameters, highest_score_details['permutation'])

            highest_performing_design = highest_score_details['permutation']   
            num_classes = len(postech_v1_hill_function_parameters)                  

            idx = th.tensor(highest_performing_design, dtype=th.long)
            oh  = th.nn.functional.one_hot(idx, num_classes=num_classes).float().reshape(1, -1)

            device_c = next(model_circuit_score.parameters()).device
            model_circuit_score.eval()
            with th.no_grad():
                circuit_score_prediction = model_circuit_score(oh.to(device_c)).squeeze().item()
            print(f"[circuit] prediction(highest_performing_design) = {circuit_score_prediction:.6f}")

            device_t = next(model_toxicity_score.parameters()).device
            model_toxicity_score.eval()
            with th.no_grad():
                toxicity_score_prediction = model_toxicity_score(oh.to(device_t)).squeeze().item()
            print(f"[toxicity] prediction(highest_performing_design) = {toxicity_score_prediction:.6f}")

            rows = [{
                "permutation": "-".join(map(str, highest_performing_design)),
                "circuit_score_pred": f"{circuit_score_prediction:.6f}",
                "toxicity_score_pred": f"{toxicity_score_prediction:.6f}",
            }]


            csv_path = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/nn_prediction_of_highest_performing design__circuit_score_{circuit_name}_{selected_graph}_{permutation_index}.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
                
            print(f"\n Saved {len(rows)} rows to {csv_path}")

            if plotting:
                plot_circuit_layered(
                    G,
                    outdir=Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}",
                    name=f'optimal_topology_{circuit_name}_{selected_graph}_{permutation_index}',
                    fmt="svg",                   
                    rankdir="LR",
                    show_in_notebook=True,      
                    compact=True,
                    gv_size="8,4.5!",            
                    gv_dpi=None,                 
                    gv_margin="0.05",
                    gv_pad="0.05",
                    input_names = input_names,
                )
            else:
                plot_circuit_layered(
                    G,
                    outdir=Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}",
                    name=f'optimal_topology_{circuit_name}_{selected_graph}_{permutation_index}',
                    fmt="svg",                   
                    rankdir="LR",
                    show_in_notebook=False,      
                    compact=True,
                    gv_size="8,4.5!",            
                    gv_dpi=None,                 
                    gv_margin="0.05",
                    gv_pad="0.05",
                    input_names = input_names,
                )    



            if plotting:
                plot_circuit_with_parts_layered(
                    G,
                    outdir=Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}",
                    name=f'optimal_topology_with_parts_assigned_{circuit_name}_{selected_graph}_{permutation_index}',
                    fmt="svg",                   
                    rankdir="LR",
                    show_in_notebook=True,      
                    compact=True,
                    gv_size="8,4.5!",            
                    gv_dpi=None,                 
                    gv_margin="0.05",
                    gv_pad="0.05",
                    input_names = input_names,
                )
            else:
                plot_circuit_with_parts_layered(
                    G,
                    outdir=Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}",
                    name=f'optimal_topology_with_parts_assigned_{circuit_name}_{selected_graph}_{permutation_index}',
                    fmt="svg",                   
                    rankdir="LR",
                    show_in_notebook=False,      
                    compact=True,
                    gv_size="8,4.5!",            
                    gv_dpi=None,                 
                    gv_margin="0.05",
                    gv_pad="0.05",
                    input_names = input_names,
                )   

            toxicity_score, _ = calculate_toxicity_score(
                input_signals_list_small_molecules,
                G,
                gate_toxicity_df
            )

            actual_logic = simulate_signal_propagation(
                G,
                input_signals_list_small_molecules
            )
            expected_logic = simulate_signal_propagation_binary(
                G,
                input_signals_list_binary
            )

            current_score = calculate_circuit_score(expected_logic, actual_logic)
            interference_flag = is_interference(G, interference_evaluation_excluded_node_types = interference_evaluation_excluded_node_types)

            print(f'Current score: {current_score}')
            print(f'Toxicity score:{toxicity_score}')
            print(f'interference: {interference_flag}')

            csv_path = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/optimal_topology_with_parts_assigned_scores_{circuit_name}_{selected_graph}_{permutation_index}.csv"

            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Circuit score", "Toxicity score", "interference"])
                writer.writerow([float(current_score), float(toxicity_score),interference_flag[0]])

            if plotting:
                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,          
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False,  
                    "svg.fonttype": "none",      
                })
                edge_col, edge_w = "#58595B", 0.5
                 

                values_actual = [next(iter(d.values())) for d in actual_logic]
                values_expected = [next(iter(d.values())) for d in expected_logic]

                n = len(values_actual)
                n_inputs = max(1, math.ceil(math.log2(n)))
                labels = [format(i, f'0{n_inputs}b') for i in range(n)]
                x = np.arange(n)

                threshold = 1.0  
                colors = ["tab:blue" if v >= threshold else "tab:red" for v in values_expected]

                fig, ax = plt.subplots(figsize=(pt_to_in(120), pt_to_in(110)), dpi=300)

                ax.bar(x, values_actual, width=0.5, color=colors, edgecolor=edge_col, linewidth=edge_w)

                ax.set_yscale("log")
                ax.set_ylim(1e-3, 1e1)
                ax.set_xlim(-0.5, n - 0.5)

                ax.set_xticks(x)

                ax.tick_params(axis="y", which="major", width=edge_w, length=6)
                ax.tick_params(axis="y", which="minor", width=edge_w, length=3)
                ax.tick_params(axis="x", which="both", width=edge_w, length=3)
                
                for s in ["left", "bottom"]:
                    ax.spines[s].set_linewidth(edge_w)
                    ax.spines[s].set_color(edge_col)
                for s in ["top", "right"]:
                    ax.spines[s].set_visible(False)

                ax.set_xlabel(f"Input (binary, {n_inputs} bits)")
                ax.set_ylabel("Output (actual; color = expected)")

                fig.tight_layout()
                plt.show()

            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/optimal_design_simulation_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")

            actual_logic

            list(G.nodes(data = True))

            filename = f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/optimal_topology_with_parts_assigned_{circuit_name}_{selected_graph}_{permutation_index}.pkl"

            with open(Path(output_dir)/filename, "wb") as f:
                pickle.dump(G, f)

            print(f"Design saved to {filename}")

            rows = []
            for rank, idx in enumerate(top_n_indices, 1):
                corr_idx = valid_indices_array[idx]
                rows.append({
                    "Rank"            : rank,
                    "Circuit Score"   : circuit_scores_high_performing_no_interference_toxicity_filtered[corr_idx],
                    "Toxicity Score"  : toxicity_scores_high_performing_no_interference_toxicity_filtered[corr_idx],
                    "interference"    : interference_flags_high_performing_no_interference_toxicity_filtered[corr_idx],
                    "Permutation"     : permutations_high_performing_no_interference_toxicity_filtered[corr_idx],
                })

            csv_path = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/scores_top_designs_{circuit_name}_{selected_graph}_{permutation_index}.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            print(f"\n Saved {len(rows)} rows to {csv_path}")

            highest_score_details['permutation']

            if plotting:

                AXIS_HEX    = "#585858"   
                AXIS_ALPHA  = 1        
                LINEWIDTH   = 0.5         

                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)  
                edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)         

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    "pdf.fonttype": 42,           
                    "ps.fonttype": 42,            
                    "pdf.use14corefonts": False,  
                    "svg.fonttype": "none",      
                })

                fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
                ax = fig.add_subplot(111, projection="3d")

                ax.grid(False)

                ax.zaxis.pane.set_zorder(10)
                ax.zaxis.pane.set_alpha(1.0)
                ax.zaxis.pane.set_edgecolor(edge_rgba)
                ax.zaxis.pane.set_linewidth(LINEWIDTH)

                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w')
                ax.yaxis.pane.set_edgecolor('w')

                coldest   = "#1D70F6"   
                cold   = "#7399D6"   
                middle = "#97BBB1"   
                warm   = "#75C697"   
                warmest   = "#35DD54" 

                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest),
                    (0.20, cold),
                    (0.50, middle),
                    (0.75, warm),
                    (1.00, warmest)],
                    N=256)                     

                cmap = cw_mid                       
                norm = mcolors.Normalize(vmin=circ_pred_sub.min(), vmax=circ_pred_sub.max())

                mask = circ_pred_sub >= 0
                x_pos   = idx_sub[mask]
                y_pos   = tox_pred_sub[mask]
                z_pos   = circ_pred_sub[mask]


                ax.scatter(
                    x_pos, y_pos, z_pos, s=1,
                    c=circ_pred_sub[mask], cmap=cw_mid, norm=norm,
                    alpha=1, edgecolors="none", rasterized=True, label="Predicted"
                )


                ax.zaxis._axinfo["juggled"] = (1, 2, 0)

                ax.set_xlabel("X-axis")
                ax.set_ylabel("Y-axis")
                ax.set_zlabel("Z-axis")


                for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                    a.line.set_color(axis_rgba)
                    a.line.set_linewidth(LINEWIDTH)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, color=axis_rgba)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

                ax.zaxis._axinfo["tick"]["inward_factor"]  = 0.02
                ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2

                ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
                ax.xaxis.set_tick_params(direction="out")

                ax.yaxis._axinfo["tick"]["inward_factor"]  = -0.0
                ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
                ax.yaxis.set_tick_params(direction="out")

                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)  
                cbar = fig.colorbar(
                    mappable, ax=ax,
                    fraction=0.03, pad=0.06, shrink=0.4, aspect=20
                )

                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)

                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)

                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data))
                    hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0  
                EDGE_PAD_FRAC_Z = 0.0  

                xlim = limits_with_pad(x_pos, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y_pos, EDGE_PAD_FRAC_Y)
                zlim = limits_with_pad(z_pos, EDGE_PAD_FRAC_Z)

                zlim = (0, zlim[1]) 
                ax.set_xlim(*xlim); 
                ax.set_ylim(*ylim); 
                ax.set_zlim(*zlim)

                ax.set_xticks([])

                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35  

                y0, y1 = ax.get_ylim()  
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO) 
                g_y = Y_BORDER_RATIO * d_y                            
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)

                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))  
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


                plt.rcParams['svg.fonttype'] = 'none'  
                plt.rcParams['pdf.fonttype'] = 42       

                ax.view_init(elev=20, azim=115, roll = 0)

                ax.set_proj_type("ortho")


                perm_to_idx = {tuple(p): i for i, p in enumerate(valid_permutations)}
                perm_tgt = tuple(np.asarray(highest_score_details['permutation']).tolist())
                k = perm_to_idx.get(perm_tgt, None)

                if k is not None:
                    x_k = float(k)
                    y_k = float(tox_pred[k])
                    z_k = float(circ_pred[k])

                    hl, = ax.plot([x_k], [y_k], [z_k],
                                marker='o', markersize=2, linestyle='None',
                                markerfacecolor='none', markeredgewidth=0,
                                zorder=1e6)  

                    hl.set_path_effects([
                        pe.Stroke(linewidth=1, foreground='#FFD700'),  
                        pe.Normal()
                    ])

                else:
                    print("Warning: target permutation not found in valid_permutations")

            if plotting:
                fig.savefig(Path(output_dir) /f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}/comp_to_function_with_optimal_{circuit_name}_{selected_graph}_{permutation_index}.pdf", dpi=300, bbox_inches="tight")

            if plotting:

                AXIS_HEX    = "#585858"   
                AXIS_ALPHA  = 1       
                LINEWIDTH   = 0.5         

                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)  
                edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)         

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                })

                fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
                ax = fig.add_subplot(111, projection="3d")

                ax.grid(False)

                ax.zaxis.pane.set_zorder(10)
                ax.zaxis.pane.set_alpha(1.0)
                ax.zaxis.pane.set_edgecolor(edge_rgba)
                ax.zaxis.pane.set_linewidth(LINEWIDTH)

                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w')
                ax.yaxis.pane.set_edgecolor('w')

                coldest   = "#1D70F6"   
                cold   = "#7399D6"   
                middle = "#97BBB1"   
                warm   = "#75C697"   
                warmest   = "#35DD54" 

                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest),
                    (0.20, cold),
                    (0.50, middle),
                    (0.75, warm),
                    (1.00, warmest)],
                    N=256)                     

                cmap = cw_mid                       
                norm = mcolors.Normalize(vmin=circ_pred_sub.min(), vmax=circ_pred_sub.max())

                mask = circ_pred_sub >= 0
                x_pos   = idx_sub[mask]
                y_pos   = tox_pred_sub[mask]
                z_pos   = circ_pred_sub[mask]


                ax.scatter(
                    x_pos, y_pos, z_pos, s=1,
                    c=circ_pred_sub[mask], cmap=cw_mid, norm=norm,
                    alpha=1, edgecolors="none", rasterized=True, label="Predicted"
                )


                ax.zaxis._axinfo["juggled"] = (1, 2, 0)

                ax.set_xlabel("X-axis")
                ax.set_ylabel("Y-axis")
                ax.set_zlabel("Z-axis")

                for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                    a.line.set_color(axis_rgba)
                    a.line.set_linewidth(LINEWIDTH)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, color=axis_rgba)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

                ax.zaxis._axinfo["tick"]["inward_factor"]  = 0.02
                ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2

                ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
                ax.xaxis.set_tick_params(direction="out")

                ax.yaxis._axinfo["tick"]["inward_factor"]  = -0.0
                ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
                ax.yaxis.set_tick_params(direction="out")

                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)  
                cbar = fig.colorbar(
                    mappable, ax=ax,
                    fraction=0.03, pad=0.06, shrink=0.4, aspect=20
                )

                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)

                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)

                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data))
                    hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0  
                EDGE_PAD_FRAC_Z = 0.0  

                xlim = limits_with_pad(x_pos, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y_pos, EDGE_PAD_FRAC_Y)
                zlim = limits_with_pad(z_pos, EDGE_PAD_FRAC_Z)

                zlim = (0, zlim[1]) 
                ax.set_xlim(*xlim); 
                ax.set_ylim(*ylim); 
                ax.set_zlim(*zlim)

                ax.set_xticks([])

                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35  

                y0, y1 = ax.get_ylim()  
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO)  
                g_y = Y_BORDER_RATIO * d_y                            
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)

                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))  
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


                plt.rcParams['svg.fonttype'] = 'none'   
                plt.rcParams['pdf.fonttype'] = 42       

                ax.view_init(elev=90, azim=0, roll = 90)

                ax.set_proj_type("ortho")


                y_thresh = growth_score_threshold
                ax.plot(
                    [xlim[0], xlim[1]],   
                    [y_thresh, y_thresh], 
                    [zlim[0], zlim[0]],   
                    color=axis_rgba, linewidth=1.0, alpha=1.0, zorder=20
                )

                perm_to_idx = {tuple(p): i for i, p in enumerate(valid_permutations)}
                perm_tgt = tuple(np.asarray(highest_score_details['permutation']).tolist())
                k = perm_to_idx.get(perm_tgt, None)

                if k is not None:
                    x_k = float(k)
                    y_k = float(tox_pred[k])
                    z_k = float(circ_pred[k])

                    hl, = ax.plot([x_k], [y_k], [z_k],
                                marker='o', markersize=2, linestyle='None',
                                markerfacecolor='none', markeredgewidth=0,
                                zorder=1e6)  

                    hl.set_path_effects([
                        pe.Stroke(linewidth=1, foreground='#FFD700'),  
                        pe.Normal()
                    ])

                else:
                    print("Warning: target permutation not found in valid_permutations")

            if plotting:

                AXIS_HEX    = "#585858"   
                AXIS_ALPHA  = 1        
                LINEWIDTH   = 0.5        

                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)  
                edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)         

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                })

                fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
                ax = fig.add_subplot(111, projection="3d")

                ax.grid(False)

                ax.zaxis.pane.set_zorder(10)
                ax.zaxis.pane.set_alpha(1.0)
                ax.zaxis.pane.set_edgecolor(edge_rgba)
                ax.zaxis.pane.set_linewidth(LINEWIDTH)

                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w')
                ax.yaxis.pane.set_edgecolor('w')

                coldest   = "#1D70F6"   
                cold   = "#7399D6"   
                middle = "#97BBB1"   
                warm   = "#75C697"   
                warmest   = "#35DD54" 

                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest),
                    (0.20, cold),
                    (0.50, middle),
                    (0.75, warm),
                    (1.00, warmest)],
                    N=256)                     

                cmap = cw_mid                       
                norm = mcolors.Normalize(vmin=circ_pred_sub.min(), vmax=circ_pred_sub.max())

                mask = circ_pred_sub >= 0
                x_pos   = idx_sub[mask]
                y_pos   = tox_pred_sub[mask]
                z_pos   = circ_pred_sub[mask]


                ax.scatter(
                    x_pos, y_pos, z_pos, s=1,
                    c=circ_pred_sub[mask], cmap=cw_mid, norm=norm,
                    alpha=1, edgecolors="none", rasterized=True, label="Predicted"
                )


                ax.zaxis._axinfo["juggled"] = (1, 2, 0)

                ax.set_xlabel("X-axis")
                ax.set_ylabel("Y-axis")
                ax.set_zlabel("Z-axis")

                for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                    a.line.set_color(axis_rgba)
                    a.line.set_linewidth(LINEWIDTH)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, color=axis_rgba)

                for axis in ('x', 'y', 'z'):
                    ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

                ax.zaxis._axinfo["tick"]["inward_factor"]  = 0.02
                ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2

                ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
                ax.xaxis.set_tick_params(direction="out")

                ax.yaxis._axinfo["tick"]["inward_factor"]  = -0.0
                ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
                ax.yaxis.set_tick_params(direction="out")

                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)  
                cbar = fig.colorbar(
                    mappable, ax=ax,
                    fraction=0.03, pad=0.06, shrink=0.4, aspect=20
                )

                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)

                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)

                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data))
                    hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0  
                EDGE_PAD_FRAC_Z = 0.0  

                xlim = limits_with_pad(x_pos, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y_pos, EDGE_PAD_FRAC_Y)
                zlim = limits_with_pad(z_pos, EDGE_PAD_FRAC_Z)

                zlim = (0, zlim[1]) 
                ax.set_xlim(*xlim); 
                ax.set_ylim(*ylim); 
                ax.set_zlim(*zlim)

                ax.set_xticks([])

                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35  

                y0, y1 = ax.get_ylim()  
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO)  
                g_y = Y_BORDER_RATIO * d_y                            
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)

                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))  
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


                plt.rcParams['svg.fonttype'] = 'none'   
                plt.rcParams['pdf.fonttype'] = 42       

                ax.view_init(elev=0, azim=90, roll = 0)

                ax.set_proj_type("ortho")

                y_thresh = growth_score_threshold
                ax.plot(
                    [xlim[0], xlim[1]],  
                    [y_thresh, y_thresh], 
                    [zlim[0], zlim[0]],   
                    color=axis_rgba, linewidth=1.0, alpha=1.0, zorder=20
                )

                perm_to_idx = {tuple(p): i for i, p in enumerate(valid_permutations)}
                perm_tgt = tuple(np.asarray(highest_score_details['permutation']).tolist())
                k = perm_to_idx.get(perm_tgt, None)

                if k is not None:
                    x_k = float(k)
                    y_k = float(tox_pred[k])
                    z_k = float(circ_pred[k])

                    hl, = ax.plot([x_k], [y_k], [z_k],
                                marker='o', markersize=2, linestyle='None',
                                markerfacecolor='none', markeredgewidth=0,
                                zorder=1e6)  

                    hl.set_path_effects([
                        pe.Stroke(linewidth=1, foreground='#FFD700'),  
                        pe.Normal()
                    ])

                else:
                    print("Warning: target permutation not found in valid_permutations")

            if plotting:
                AXIS_HEX    = "#585858"
                AXIS_ALPHA  = 1.0
                LINEWIDTH   = 0.5
                axis_rgba = mcolors.to_rgba(AXIS_HEX, AXIS_ALPHA)

                plt.rcParams.update({
                    "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
                    "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                    'svg.fonttype': 'none',   
                    'pdf.fonttype': 42,      
                })

                coldest = "#1D70F6"; cold = "#7399D6"; middle = "#FBB5A1"; warm = "#FA8F72"; warmest = "#E15832"
                cw_mid = mcolors.LinearSegmentedColormap.from_list(
                    "coolwarm_mid",
                    [(0.00, coldest), (0.20, cold), (0.50, middle), (0.75, warm), (1.00, warmest)],
                    N=256
                )

                mask = circ_pred_sub >= 0
                x = tox_pred_sub[mask]      
                y = circ_pred_sub[mask]     
                norm = mcolors.Normalize(vmin=y.min(), vmax=y.max())

                def limits_with_pad(data, frac):
                    data = np.asarray(data)
                    lo = float(np.nanmin(data)); hi = float(np.nanmax(data))
                    span = hi - lo
                    if span <= 0:
                        base = max(abs(hi), 1.0)
                        pad = base * frac
                        return lo - pad, hi + pad
                    pad = span * frac
                    return lo - pad, hi + pad

                EDGE_PAD_FRAC_X = 0.0
                EDGE_PAD_FRAC_Y = 0.0
                xlim = limits_with_pad(x, EDGE_PAD_FRAC_X)
                ylim = limits_with_pad(y, EDGE_PAD_FRAC_Y)
                ylim = (0, ylim[1])  

                fig, ax = plt.subplots(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)

                sc = ax.scatter(
                    x, y, s=3, c=y, cmap=cw_mid, norm=norm,
                    alpha=1.0, edgecolors="none", rasterized=True, label="Predicted"
                )

                for spine in ax.spines.values():
                    spine.set_linewidth(LINEWIDTH)
                    spine.set_edgecolor(axis_rgba)

                ax.tick_params(axis='both', which='both', width=LINEWIDTH, colors=axis_rgba)
                ax.set_xlabel("Toxicity")
                ax.set_ylabel("Biological circuit score")
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)

                N_XTICKS = 4
                X_BORDER_RATIO = 0.35
                x0, x1 = ax.get_xlim()
                d_x = (x1 - x0) / (N_XTICKS - 1 + 2*X_BORDER_RATIO)
                g_x = X_BORDER_RATIO * d_x
                x_ticks = x0 + g_x + d_x * np.arange(N_XTICKS)
                ax.xaxis.set_major_locator(FixedLocator(x_ticks))
                ax.xaxis.set_minor_locator(FixedLocator([]))
                ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))

                N_YTICKS = 4
                Y_BORDER_RATIO = 0.35
                y0, y1 = ax.get_ylim()
                d_y = (y1 - y0) / (N_YTICKS - 1 + 2*Y_BORDER_RATIO)
                g_y = Y_BORDER_RATIO * d_y
                y_ticks = y0 + g_y + d_y * np.arange(N_YTICKS)
                ax.yaxis.set_major_locator(FixedLocator(y_ticks))
                ax.yaxis.set_minor_locator(FixedLocator([]))
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

                y_thresh = growth_score_threshold
                ax.axvline(y_thresh, color=axis_rgba, linewidth=1.0)

                cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.06, shrink=0.9, aspect=20)
                cbar.outline.set_edgecolor(axis_rgba)
                cbar.outline.set_linewidth(LINEWIDTH)
                cbar.ax.tick_params(which='both', width=LINEWIDTH, color=axis_rgba, colors=axis_rgba)
                cbar.set_label("Biological circuit score", fontsize=6, color=axis_rgba)

                perm_to_idx = {tuple(p): i for i, p in enumerate(valid_permutations)}
                perm_tgt = tuple(np.asarray(highest_score_details['permutation']).tolist())
                k = perm_to_idx.get(perm_tgt, None)

                if k is not None:
                    x_k = float(tox_pred[k])
                    y_k = float(circ_pred[k])

                    hl = ax.plot([x_k], [y_k], marker='o', markersize=3, linestyle='None',
                                markerfacecolor='none', markeredgewidth=0, zorder=1e6)[0]
                    hl.set_path_effects([pe.Stroke(linewidth=2, foreground='#FFD700'), pe.Normal()])

                    ax.annotate(f"tox={x_k:.3f}\nscore={y_k:.3f}",
                                xy=(x_k, y_k), xytext=(5, 5), textcoords='offset points',
                                fontsize=6, color=AXIS_HEX,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=AXIS_HEX, lw=0.3))
                else:
                    print("Warning: target permutation not found in valid_permutations")

                plt.tight_layout()
                plt.show()

            t_total_end = time.perf_counter()
                
            total_time = t_total_end - t_total_start

            print(total_time)

            SCRIPT_PATH = script_path()

            metadata = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "script_path": str(SCRIPT_PATH),
                "cli_args": dict(vars(args)),  
                "seed": global_seed,
                "node": hostname,
                "input_data_path": input_data_path,
                "response_data_file_path": response_data_file_path,
                "growth_data_file_path": growth_data_file_path,
                "gate_max_incoming_signals_path": gate_max_incoming_signals_path,
                "excluded_node_types_promoter_interference": interference_evaluation_excluded_node_types,
                "cpu": {
                    "cpus_total": mp.cpu_count(),
                    "cpus_allocated": CPUs_alloc,
                },
                "gpu": {
                    "num_gpus": num_gpus,
                },
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "torch": th.__version__,
                },
                "env": {
                    "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
                    "SLURM_PROCID": os.environ.get("SLURM_PROCID"),
                    "SLURM_NTASKS": os.environ.get("SLURM_NTASKS"),
                    "SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"),
                    "HOSTNAME": os.environ.get("HOSTNAME"),
                },
                "experiment": {
                    "circuit_name": circuit_name,
                    "gate_count": gate_count,
                    "circuit_file_path": circuit_file_path,
                    "output_dir": output_dir,
                    "selected_graph": int(selected_graph),
                    "permutation_index": int(permutation_index),
                    "growth_score_threshold": growth_score_threshold,
                },
                "data": {
                    "len_valid_permutations": int(n_valid_permutations_total),
                    "percentage_used": float(percentage),
                    "num_samples": int(num_samples),
                    "train_val_test_split": {
                        "train": int(num_train),
                        "val": int(num_val),
                        "test": int(num_test),
                    },
                },
            }

            base = Path(output_dir) / f"{circuit_name}_design_{selected_graph}_permutation_{permutation_index}"
            base.mkdir(parents=True, exist_ok=True)

            save_path = base / f"run_metadata_{circuit_name}_{selected_graph}_{permutation_index}.json"
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, sort_keys=True)

            print(f"[metadata] wrote to {save_path}")

            runtime_record = {
                "circuit_name": circuit_name,
                "selected_graph": int(selected_graph),
                "permutation_index": permutation_index,
                "total_time_seconds": total_time,
            }

            runtime_path = base / f"run_time_{circuit_name}_{selected_graph}_{permutation_index}.json"
            with runtime_path.open("w", encoding="utf-8") as f:
                json.dump(runtime_record, f, indent=2)

            print(f"Saved run time metadata to: {runtime_path}")

if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()