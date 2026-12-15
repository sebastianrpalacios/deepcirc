import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.distance import euclidean
import networkx as nx
import pandas as pd
import random
import copy
import pickle
import itertools
from itertools import combinations
from itertools import product
import math
import scipy.sparse as sp
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
import os
import shutil
from typing import Dict, Any, Tuple, Callable
import os, sys, shutil, re
from pathlib import Path
import csv
import json
from tqdm import tqdm
import string

def generate_random_initial_states_multi_input(G, number_of_states, precomputed_graphs_1_input, graphs_library_1_input, precomputed_graphs_2_input, graphs_library_2_input, precomputed_graphs_3_input, graphs_library_3_input):
    random_initial_states_list = [G.copy()]
    
    pbar = tqdm(total=number_of_states, desc="Generating Random Initial States", unit="state")
    
    while len(random_initial_states_list) < number_of_states + 1:
        current_solution = random.choice(random_initial_states_list)
    
        excluded_nodes = [0, 1, 2, 3]  
        target_node = random.choice([node for node in current_solution.nodes() if node not in excluded_nodes])

        select_cut_size_n = random.choice([1, 2, 3])

        feasible_cuts = find_feasible_cuts(current_solution, target_node, max_cut_size=select_cut_size_n, filter_redundant=True)
        feasible_cuts_of_size_n = [cut for cut in feasible_cuts if len(cut) == select_cut_size_n]

        if not feasible_cuts_of_size_n:
            continue  

        cut = random.choice(feasible_cuts_of_size_n)
        subgraph = generate_subgraph(current_solution, target_node, cut, draw=False)
        
        cut_set = set(cut)
        cut_set.add(target_node)
        if len(subgraph.nodes()) == len(cut_set):
            continue

        if len([node for node in subgraph.nodes() if subgraph.in_degree(node) == 0]) == len(cut):
            truth_table = calculate_truth_table(subgraph)
            binary_str = ''.join(str(output[0]) for inputs, output in sorted(truth_table.items()))
            truth_table_int = int(binary_str, 2)

            if select_cut_size_n == 1:
                if truth_table_int not in precomputed_graphs_1_input:
                    continue  

                associated_graphs = precomputed_graphs_1_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_1_input[selected_graph_index]  

            elif select_cut_size_n == 2:
                if truth_table_int not in precomputed_graphs_2_input:
                    continue  

                associated_graphs = precomputed_graphs_2_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_2_input[selected_graph_index]  

            elif select_cut_size_n == 3:
                if truth_table_int not in precomputed_graphs_3_input:
                    continue  

                associated_graphs = precomputed_graphs_3_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_3_input[selected_graph_index]                

            if calculate_truth_table(subgraph) != calculate_truth_table(replacement_graph):
                raise ValueError("The truth tables of subgraph and replacement do not match.")

            new_solution = substitute_subgraph(current_solution, subgraph, replacement_graph)

            node_with_more_than_two_incoming_edges = any(new_solution.in_degree(node) > 2 for node in new_solution.nodes()) 

            if node_with_more_than_two_incoming_edges:
                print("There is at least one node with more than two incoming edges.")
                print("Nodes with more than 2 incoming edges:", node_with_more_than_two_incoming_edges)
                print("target_node", target_node)
                visualize_graph_rewriting(current_solution, highlight_nodes=cut, title="current_solution")
                visualize_graph_rewriting(new_solution, highlight_nodes=cut, title="new_solution")
                visualize_graph_rewriting(subgraph, highlight_nodes=cut, title="subgraph")
                visualize_graph_rewriting(replacement_graph, highlight_nodes=cut, title="replacement_graph")

            entry_nodes = [node for node in new_solution.nodes() if new_solution.in_degree(node) == 0]
            exit_nodes = [node for node in new_solution.nodes() if new_solution.out_degree(node) == 0]

            has_three_entry_nodes = len(entry_nodes) == 4
            has_one_exit_node = len(exit_nodes) == 1

            if not has_three_entry_nodes or not has_one_exit_node:
                print("BUG!")
                print("entry_nodes: ", entry_nodes)
                print("exit_nodes: ", exit_nodes)

            if calculate_truth_table(current_solution) != calculate_truth_table(new_solution):
                print("target_node", target_node)
                print("cut", cut)
                raise ValueError("The truth tables before and after rewriting do not match.")

            if not any(nx.is_isomorphic(new_solution, existing_graph) for existing_graph in random_initial_states_list):
                random_initial_states_list.append(new_solution)
                pbar.update(1)  
    
    pbar.close()  
    return random_initial_states_list  

def is_fanout_free(G, target_node, cut):

    ancestors_of_target = nx.ancestors(G, target_node)
    descendants_of_cut = set()
    for node in cut:
        descendants_of_cut.update(nx.descendants(G, node))  
    cone = ancestors_of_target.intersection(descendants_of_cut)
    fanout_free = True
    for node in cone:
        for successor in G.successors(node):
            if successor not in cone and successor != target_node:
                fanout_free = False
                return fanout_free  
    return fanout_free

def generate_random_initial_states_multi_input_v2(G, number_of_states, precomputed_graphs_1_input, graphs_library_1_input, precomputed_graphs_2_input, graphs_library_2_input, precomputed_graphs_3_input, graphs_library_3_input, precomputed_graphs_4_input, graphs_library_4_input):
    random_initial_states_list = [G.copy()]
    
    pbar = tqdm(total=number_of_states, desc="Generating Random Initial States", unit="state")
    
    while len(random_initial_states_list) < number_of_states + 1:
        current_solution = random.choice(random_initial_states_list)   

        excluded_nodes = [0, 1, 2, 3]  
        target_node = random.choice([node for node in current_solution.nodes() if node not in excluded_nodes])

        select_cut_size_n = random.choice([1, 2, 3, 4])

        feasible_cuts = exhaustive_cut_enumeration_dag(current_solution, select_cut_size_n, target_node = target_node, filter_redundant=True)
        feasible_cuts_of_size_n = [cut for cut in feasible_cuts if len(cut) == select_cut_size_n]
        

        feasible_cuts_of_size_n = [cut for cut in feasible_cuts_of_size_n if is_fanout_free(current_solution, target_node, cut) == True]

        if not feasible_cuts_of_size_n:
            continue  

        cut = random.choice(feasible_cuts_of_size_n)
        subgraph = generate_subgraph(current_solution, target_node, cut, draw=False)
        
        cut_set = set(cut)
        cut_set.add(target_node)
        if len(subgraph.nodes()) == len(cut_set):
            continue

        if len([node for node in subgraph.nodes() if subgraph.in_degree(node) == 0]) == len(cut):
            truth_table = calculate_truth_table(subgraph)
            binary_str = ''.join(str(output[0]) for inputs, output in sorted(truth_table.items()))
            truth_table_int = int(binary_str, 2)

            if select_cut_size_n == 1:
                if truth_table_int not in precomputed_graphs_1_input:
                    continue  

                associated_graphs = precomputed_graphs_1_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_1_input[selected_graph_index]  

            elif select_cut_size_n == 2:
                if truth_table_int not in precomputed_graphs_2_input:
                    continue  

                associated_graphs = precomputed_graphs_2_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_2_input[selected_graph_index]  

            elif select_cut_size_n == 3:
                if truth_table_int not in precomputed_graphs_3_input:
                    continue  

                associated_graphs = precomputed_graphs_3_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_3_input[selected_graph_index]        
                

            elif select_cut_size_n == 4:
                if truth_table_int not in precomputed_graphs_4_input:
                    continue  

                associated_graphs = precomputed_graphs_4_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_4_input[selected_graph_index]                           
                

            if calculate_truth_table(subgraph) != calculate_truth_table(replacement_graph):
                raise ValueError("The truth tables of subgraph and replacement do not match.")

            new_solution = substitute_subgraph(current_solution, subgraph, replacement_graph)

            node_with_more_than_two_incoming_edges = any(new_solution.in_degree(node) > 2 for node in new_solution.nodes()) 

            if node_with_more_than_two_incoming_edges:
                print("There is at least one node with more than two incoming edges.")
                print("Nodes with more than 2 incoming edges:", node_with_more_than_two_incoming_edges)
                print("target_node", target_node)
                visualize_graph_rewriting(current_solution, highlight_nodes=cut, title="current_solution")
                visualize_graph_rewriting(new_solution, highlight_nodes=cut, title="new_solution")
                visualize_graph_rewriting(subgraph, highlight_nodes=cut, title="subgraph")
                visualize_graph_rewriting(replacement_graph, highlight_nodes=cut, title="replacement_graph")

            entry_nodes = [node for node in new_solution.nodes() if new_solution.in_degree(node) == 0]
            exit_nodes = [node for node in new_solution.nodes() if new_solution.out_degree(node) == 0]

            has_three_entry_nodes = len(entry_nodes) == 4
            has_one_exit_node = len(exit_nodes) == 1

            if not has_three_entry_nodes or not has_one_exit_node:
                print("BUG!")
                print("entry_nodes: ", entry_nodes)
                print("exit_nodes: ", exit_nodes)

            if calculate_truth_table_v2(current_solution) != calculate_truth_table_v2(new_solution):
                print("target_node", target_node)
                print("cut", cut)
                raise ValueError("The truth tables before and after rewriting do not match.")

            if not any(nx.is_isomorphic(new_solution, existing_graph) for existing_graph in random_initial_states_list):
                random_initial_states_list.append(new_solution)
                pbar.update(1)  
    
    pbar.close()  
    return random_initial_states_list  

def resize_matrix(adj_matrix, final_size=200):
    resized_matrix = [[0 for _ in range(final_size)] for _ in range(final_size)]
    for i in range(min(len(adj_matrix), final_size)):
        for j in range(min(len(adj_matrix[i]), final_size)):
            resized_matrix[i][j] = adj_matrix[i][j]
    return resized_matrix


def generate_one_hot_features_from_adj(adj_matrix_sparse, pad_size=None):

    adj_matrix = adj_matrix_sparse.toarray()    
    num_nodes = adj_matrix.shape[0]    
    num_classes = 4  
    features = np.zeros((num_nodes, num_classes), dtype=np.float32)
    
    in_degree = np.sum(adj_matrix, axis=0)  
    out_degree = np.sum(adj_matrix, axis=1)  

    for idx in range(num_nodes):
        if out_degree[idx] == 0:
            features[idx, 3] = 1  
        elif in_degree[idx] == 0:
            features[idx, 2] = 1  
        elif in_degree[idx] == 1 and out_degree[idx] > 0:
            features[idx, 0] = 1  
        elif in_degree[idx] == 2 and out_degree[idx] > 0:
            features[idx, 1] = 1  

    if pad_size is not None and pad_size > num_nodes:
        padded_features = np.zeros((pad_size, num_classes), dtype=np.float32)
        padded_features[:num_nodes, :] = features
        return padded_features
    else:
        return features

def assign_one_hot_encoded_features(G, one_hot_encoding_features, node_representation_indices):

    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]
    
    non_io_nodes = [node for node in G.nodes() if node not in input_nodes and node not in output_nodes]
    
    if len(non_io_nodes) != len(node_representation_indices):
        raise ValueError("Length of node_representation_indices does not match the number of non-input/output nodes.")    

    for node, rep_index in zip(non_io_nodes, node_representation_indices):
        row_index = rep_index
        G.nodes[node]['feature'] = one_hot_encoding_features[row_index]    

    for node in input_nodes:
        G.nodes[node]['type'] = 'input'
        G.nodes[node]['feature'] = one_hot_encoding_features[node + 20]
        
    for node in output_nodes:
        G.nodes[node]['type'] = 'output'
        G.nodes[node]['feature'] = one_hot_encoding_features[23]
    
    return G


def smooth(scalars, weight):
    smoothed = [scalars[0]] 
    for point in scalars[1:]:
        smoothed_val = smoothed[-1] * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
    return smoothed

def sum_every_n_steps(lst, n):
    return [sum(lst[i:i+n]) for i in range(0, len(lst), n)]

def cello2_toxicity_score(gate_name, cumulative_input, gate_toxicity_df, update_interpolation = False):

    row = gate_toxicity_df[gate_toxicity_df['gate_name'] == gate_name]

    if not row.empty:        

        input_values = np.array(row.iloc[0]['input'])

        growth_values = np.array(row.iloc[0]['growth'])
        
        x = cumulative_input
       
        index_min_inputs_a = -1
        growth_a = float('inf')
        index_min_inputs_b = -1
        growth_b = float('inf')

        for i, record in enumerate(input_values):
            distance = euclidean([x], [record])

            if distance < growth_a:
                index_min_inputs_b = index_min_inputs_a
                growth_b = growth_a
                index_min_inputs_a = i
                growth_a = distance
            elif distance < growth_b:
                index_min_inputs_b = i
                growth_b = distance

        value_a = growth_values[index_min_inputs_a]
        value_b = growth_values[index_min_inputs_b]
        
        
        if update_interpolation:
            rtn = (value_b * growth_a + value_a * growth_b) / (growth_a + growth_b)
        else:
            rtn = (value_a * growth_a + value_b * growth_b) / (growth_a + growth_b)         
        
        interpolated_growth = rtn        
              
        if interpolated_growth > 1.0:
            interpolated_growth = 1.0
            
        if interpolated_growth < 0.01:
            interpolated_growth = 0.01          
        
        return interpolated_growth
    else:
        print("No toxicity data for this gate was found: ", gate_name)
        return 1.0 

   
def cello2_propagate_signals_and_calculate_toxixity(G, input_signals, gate_toxicity_df): 
       
    c = 0.4     
    
    outputs = {node: 0 for node in G.nodes()}  
    intermediate_inputs = []  
    growth_scores = [] 
    
    for node, signal in input_signals.items():
        outputs[node] = signal

    for node in nx.topological_sort(G):
        if G.nodes[node].get('type') == 'output':
            outputs[node] = c*(sum(outputs[predecessor] for predecessor in G.predecessors(node)))
        elif node not in input_signals:  

            cumulative_input = sum(outputs[predecessor] for predecessor in G.predecessors(node)) 
            intermediate_inputs.append((node, cumulative_input))    

            repressor_name = G.nodes[node].get('Repressor') 
            
            RBS_name = G.nodes[node].get('RBS') 
            gate_name = RBS_name + "_" + repressor_name 
            growth = cello2_toxicity_score(gate_name, cumulative_input, gate_toxicity_df)
            
            if isinstance(growth, np.generic):
                growth_scores.append((node, growth.item()))  
            else:
                growth_scores.append((node, growth))  

            ymax = G.nodes[node].get('ymaxa', 0)
            ymin = G.nodes[node].get('ymina', 0)
            Ka = G.nodes[node].get('Ka', 1)
            n = G.nodes[node].get('n', 1)

            outputs[node] = hill_function(cumulative_input, ymax, ymin, Ka, n)

    output_signals = {node: signal for node, signal in outputs.items() if G.nodes[node].get('type') == 'output'}
    
    scores_array = np.array([score for _, score in growth_scores])

    multiplied_growth_scores = np.prod(scores_array)

    return output_signals, intermediate_inputs, growth_scores, multiplied_growth_scores    

    
def cello2_calculate_toxicity_score(input_signals_list, G, gate_toxicity_df):
    
    all_outputs = []
    all_intermediates = []
    all_growth_scores = []
    all_multiplied_growth_scores = []

    for i, input_signals in enumerate(input_signals_list):
        outputs, intermediates, growth_scores, multiplied_growth_scores = cello2_propagate_signals_and_calculate_toxixity(G, input_signals, gate_toxicity_df)

        all_outputs.append(outputs)
        all_intermediates.append(intermediates)
        all_growth_scores.append(growth_scores)
        all_multiplied_growth_scores.append(multiplied_growth_scores)
    
    toxicity_score = min(all_multiplied_growth_scores)
    
    detailed_results = {
        "outputs": all_outputs,
        "intermediates": all_intermediates,
        "growth_scores": all_growth_scores,
        "multiplied_growth_scores": all_multiplied_growth_scores
    }
    
    return toxicity_score, detailed_results    
              
def is_interference(graph, inputs_with_interference =[0, 2], regulators_with_interferance = {'PhlF', 'SrpR', 'BM3R1', 'QacR'}, interference_evaluation_excluded_node_types = ['input', 'output']):
    
    invalid_nodes = []
    
    found = False

    for node in graph.nodes(data=True):

        if node[1].get('type') not in interference_evaluation_excluded_node_types:  
            count = 0
            for edge in graph.in_edges(node[0]):
                source_node, _ = edge
                source_data = graph.nodes[source_node]
                
                if source_node in inputs_with_interference:
                    count += 1
                
                elif 'Repressor' in source_data and source_data['Repressor'] in regulators_with_interferance:
                    count += 1            
            if count >= 2:
                invalid_nodes.append(node[0])
                found = True
                
    return (found, invalid_nodes)

def add_implicit_OR_to_dag(G):
    G_copy = G.copy()
    
    if not nx.is_directed_acyclic_graph(G_copy):
        raise ValueError("The provided graph is not a DAG")

    sink_nodes = [node for node in G_copy.nodes() if G_copy.out_degree(node) == 0]
    
    if sink_nodes:
        sink_node = sink_nodes[0]
        
        predecessors = list(G_copy.predecessors(sink_node))
        
        if predecessors:
            predecessor_node = predecessors[0]
            
            G_copy.remove_node(sink_node)
            G_copy.remove_node(predecessor_node)
            
            new_sink_nodes = [node for node in G_copy.nodes() if G_copy.out_degree(node) == 0]
            
            for node in new_sink_nodes:
                G_copy.nodes[node]['type'] = 'output'

    return G_copy

# +
def log_interpolate_growth(gate_name, cumulative_input, gate_toxicity_df):
    row = gate_toxicity_df[gate_toxicity_df['gate_name'] == gate_name]
    
    if not row.empty:
        
        input_values = np.array(row.iloc[0]['input'])
        
        growth_values = np.array(row.iloc[0]['growth'])       

        incoming_rpu = cumulative_input

        tox_score = 1.0

        if incoming_rpu < input_values[0]:
            tox_score = growth_values[0]

        elif incoming_rpu > input_values[-1]:
            tox_score = growth_values[-1]

        else:
            for t in range(len(input_values)):
                if incoming_rpu < input_values[t]:
                    lower_rpu = math.log10(input_values[t - 1])
                    upper_rpu = math.log10(input_values[t])

                    lower_tox = growth_values[t - 1]
                    upper_tox = growth_values[t]

                    weight = (math.log10(incoming_rpu) - lower_rpu) / (upper_rpu - lower_rpu)

                    weighted_avg = (lower_tox * (1 - weight)) + (upper_tox * weight)

                    tox_score = weighted_avg

                    break

        if tox_score > 1.0:
            tox_score = 1.0
        if tox_score < 0.01:
            tox_score = 0.01
        return tox_score
        
    else:
        print("No toxicity data for this gate was found: ", gate_name)
        return 1.0 

def propagate_signals_and_calculate_toxixity(G, input_signals, gate_toxicity_df):
    
    c = 0.4 
    
    outputs = {node: 0 for node in G.nodes()}  
    intermediate_inputs = [] 
    growth_scores = [] 
    
    for node, signal in input_signals.items():
        outputs[node] = signal

    for node in nx.topological_sort(G):

        if G.nodes[node].get('type') == 'output':
            outputs[node] = c*(sum(outputs[predecessor] for predecessor in G.predecessors(node)))
        elif node not in input_signals:  

            cumulative_input = sum(outputs[predecessor] for predecessor in G.predecessors(node)) 
            intermediate_inputs.append((node, cumulative_input))  

            repressor_name = G.nodes[node].get('Repressor') 
            
            RBS_name = G.nodes[node].get('RBS') 
            gate_name = RBS_name + "_" + repressor_name 
            growth = log_interpolate_growth(gate_name, cumulative_input, gate_toxicity_df)

            if isinstance(growth, np.generic):
                growth_scores.append((node, growth.item())) 
            else:
                growth_scores.append((node, growth))  

            ymax = G.nodes[node].get('ymaxa', 0)
            ymin = G.nodes[node].get('ymina', 0)
            Ka = G.nodes[node].get('Ka', 1)
            n = G.nodes[node].get('n', 1)

            outputs[node] = hill_function(cumulative_input, ymax, ymin, Ka, n)

    output_signals = {node: signal for node, signal in outputs.items() if G.nodes[node].get('type') == 'output'}

    scores_array = np.array([score for _, score in growth_scores])

    multiplied_growth_scores = np.prod(scores_array)

    return output_signals, intermediate_inputs, growth_scores, multiplied_growth_scores    

    
def calculate_toxicity_score(input_signals_list, G, gate_toxicity_df):
    all_outputs = []
    all_intermediates = []
    all_growth_scores = []
    all_multiplied_growth_scores = []

    for i, input_signals in enumerate(input_signals_list):

        outputs, intermediates, growth_scores, multiplied_growth_scores = propagate_signals_and_calculate_toxixity(G, input_signals, gate_toxicity_df)

        all_outputs.append(outputs)
        all_intermediates.append(intermediates)
        all_growth_scores.append(growth_scores)
        all_multiplied_growth_scores.append(multiplied_growth_scores)
    
    toxicity_score = min(all_multiplied_growth_scores)
    
    detailed_results = {
        "outputs": all_outputs,
        "intermediates": all_intermediates,
        "growth_scores": all_growth_scores,
        "multiplied_growth_scores": all_multiplied_growth_scores
    }
    
    return toxicity_score, detailed_results


def propagate_signals_and_calculate_toxixity_bandpass(G, input_signals, gate_toxicity_df, composition="sum_before_hill"):
    """
    Same as propagate_signals_and_calculate_toxixity(), but honors a
    ``composition`` rule (see propagate_signals_through_graph()) for how a
    node with multiple incoming edges combines them, instead of always
    hardcoding sum_before_hill:
      - "sum_before_hill" (default): predecessor RPU values are summed first,
            then passed through the node's Hill curve once: y = hill(sum(x_i))
      - "sum_after_hill": the node's Hill curve is applied separately to each
            predecessor and the resulting fluxes are added, subtracting
            (k-1)*ymin so the shared baseline isn't double-counted:
            y = sum(hill(x_i)) - (k-1)*ymin

    In both cases the gate's toxicity/growth is looked up against
    cumulative_input = sum(predecessor signals) -- the total RPU load the
    gate's promoter(s) actually see -- regardless of how that load is later
    combined through the Hill function(s) to produce the gate's own output.
    """
    c = 0.4

    outputs = {node: 0 for node in G.nodes()}
    intermediate_inputs = []
    growth_scores = []

    for node, signal in input_signals.items():
        outputs[node] = signal

    for node in nx.topological_sort(G):

        if G.nodes[node].get('type') == 'output':
            outputs[node] = c*(sum(outputs[predecessor] for predecessor in G.predecessors(node)))
        elif node not in input_signals:

            predecessor_signals = [outputs[predecessor] for predecessor in G.predecessors(node)]
            cumulative_input = sum(predecessor_signals)
            intermediate_inputs.append((node, cumulative_input))

            repressor_name = G.nodes[node].get('Repressor')
            RBS_name = G.nodes[node].get('RBS')
            gate_name = RBS_name + "_" + repressor_name
            growth = log_interpolate_growth(gate_name, cumulative_input, gate_toxicity_df)

            if isinstance(growth, np.generic):
                growth_scores.append((node, growth.item()))
            else:
                growth_scores.append((node, growth))

            ymax = G.nodes[node].get('ymaxa', 0)
            ymin = G.nodes[node].get('ymina', 0)
            Ka = G.nodes[node].get('Ka', 1)
            n = G.nodes[node].get('n', 1)

            if composition == "sum_after_hill":
                k = len(predecessor_signals)
                outputs[node] = sum(
                    hill_function(x, ymax, ymin, Ka, n) for x in predecessor_signals) - (k - 1) * ymin
            elif composition == "sum_before_hill":
                outputs[node] = hill_function(cumulative_input, ymax, ymin, Ka, n)
            else:
                raise ValueError(
                    f"Unknown composition rule {composition!r}; "
                    "expected 'sum_before_hill' or 'sum_after_hill'."
                )

    output_signals = {node: signal for node, signal in outputs.items() if G.nodes[node].get('type') == 'output'}

    scores_array = np.array([score for _, score in growth_scores])

    multiplied_growth_scores = np.prod(scores_array)

    return output_signals, intermediate_inputs, growth_scores, multiplied_growth_scores


def calculate_toxicity_score_bandpass(G, input_node, low, high, gate_toxicity_df, n_sweep=200, composition="sum_before_hill"):
    """
    Band-pass (continuous single-input) analogue of calculate_toxicity_score().

    calculate_toxicity_score() evaluates combinational-logic circuits at a
    finite list of discrete input combinations (the truth table's rows) and
    takes the worst (min) multiplied-growth-score across them. A band-pass
    filter instead has a single input swept continuously across its full
    physiological range, so there's no finite truth table to enumerate --
    this sweeps that range on a log-spaced grid instead and takes the
    worst-case multiplied-growth-score across the sweep, using
    propagate_signals_and_calculate_toxixity_bandpass() at each point (same
    per-gate log-interpolated growth at that gate's actual cumulative input,
    same product-across-gates combination within one operating point), now
    honoring the requested ``composition`` rule so it matches whatever rule
    was used to compute peak/score for the same circuit.

    Empirically validated against a reference "Band Detector" plot's own
    growth numbers for two known designs on the rank8/B#2 topology: matched
    to within 0.001-0.006 (vs. off by up to 0.03 for a coarser worst-case
    per-part approximation), with the worst-case point converging near the
    high end of the input's physiological range (not necessarily at the
    peak or at the target band's own edges).
    """
    x_vals = np.logspace(np.log10(low), np.log10(high), n_sweep)
    multiplied_scores = []
    per_x_growth_scores = []
    for x in x_vals:
        _, _, growth_scores, multiplied = propagate_signals_and_calculate_toxixity_bandpass(
            G, {input_node: x}, gate_toxicity_df, composition=composition)
        multiplied_scores.append(multiplied)
        per_x_growth_scores.append(growth_scores)

    worst_idx = int(np.argmin(multiplied_scores))
    toxicity_score = multiplied_scores[worst_idx]

    detailed_results = {
        "x_vals": x_vals,
        "multiplied_growth_scores": multiplied_scores,
        "growth_scores": per_x_growth_scores,
        "worst_x": float(x_vals[worst_idx]),
    }

    return toxicity_score, detailed_results


def simulated_annealing_cello_v3(df, adj_matrix, initial_solution, Tmax, Tmin, iterations_before_Tmin, input_signals_list_small_molecules, input_signals_list_binary, iterations_at_Tmin=10000):

    current_solution = initial_solution

    
    G = assign_representations_with_io_nodes_3(adj_matrix, df, current_solution)
    actual_logic = simulate_signal_propagation(G, input_signals_list_small_molecules)
    expected_logic = simulate_signal_propagation_binary(G, input_signals_list_binary)
    current_score = calculate_circuit_score(expected_logic, actual_logic)
    optimal_score = current_score
    optimal_assignment = current_solution

    LOGMAX = math.log10(Tmax)
    LOGMIN = math.log10(Tmin)
    LOGINC = (LOGMAX - LOGMIN) / iterations_before_Tmin
    
    temperature = Tmax
    i = 0
    no_improve = 0
    iterations_since_Tmin = 0

    total_iterations = iterations_before_Tmin + iterations_at_Tmin
    pbar = tqdm(total=total_iterations, desc="Optimizing", leave=True)

    optimal_scores = []
    iteration_numbers = []

    while True:
        new_solution = perform_action(current_solution, df)
        
        G = assign_representations_with_io_nodes_3(adj_matrix, df, new_solution)
        actual_logic = simulate_signal_propagation(G, input_signals_list_small_molecules)
        expected_logic = simulate_signal_propagation_binary(G, input_signals_list_binary)
        
        new_score = calculate_circuit_score(expected_logic, actual_logic)
        
        copied_new_solution = new_solution.copy()
        

        if acceptance_probability(current_score, new_score, temperature) > random.random():
            current_solution = new_solution
            current_score = new_score
            if current_score > optimal_score:
                optimal_score = new_score
                optimal_assignment = copied_new_solution          
            else:
                pass
        else:
            pass

        optimal_scores.append(optimal_score)
        iteration_numbers.append(i)

        if i >= total_iterations:
            break  

        if temperature > Tmin:
            logTemperature = LOGMAX - i * LOGINC
            temperature = math.pow(10, logTemperature)
        else:
            temperature = Tmin  
            iterations_since_Tmin += 1
        i += 1      
        
        pbar.update(1)

    pbar.close()

    plt.rcParams['font.family'] = 'DejaVu Sans'

    plt.figure(figsize=(8, 4))
    plt.plot(iteration_numbers, optimal_scores, marker='o', markersize=3, linestyle='--', color='b')
    plt.title('Iterations vs Highest Score', fontdict={'fontname': 'DejaVu Sans'})
    plt.xlabel('Iteration', fontdict={'fontname': 'DejaVu Sans'})
    plt.ylabel('Circuit Score', fontdict={'fontname': 'DejaVu Sans'})
    plt.show()
    
    draw_network_with_colors_and_labels_from_G(G)

    print("optimal_assignment: ", optimal_assignment)
    return optimal_score, optimal_assignment  

# +

def generate_random_initial_states(G, number_of_states, precomputed_graphs_1_input, graphs_library_1_input, precomputed_graphs_2_input, graphs_library_2_input, precomputed_graphs_3_input, graphs_library_3_input):
    random_initial_states_list = [G.copy()]
    
    pbar = tqdm(total=number_of_states, desc="Generating Random Initial States", unit="state")
    
    while len(random_initial_states_list) < number_of_states + 1:
        current_solution = random.choice(random_initial_states_list)
    
        excluded_nodes = [0, 1, 2] 
        target_node = random.choice([node for node in current_solution.nodes() if node not in excluded_nodes])

        select_cut_size_n = random.choice([1, 2, 3])

        feasible_cuts = find_feasible_cuts(current_solution, target_node, max_cut_size=select_cut_size_n, filter_redundant=True)
        feasible_cuts_of_size_n = [cut for cut in feasible_cuts if len(cut) == select_cut_size_n]

        if not feasible_cuts_of_size_n:
            continue  

        cut = random.choice(feasible_cuts_of_size_n)
        subgraph = generate_subgraph(current_solution, target_node, cut, draw=False)
        
        cut_set = set(cut)
        cut_set.add(target_node)
        if len(subgraph.nodes()) == len(cut_set):
            continue

        if len([node for node in subgraph.nodes() if subgraph.in_degree(node) == 0]) == len(cut):
            truth_table = calculate_truth_table(subgraph)
            binary_str = ''.join(str(output[0]) for inputs, output in sorted(truth_table.items()))
            truth_table_int = int(binary_str, 2)

            if select_cut_size_n == 1:
                if truth_table_int not in precomputed_graphs_1_input:
                    continue  

                associated_graphs = precomputed_graphs_1_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_1_input[selected_graph_index]  

            elif select_cut_size_n == 2:
                if truth_table_int not in precomputed_graphs_2_input:
                    continue  

                associated_graphs = precomputed_graphs_2_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_2_input[selected_graph_index]  

            elif select_cut_size_n == 3:
                if truth_table_int not in precomputed_graphs_3_input:
                    continue  

                associated_graphs = precomputed_graphs_3_input[truth_table_int]
                selected_graph_index = random.choice(associated_graphs)
                replacement_graph = graphs_library_3_input[selected_graph_index]                

            if calculate_truth_table(subgraph) != calculate_truth_table(replacement_graph):
                raise ValueError("The truth tables of subgraph and replacement do not match.")

            new_solution = substitute_subgraph(current_solution, subgraph, replacement_graph)

            node_with_more_than_two_incoming_edges = any(new_solution.in_degree(node) > 2 for node in new_solution.nodes()) 

            if node_with_more_than_two_incoming_edges:
                print("There is at least one node with more than two incoming edges.")
                print("Nodes with more than 2 incoming edges:", node_with_more_than_two_incoming_edges)
                print("target_node", target_node)
                visualize_graph_rewriting(current_solution, highlight_nodes=cut, title="current_solution")
                visualize_graph_rewriting(new_solution, highlight_nodes=cut, title="new_solution")
                visualize_graph_rewriting(subgraph, highlight_nodes=cut, title="subgraph")
                visualize_graph_rewriting(replacement_graph, highlight_nodes=cut, title="replacement_graph")

            entry_nodes = [node for node in new_solution.nodes() if new_solution.in_degree(node) == 0]
            exit_nodes = [node for node in new_solution.nodes() if new_solution.out_degree(node) == 0]

            has_three_entry_nodes = len(entry_nodes) == 3
            has_one_exit_node = len(exit_nodes) == 1

            if not has_three_entry_nodes or not has_one_exit_node:
                print("BUG!")
                print("entry_nodes: ", entry_nodes)
                print("entry_nodes: ", entry_nodes)

            if calculate_truth_table(current_solution) != calculate_truth_table(new_solution):
                print("target_node", target_node)
                print("cut", cut)
                raise ValueError("The truth tables before and after rewriting do not match.")

            if not any(nx.is_isomorphic(new_solution, existing_graph) for existing_graph in random_initial_states_list):
                random_initial_states_list.append(new_solution)
                pbar.update(1)  
    
    pbar.close()  
    return random_initial_states_list  

def covert_to_nor_not(adj_matrix):

    n = adj_matrix.shape[0]  
    incoming_edges = np.sum(adj_matrix, axis=0)  

    for target_node in range(n):
        if incoming_edges[target_node] == 2:
            source_nodes = np.where(adj_matrix[:, target_node] == 1)[0]
            
            for source_node in source_nodes:
                new_node_index = adj_matrix.shape[0]
                adj_matrix = np.pad(adj_matrix, ((0, 1), (0, 1)), 'constant', constant_values=0)
                
                adj_matrix[source_node, target_node] = 0  
                adj_matrix[source_node, new_node_index] = 1  
                adj_matrix[new_node_index, target_node] = 1  
                
                incoming_edges[target_node] = 1  
                incoming_edges = np.append(incoming_edges, 0)  

    return adj_matrix


def remove_redundant_not_with_exclusions(adj_matrix):

    n = adj_matrix.shape[0]  
    incoming_edges = np.sum(adj_matrix, axis=0) 
    outgoing_edges = np.sum(adj_matrix, axis=1)  

    while True:
        simplified = False
        for i in range(n):
            if incoming_edges[i] == 0 or outgoing_edges[i] == 0:
                continue
            
            successors = np.where(adj_matrix[i, :] == 1)[0]
            for successor in successors:
                if incoming_edges[successor] == 0 or outgoing_edges[successor] == 0:
                    continue
                
                if incoming_edges[i] == 1 and incoming_edges[successor] == 1:
                    predecessor = np.where(adj_matrix[:, i] == 1)[0]
                    successor_successors = np.where(adj_matrix[successor, :] == 1)[0]
                    
                    if predecessor.size == 1:  
                        for s_successor in successor_successors:
                            adj_matrix[predecessor, s_successor] = 1
                        adj_matrix = np.delete(adj_matrix, [i, successor], axis=0)
                        adj_matrix = np.delete(adj_matrix, [i, successor], axis=1)
                        incoming_edges = np.delete(incoming_edges, [i, successor])
                        outgoing_edges = np.delete(outgoing_edges, [i, successor])
                        
                        simplified = True
                        n -= 2  
                        break  
            if simplified:
                break  

        if not simplified:
            break  

    return adj_matrix


def replace_negative_edges(adj_matrix):

    n = adj_matrix.shape[0]  
    nodes_to_add = np.argwhere(adj_matrix == -1)  
    

    for i, j in nodes_to_add:

        new_node_index = adj_matrix.shape[0]  
        adj_matrix = np.pad(adj_matrix, ((0, 1), (0, 1)), 'constant', constant_values=(0))
        
        adj_matrix[i, new_node_index] = 1  
        adj_matrix[new_node_index, j] = 1          

        adj_matrix[i, j] = 0
    
    return adj_matrix


def aiger_ascii_to_adj_matrix(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
        
    if not lines:  # Check if the list is empty
        raise ValueError(f"The file {file_path} is empty or could not be read.")

    header = lines[0].strip().split(' ')
    num_gates = int(header[5])
    num_inputs = int(header[2])
    num_outputs = int(header[4])

    index_offset = num_inputs
    adj_matrix_size = num_gates + index_offset + num_outputs
    adj_matrix = [[0 for _ in range(adj_matrix_size)] for _ in range(adj_matrix_size)]

    for line in lines:
        if line.startswith('aag') or line.startswith('c'):
            continue
            
        if line.startswith('i'):
            continue
            
        if line.startswith('o'): 
            continue
            
        parts = line.strip().split(' ')        

        if len(parts) == 3:
            gate, in1, in2 = map(int, parts)
            gate = gate // 2

            value_in1 = -1 if in1 % 2 else 1
            node_in1 = in1 // 2

            value_in2 = -1 if in2 % 2 else 1
            node_in2 = in2 // 2

            adj_matrix[node_in1-1][gate-1] = value_in1  
            adj_matrix[node_in2-1][gate-1] = value_in2  
            
    output_int = int(lines[4])
    output_node = output_int // 2
    value_node = -1 if output_int % 2 else 1   
    adj_matrix[output_node-1][-1] = value_node
    
    adj_matrix = np.array(adj_matrix)

    return adj_matrix

def check_for_valid_or_gate_at_output(adj_matrix):

    nodes_without_outgoing = np.where(np.sum(adj_matrix, axis=1) == 0)[0]    

    valid_nodes = []
    
    for node in nodes_without_outgoing:
        predecessors = np.where(adj_matrix[:, node] == 1)[0]
        
        if len(predecessors) == 1:
            pred = predecessors[0]
            if np.sum(adj_matrix[:, pred]) == 1 and np.sum(adj_matrix[pred, :]) == 1:
                pred_predecessors = np.where(adj_matrix[:, pred] == 1)[0]
                
                if len(pred_predecessors) == 1:
                    pred_pred = pred_predecessors[0]
                    if np.sum(adj_matrix[:, pred_pred]) == 2 and np.sum(adj_matrix[pred_pred, :]) == 1:
                        valid_nodes.append(node)
    
    return valid_nodes

def check_for_valid_or_gate_at_output(adj_matrix):
    nodes_without_outgoing = np.where(np.sum(adj_matrix, axis=1) == 0)[0]    
    print(nodes_without_outgoing)  
    valid_nodes = []    
    for node in nodes_without_outgoing:
        predecessors = np.where(adj_matrix[:, node] == 1)[0]        
        if len(predecessors) == 1:
            pred = predecessors[0]
            if np.sum(adj_matrix[:, pred]) == 1 and np.sum(adj_matrix[pred, :]) == 1:
                pred_predecessors = np.where(adj_matrix[:, pred] == 1)[0]                
                if len(pred_predecessors) == 1:
                    pred_pred = pred_predecessors[0]
                    if np.sum(adj_matrix[:, pred_pred]) == 2 and np.sum(adj_matrix[pred_pred, :]) == 1:
                        valid_nodes.append(node)    
    return valid_nodes


def draw_dag_from_adj_matrix(adj_matrix, node_colors=None, ax=None):
    if ax is None:
        ax = plt.gca()   

    G = nx.DiGraph()

    for i, row in enumerate(adj_matrix):
        for j, val in enumerate(row):
            if val != 0:
                edge_label = 'o' if val == -1 else ''
                G.add_edge(i, j, label=edge_label)

    pos = nx.spring_layout(G)  
    edge_labels = nx.get_edge_attributes(G, 'label')

    if node_colors is None:
        node_colors = {}
    colors = [node_colors.get(node, 'lightblue') for node in G.nodes()]

    nx.draw(G, pos, with_labels=True, node_color=colors, node_size=500, edge_color='gray', linewidths=1, font_size=12, ax=ax)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', ax=ax)


def count_gates2(adj_matrix):

    nodes_with_incoming = np.count_nonzero(adj_matrix, axis=0) 
    
    nodes_with_outgoing = np.count_nonzero(adj_matrix, axis=1) 
    
    nodes_with_both = np.logical_and(nodes_with_incoming, nodes_with_outgoing)
    
    return np.sum(nodes_with_both)


# +
def delete_nodes_from_adj_matrix(adj_matrix, nodes_to_delete):

    adj_matrix_copy = adj_matrix.copy()
    for node in nodes_to_delete:
        adj_matrix_copy[node, :] = 0  
        adj_matrix_copy[:, node] = 0  
    return adj_matrix_copy

def check_for_valid_or_gate_at_output_and_replace_for_or_gate(adj_matrix):

    modified_adj_matrix = adj_matrix.copy()
    
    nodes_without_outgoing = np.where(np.sum(modified_adj_matrix, axis=1) == 0)[0]
    
    for node in nodes_without_outgoing:
        predecessors = np.where(modified_adj_matrix[:, node] == 1)[0]
        
        if len(predecessors) == 1:
            pred = predecessors[0]
            if np.sum(modified_adj_matrix[:, pred]) == 1 and np.sum(modified_adj_matrix[pred, :]) == 1:
                pred_predecessors = np.where(modified_adj_matrix[:, pred] == 1)[0]
                
                if len(pred_predecessors) == 1:
                    pred_pred = pred_predecessors[0]
                    if np.sum(modified_adj_matrix[:, pred_pred]) == 2 and np.sum(modified_adj_matrix[pred_pred, :]) == 1:
                        modified_adj_matrix = delete_nodes_from_adj_matrix(modified_adj_matrix, [node, pred])
    
    return modified_adj_matrix


def random_part_selection(df, length):
    unique_repressors = df['Repressor'].unique()  
    selected_indices = []

    while len(selected_indices) < length:
        index = random.randint(0, len(df) - 1) 
        repressor = df.loc[index, 'Repressor']
        if repressor in unique_repressors:
            selected_indices.append(index)
            unique_repressors = unique_repressors[unique_repressors != repressor]  
    return selected_indices

def assign_representations_with_io_nodes(adj_matrix, df, node_representation_indices):
    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)
    
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) > 0]
    print(input_nodes)
    
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0 and G.in_degree(node) > 0]
    print(output_nodes)
    
    for node in G.nodes():
        if node not in input_nodes and node not in output_nodes:
            if node < len(node_representation_indices):
                row_index = node_representation_indices[node]
                for col in df.columns:
                    G.nodes[node][col] = df.iloc[row_index][col]
            else:
                print(f"Warning: Node {node} is out of bounds for node_representation_indices.")
        else:
            G.nodes[node]['type'] = 'input' if node in input_nodes else 'output'    
    return G


def assign_representations_with_io_nodes_2(adj_matrix, df, node_representation_indices):
    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)    
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) > 0]    
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0 and G.in_degree(node) > 0]    
    representation_index = 0    
    for node in G.nodes():
        if node not in input_nodes and node not in output_nodes:
            if representation_index < len(node_representation_indices):
                row_index = node_representation_indices[representation_index]
                for col in df.columns:
                    G.nodes[node][col] = df.iloc[row_index][col]
                representation_index += 1
            else:
                print(f"Warning: Not enough representation indices provided for all non-input/output nodes.")
        else:
            G.nodes[node]['type'] = 'input' if node in input_nodes else 'output'    
    return G

def assign_representations_with_io_nodes_3(adj_matrix, df, node_representation_indices):    

    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)
    
    disconnected_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) == 0]
    G.remove_nodes_from(disconnected_nodes)
    
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]
    
    non_io_nodes = [node for node in G.nodes() if node not in input_nodes and node not in output_nodes]
    
    if len(non_io_nodes) != len(node_representation_indices):
        raise ValueError("Length of node_representation_indices does not match the number of non-input/output nodes.")
    
    for node, rep_index in zip(non_io_nodes, node_representation_indices):
        row_index = rep_index
        for col in df.columns:
            G.nodes[node][col] = df.iloc[row_index][col]
    
    for node in input_nodes:
        G.nodes[node]['type'] = 'input'
    for node in output_nodes:
        G.nodes[node]['type'] = 'output'
    
    return G

def assign_representations_with_io_nodes_3_DiGraph(G, df, node_representation_indices, topological_sort = False):    
    G = G.copy()        
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]    
    non_io_nodes = [node for node in G.nodes() if node not in input_nodes and node not in output_nodes]    
    if len(non_io_nodes) != len(node_representation_indices):
        raise ValueError("Length of node_representation_indices does not match the number of non-input/output nodes.")    
    if topological_sort:
        ordering = []                     
        for n in nx.topological_sort(G):   
            if n in non_io_nodes:              
                ordering.append(n)  
        non_io_nodes = ordering                     
    else:
        non_io_nodes = sorted(non_io_nodes)    
    for node, rep_index in zip(non_io_nodes, node_representation_indices):
        row_index = rep_index
        for col in df.columns:
            G.nodes[node][col] = df.iloc[row_index][col]    
    for node in input_nodes:
        G.nodes[node]['type'] = 'input'
    for node in output_nodes:
        G.nodes[node]['type'] = 'output'    
    return G

def assign_io_nodes(adj_matrix):
    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)    
    disconnected_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) == 0]
    G.remove_nodes_from(disconnected_nodes)    
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]       
    for node in input_nodes:
        G.nodes[node]['type'] = 'input'
    for node in output_nodes:
        G.nodes[node]['type'] = 'output'    
    return G

def count_nodes(adj_matrix):
    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)    
    disconnected_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) == 0]
    G.remove_nodes_from(disconnected_nodes)
    
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]
    
    non_io_nodes = len(G.nodes()) - len(input_nodes) - len(output_nodes)
    
    return len(input_nodes), len(output_nodes), non_io_nodes

def hill_function(x, ymax, ymin, Ka, n):
    return ymin + (((Ka**n)*(ymax - ymin)) / (x**n + Ka**n))

def propagate_signals_through_graph(G, input_signals, composition="sum_before_hill",
                                     output_scale=0.4):
    """
    ``composition`` selects how a node with multiple incoming edges combines
    them, mirroring `SimConfig.composition` in the ODE simulator:
      - "sum_before_hill" (default): one shared promoter — predecessor RPU
            values are summed first, then passed through the node's Hill
            curve once:  y = hill(sum(x_i))
      - "sum_after_hill": two independent promoters (model A) — the node's
            Hill curve is applied separately to each predecessor and the
            resulting fluxes are added, subtracting (k-1)*ymin so the shared
            baseline isn't double-counted:  y = sum(hill(x_i)) - (k-1)*ymin

    ``output_scale`` multiplies the output node's summed signal (default
    0.4, matching the historical hardcoded constant -- pass a different
    value to use a different output calibration without touching every
    caller's assumed default).
    """
    c = output_scale
    outputs = {node: 0 for node in G.nodes()}
    for node, signal in input_signals.items():
        outputs[node] = signal
    for node in nx.topological_sort(G):
        if G.nodes[node].get('type') == 'output':
            outputs[node] = c*(sum(outputs[predecessor] for predecessor in G.predecessors(node)))
        elif node not in input_signals:
            predecessor_signals = [outputs[predecessor] for predecessor in G.predecessors(node)]
            ymax = G.nodes[node].get('ymaxa', 0)
            ymin = G.nodes[node].get('ymina', 0)
            Ka = G.nodes[node].get('Ka', 1)
            n = G.nodes[node].get('n', 1)
            if composition == "sum_after_hill":
                k = len(predecessor_signals)
                outputs[node] = sum(
                    hill_function(x, ymax, ymin, Ka, n) for x in predecessor_signals) - (k - 1) * ymin
                continue
            if composition != "sum_before_hill":
                raise ValueError(
                    f"Unknown composition rule {composition!r}; "
                    "expected 'sum_before_hill' or 'sum_after_hill'."
                )
            cumulative_input = sum(predecessor_signals)
            outputs[node] = hill_function(cumulative_input, ymax, ymin, Ka, n)
    output_signals = {node: signal for node, signal in outputs.items() if G.nodes[node].get('type') == 'output'}
    return output_signals

def propagate_signals_through_graph_logic(G, input_signals):
    outputs = {node: 0 for node in G.nodes()}  
    for node, signal in input_signals.items():
        outputs[node] = signal
    for node in nx.topological_sort(G):
        if G.nodes[node].get('type') == 'output':
            predecessor_signals = [outputs[predecessor] for predecessor in G.predecessors(node)]
            if len(predecessor_signals) == 1:
                outputs[node] = predecessor_signals[0]
            else:
                outputs[node] = int(any(predecessor_signals))
        elif node not in input_signals:
            predecessor_signals = [outputs[predecessor] for predecessor in G.predecessors(node)]
            if len(predecessor_signals) == 1:
                outputs[node] = 0 if predecessor_signals[0] else 1
            elif len(predecessor_signals) == 2:
                outputs[node] = 0 if any(predecessor_signals) else 1
            else:
                print(f"Warning: Node {node} has an unsupported number of inputs: {len(predecessor_signals)}.")
    output_signals = {node: signal for node, signal in outputs.items() if G.nodes[node].get('type') == 'output'}
    return output_signals

def simulate_signal_propagation(G, input_signals_list):
    all_outputs = []
    for input_signals in input_signals_list:
        outputs = propagate_signals_through_graph(G, input_signals)      
        all_outputs.append(outputs)    
    return all_outputs

def simulate_signal_propagation_binary(G, input_signals_list):
    all_outputs = []
    for input_signals in input_signals_list:
        outputs = propagate_signals_through_graph_logic(G, input_signals)        
        all_outputs.append(outputs)    
    return all_outputs

def compare_simulate_signal_propagation_binary_outout_to_hex(input_list, hex_number):
    binary_string = ''.join(str(list(d.values())[0]) for d in input_list)    
    binary_integer = int(binary_string, 2)    
    hex_integer = int(hex_number, 16)    
    return binary_integer == hex_integer

def count_nodes_with_no_incoming_edges_but_not_isolated(matrix):
    no_incoming_edges = np.sum(matrix, axis=0) == 0
    no_outgoing_edges = np.sum(matrix, axis=1) == 0
    not_isolated = ~(no_incoming_edges & no_outgoing_edges)
    result = no_incoming_edges & not_isolated
    return np.sum(result)

def is_list_empty(lst):
    return not lst

def simulated_annealing_cello_v2(df, adj_matrix, initial_solution, Tmax, Tmin, iterations_before_Tmin, iterations_at_Tmin=10000):

    current_solution = initial_solution
    
    G = assign_representations_with_io_nodes_3(adj_matrix, df, current_solution)
    actual_logic = simulate_signal_propagation(G, input_signals_list_small_molecules)
    expected_logic = simulate_signal_propagation_binary(G, input_signals_list_binary)
    current_score = calculate_circuit_score(expected_logic, actual_logic)
    optimal_score = current_score
    optimal_solution = current_solution

    LOGMAX = math.log10(Tmax)
    LOGMIN = math.log10(Tmin)
    LOGINC = (LOGMAX - LOGMIN) / iterations_before_Tmin
    
    temperature = Tmax
    i = 0
    no_improve = 0
    iterations_since_Tmin = 0

    total_iterations = iterations_before_Tmin + iterations_at_Tmin
    pbar = tqdm(total=total_iterations, desc="Optimizing", leave=True)

    optimal_scores = []
    iteration_numbers = []

    while True:
        new_solution = perform_action(current_solution, df)        
        G = assign_representations_with_io_nodes_3(adj_matrix, df, new_solution)
        actual_logic = simulate_signal_propagation(G, input_signals_list_small_molecules)
        expected_logic = simulate_signal_propagation_binary(G, input_signals_list_binary)        
        new_score = calculate_circuit_score(expected_logic, actual_logic)
        if acceptance_probability(current_score, new_score, temperature) > random.random():
            current_solution = new_solution
            current_score = new_score
            if new_score > optimal_score:
                optimal_score = new_score
                optimal_solution = new_solution           
            else:
                pass
        else:
            pass
        optimal_scores.append(optimal_score)
        iteration_numbers.append(i)

        if i >= total_iterations:
            break  
        if temperature > Tmin:
            logTemperature = LOGMAX - i * LOGINC
            temperature = math.pow(10, logTemperature)
        else:
            temperature = Tmin  
            iterations_since_Tmin += 1
        i += 1      

        pbar.update(1)

    pbar.close()

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.figure(figsize=(8, 4))
    plt.plot(iteration_numbers, optimal_scores, marker='o', markersize=3, linestyle='--', color='b')
    plt.title('Iterations vs Highest Score', fontdict={'fontname': 'DejaVu Sans'})
    plt.xlabel('Iteration', fontdict={'fontname': 'DejaVu Sans'})
    plt.ylabel('Circuit Score', fontdict={'fontname': 'DejaVu Sans'})
    plt.show()

    return optimal_score, optimal_solution  

def calculate_circuit_score(logical_list, physical_list):

    lowest_true = None
    highest_false = None

    for logical_dict, physical_dict in zip(logical_list, physical_list):
        logical_key = list(logical_dict.keys())[0]
        logical_value = list(logical_dict.values())[0]
        physical_key = list(physical_dict.keys())[0]
        physical_value = list(physical_dict.values())[0]

        if logical_value:  
            if lowest_true is None or physical_value < lowest_true:
                lowest_true = physical_value
        else:  
            if highest_false is None or physical_value > highest_false:
                highest_false = physical_value

    if lowest_true is not None and highest_false is not None:
        ratio = lowest_true / highest_false
        return ratio
    else:
        return None

# ---------------------------------------------------------------------------
# Alternative circuit-function-quality metrics
#
# calculate_circuit_score() above is the Cello-style *guaranteed* on/off ratio:
# lowest_true / highest_false, fixed entirely by the single worst ON row and the
# single worst OFF row of the truth table. The metrics below are complementary --
# they consume the same (logical_list, physical_list): one single-key dict per
# truth-table row, the expected boolean output and the simulated RPU output for
# that row, in matching order -- but summarise behaviour across *all* states.
# Each returns a single float (or None when the truth table has no ON row or no
# OFF row); the docstring notes whether higher or lower is better.
# ---------------------------------------------------------------------------

_RPU_FLOOR = 1e-12  # guard so log/ratio operations stay finite for ~0 outputs


def _split_on_off(logical_list, physical_list):
    """Return (on_values, off_values) as float numpy arrays: the simulated RPU
    outputs grouped by the expected boolean output of their truth-table row.
    Shared unpacking for every metric below (same single-key-dict layout as
    calculate_circuit_score)."""
    on_values, off_values = [], []
    for logical_dict, physical_dict in zip(logical_list, physical_list):
        logical_value = list(logical_dict.values())[0]
        physical_value = float(list(physical_dict.values())[0])
        (on_values if logical_value else off_values).append(physical_value)
    return (np.asarray(on_values, dtype=float),
            np.asarray(off_values, dtype=float))


def calculate_mean_dynamic_range(logical_list, physical_list, *, geometric=True):
    """Average ON/OFF separation across all states instead of worst-vs-worst.
    HIGHER is better; same units/scale as calculate_circuit_score.

    geometric=True (default): 10 ** (mean(log10 ON) - mean(log10 OFF)), the
        ratio of the geometric-mean ON output to the geometric-mean OFF output.
    geometric=False: arithmetic mean(ON) / mean(OFF).
    """
    on, off = _split_on_off(logical_list, physical_list)
    if on.size == 0 or off.size == 0:
        return None
    if geometric:
        on = np.clip(on, _RPU_FLOOR, None)
        off = np.clip(off, _RPU_FLOOR, None)
        return float(10.0 ** (np.mean(np.log10(on)) - np.mean(np.log10(off))))
    return float(np.mean(on) / max(np.mean(off), _RPU_FLOOR))


def calculate_state_margin_summary(logical_list, physical_list,
                                   threshold=None, percentile=10.0):
    """Per-state logic margin, in log10 units, relative to a single decision
    threshold (default: geometric mean of the worst ON and worst OFF output --
    the boundary implied by calculate_circuit_score).

    For an ON row the margin is log10(rpu / threshold); for an OFF row it is
    log10(threshold / rpu). Positive => that state sits on the correct side.

    Returns a summary dict (not a bare float) so the caller can pick an
    aggregate:
      - "min"              worst state; > 0 iff every state is separated
      - "mean"             average margin over all states (HIGHER better)
      - "percentile"       the `percentile`-th percentile margin (default 10th)
      - "fraction_correct" fraction of states with margin > 0
      - "threshold"        the threshold actually used
    calculate_circuit_score is 10 ** (2 * "min") when measured against this
    same default threshold.
    """
    on, off = _split_on_off(logical_list, physical_list)
    if on.size == 0 or off.size == 0:
        return None
    on = np.clip(on, _RPU_FLOOR, None)
    off = np.clip(off, _RPU_FLOOR, None)
    if threshold is None:
        threshold = float(np.sqrt(on.min() * off.max()))
    threshold = max(threshold, _RPU_FLOOR)
    margins = np.concatenate([np.log10(on / threshold),
                              np.log10(threshold / off)])
    return {
        "threshold": threshold,
        "min": float(margins.min()),
        "mean": float(margins.mean()),
        "percentile": float(np.percentile(margins, percentile)),
        "fraction_correct": float(np.mean(margins > 0.0)),
    }


def calculate_separation_zscore(logical_list, physical_list):
    """Standardised separation of the ON vs OFF output clouds in log10 space:
    (mean(log10 ON) - mean(log10 OFF)) / pooled_std. HIGHER is better. Unlike
    a worst/worst ratio it rewards tight, consistent ON and OFF populations
    and penalises spread within either class. The pooled std is floored at
    1e-6 so the ratio stays finite for degenerate (zero-variance) inputs."""
    on, off = _split_on_off(logical_list, physical_list)
    if on.size == 0 or off.size == 0:
        return None
    lon = np.log10(np.clip(on, _RPU_FLOOR, None))
    loff = np.log10(np.clip(off, _RPU_FLOOR, None))
    n1, n2 = lon.size, loff.size
    pooled_var = (n1 * lon.var() + n2 * loff.var()) / (n1 + n2)
    pooled_std = max(float(np.sqrt(pooled_var)), 1e-6)
    return float((lon.mean() - loff.mean()) / pooled_std)


def calculate_state_separability_auc(logical_list, physical_list):
    """Probability that a randomly chosen ON state has a higher output than a
    randomly chosen OFF state (ties = 0.5) -- the ROC-AUC of thresholding the
    raw output to classify a state as ON vs OFF. 1.0 => some threshold
    separates every state; 0.5 => no separation. HIGHER is better. Rank-based,
    so insensitive to the absolute RPU scale and to outliers."""
    on, off = _split_on_off(logical_list, physical_list)
    if on.size == 0 or off.size == 0:
        return None
    diff = on[:, None] - off[None, :]
    wins = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    return float(wins / (on.size * off.size))


def calculate_truth_table_rmse(logical_list, physical_list):
    """Fidelity of the full predicted response to the ideal digital response.
    LOWER is better (0 = perfectly digital). Every output is mapped to [0, 1]
    by log10-scaling between the smallest and largest output across all states,
    then compared to the target boolean vector (0 for OFF rows, 1 for ON rows);
    the return value is the RMSE over all states, so every state that leans the
    wrong way is penalised, not only the extremes."""
    on, off = _split_on_off(logical_list, physical_list)
    if on.size == 0 or off.size == 0:
        return None
    values, targets = [], []
    for logical_dict, physical_dict in zip(logical_list, physical_list):
        targets.append(1.0 if list(logical_dict.values())[0] else 0.0)
        values.append(float(list(physical_dict.values())[0]))
    values = np.clip(np.asarray(values, dtype=float), _RPU_FLOOR, None)
    targets = np.asarray(targets, dtype=float)
    lo, hi = np.log10(values.min()), np.log10(values.max())
    norm = np.zeros_like(values) if hi <= lo else (np.log10(values) - lo) / (hi - lo)
    return float(np.sqrt(np.mean((norm - targets) ** 2)))


def calculate_signal_error_rate(logical_list, physical_list, threshold=None):
    """Fraction of truth-table states on the wrong side of a single decision
    threshold (default: geometric mean of the worst ON and worst OFF output).
    LOWER is better (0 => one threshold classifies every state correctly);
    a hard digital error count to complement the analogue-margin metrics."""
    on, off = _split_on_off(logical_list, physical_list)
    if on.size == 0 or off.size == 0:
        return None
    on_c = np.clip(on, _RPU_FLOOR, None)
    off_c = np.clip(off, _RPU_FLOOR, None)
    if threshold is None:
        threshold = float(np.sqrt(on_c.min() * off_c.max()))
    threshold = max(threshold, _RPU_FLOOR)
    errors = np.sum(on <= threshold) + np.sum(off >= threshold)
    return float(errors / (on.size + off.size))


def calculate_mean_growth_score(per_state_growth_scores):
    """Average-case counterpart to the worst-case toxicity/growth score (which
    takes the min multiplied-growth across truth-table states). Takes the
    per-state multiplied-growth values and returns their mean, so a circuit
    that is toxic in only one rare state is not summarised solely by that
    state. HIGHER is better. Returns None for an empty input."""
    scores = np.asarray(list(per_state_growth_scores), dtype=float)
    if scores.size == 0:
        return None
    return float(np.mean(scores))


def perform_action_v2(selected_indices, repressor_data):
    selection1 = random.choice(selected_indices)
    action = random.randint(1, 2)    
    if action == 1:
        available_selections = selected_indices.copy()
        available_selections.remove(selection1)
        selection2 = random.choice(available_selections)        
        index_selection1 = selected_indices.index(selection1)        
        index_selection2 = selected_indices.index(selection2)        
        selected_indices[index_selection1] = selection2
        selected_indices[index_selection2] = selection1        
    else:        
        selected_repressor = repressor_data.loc[selection1, 'Repressor']

        same_repressor_indices = repressor_data.index[repressor_data['Repressor'] == selected_repressor].tolist()
        same_repressor_indices.remove(selection1)  

        selected_repressors = repressor_data.loc[selected_indices, 'Repressor'].unique()

        non_overlapping_indices = repressor_data.index[~repressor_data['Repressor'].isin(selected_repressors)].tolist()
        
        available_selections = same_repressor_indices + non_overlapping_indices

        selection2 = random.choice(available_selections)
        
        index_selection1 = selected_indices.index(selection1)        
        selected_indices[index_selection1] = selection2
        
    return selected_indices


def swap_within_circuit(current_solution, gateA, gateB):

    current_solution_copy = current_solution.copy()    
    index_gateA = current_solution_copy.index(gateA) 
    index_gateB = current_solution_copy.index(gateB)    
    
    current_solution_copy[index_gateA] = gateB
    current_solution_copy[index_gateB] = gateA

    return current_solution_copy


def swap_with_library(current_solution, circuit_gate, library_gate):

    current_solution_copy = current_solution.copy()    
    index_circuit_gate = current_solution_copy.index(circuit_gate) 
    current_solution_copy[index_circuit_gate] = library_gate
    
    return current_solution_copy

def perform_action(selected_indices, repressor_data):
    selection1 = random.choice(selected_indices)       
    action = random.randint(1, 2)    
    if action == 1:
        available_selections = selected_indices.copy()
        available_selections.remove(selection1)
        selection2 = random.choice(available_selections)        
        index_selection1 = selected_indices.index(selection1)        
        index_selection2 = selected_indices.index(selection2)        
        selected_indices[index_selection1] = selection2
        selected_indices[index_selection2] = selection1        
    else:
        selected_repressor = repressor_data.loc[selection1, 'Repressor']
        same_repressor_indices = repressor_data.index[repressor_data['Repressor'] == selected_repressor].tolist()
        same_repressor_indices.remove(selection1) 
        selected_repressors = repressor_data.loc[selected_indices, 'Repressor'].unique()
        non_overlapping_indices = repressor_data.index[~repressor_data['Repressor'].isin(selected_repressors)].tolist()        
        available_selections = same_repressor_indices + non_overlapping_indices
        selection2 = random.choice(available_selections)      
        index_selection1 = selected_indices.index(selection1)        
        selected_indices[index_selection1] = selection2        
    return selected_indices

def acceptance_probability(old_score, new_score, temperature):
    if new_score > old_score:
        return 1.0
    else:
        return math.exp((new_score - old_score) / temperature)

def simulated_annealing_cello_v1(df, adj_matrix, initial_solution, Tmax, C, max_no_improve=10000):
    current_solution = initial_solution    
    G = assign_representations_with_io_nodes_3(adj_matrix, df, current_solution)
    actual_logic = simulate_signal_propagation(G, input_signals_list_small_molecules)
    expected_logic = simulate_signal_propagation_binary(G, input_signals_list_binary)
    current_score = calculate_circuit_score(expected_logic, actual_logic)

    temperature = Tmax
    i = 0
    no_improve = 0

    while temperature > 0 or no_improve < max_no_improve:
        new_solution = perform_action(current_solution, df)
        
        G = assign_representations_with_io_nodes_3(adj_matrix, df, new_solution)
        actual_logic = simulate_signal_propagation(G, input_signals_list_small_molecules)
        expected_logic = simulate_signal_propagation_binary(G, input_signals_list_binary)
        
        new_score = calculate_circuit_score(expected_logic, actual_logic)

        if acceptance_probability(current_score, new_score, temperature) > random.random():
            current_solution = new_solution
            if new_score > current_score:
                current_score = new_score
                no_improve = 0
                print(f"Iteration: {i}, Temperature: {temperature:.4f}, Improved Score: {current_score}")
            else:
                no_improve += 1
        else:
            no_improve += 1

        if temperature > 0:
            temperature = Tmax * math.exp(-C * i)
            i += 1
        elif no_improve >= max_no_improve:
            break

    return current_solution, current_score


def draw_network_with_colors_and_labels_from_G(G, seed = 42):
    color_mapping = {
        'AmeR': 'lightblue',
        'HlyIIR': 'lightgreen',
        'PhlF': 'orange',
        'AmtR': 'blue',
        'IcaRA': 'lightpink',
        'PsrA': 'thistle', 
        'BetI': 'darkblue',
        'LitR': 'purple',
        'QacR': 'green',
        'BM3R1': 'red',
        'LmrA': 'darkorange',
        'SrpR': 'darkgreen'
    }

    edge_colors = []
    labels = {}
    
    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]
    
    sorted_input_nodes = sorted(input_nodes, reverse=True)    

    input_labels = {node: f"{string.ascii_uppercase[i]}, {node}" for i, node in enumerate(sorted_input_nodes)}    
  
    for node, data in G.nodes(data=True):
        node_edge_color = 'gray' 
        node_label = 'N/A' 
        if node in input_labels:
            node_label = input_labels[node]
            node_edge_color = 'yellow'  
        elif node in output_nodes:
            node_label = "Y"
            node_edge_color = 'yellow'  
        elif 'Repressor' in data and 'RBS' in data:
            repressor = data['Repressor']
            rbs = data['RBS']
            node_label = f"{repressor}\n{rbs}"
            node_edge_color = color_mapping.get(repressor, 'y')
        
        labels[node] = node_label
        edge_colors.append(node_edge_color)

    pos = nx.spring_layout(G, seed=seed)
    nx.draw(G, pos, node_color='white', with_labels=False, node_size=800, 
            edgecolors=edge_colors, linewidths=2)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8)
    plt.show()

def visualize_cuts(G, node, cuts):
    pos = nx.spring_layout(G)
    
    PIs = [n for n in G.nodes() if G.in_degree(n) == 0]
    POs = [n for n in G.nodes() if G.out_degree(n) == 0]
    
    plt.figure(figsize=(10, 6))
    nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=700)
    nx.draw_networkx_nodes(G, pos, nodelist=PIs+POs, node_color='none', edgecolors='yellow', linewidths=2)
    plt.title('Original Graph')
    plt.show()
    
    for i, cut in enumerate(cuts, start=1):
        plt.figure(figsize=(10, 6))
        nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=700)
        nx.draw_networkx_nodes(G, pos, nodelist=cut, node_color='orange')
        nx.draw_networkx_nodes(G, pos, nodelist=[node], node_color='red')
        nx.draw_networkx_nodes(G, pos, nodelist=PIs+POs, node_color='none', edgecolors='yellow', linewidths=2)
        plt.title(f'Cut {i}: {cut}')
        plt.show()        
        
def visualize_subgraphs_from_cuts(G, target_node, cuts):
    pos = nx.spring_layout(G)  
    
    for i, cut in enumerate(cuts, start=1):
        plt.figure(figsize=(10, 6))

        nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=700)

        nx.draw_networkx_nodes(G, pos, nodelist=cut, node_color='orange')

        G_modified = G.copy()
        G_modified.remove_nodes_from(cut)

        if target_node in G_modified:
            ancestors = nx.ancestors(G_modified, target_node) | {target_node}
            subgraph = G_modified.subgraph(ancestors)
            nx.draw(subgraph, pos, with_labels=True, node_color='green', edge_color='gray', node_size=700)
        
        if target_node in G:
            nx.draw_networkx_nodes(G, pos, nodelist=[target_node], node_color='red')

        PIs = [n for n in G.nodes() if G.in_degree(n) == 0]
        POs = [n for n in G.nodes() if G.out_degree(n) == 0]
        nx.draw_networkx_nodes(G, pos, nodelist=PIs+POs, node_color='none', edgecolors='yellow', linewidths=2)
        
        plt.title(f'Enhanced Visualization for Cut {i}: {cut}, around {target_node}')
        plt.show()
        
def generate_subgraph(G, target_node, cut, draw = True, colors=None):
    
    defaults = {
        "base": "grey",
        "subgraph": "blue",
        "cut": "red",
        "target": "green",
    }
    colors = {**defaults, **(colors or {})}    

    ancestors_of_target = nx.ancestors(G, target_node)
    descendants_of_cut = set()
    for node in cut:
        descendants_of_cut.update(nx.descendants(G, node))
    required_nodes = ancestors_of_target.intersection(descendants_of_cut).union(cut, {target_node})

    subgraph = G.subgraph(required_nodes).copy()

    edges_to_remove = [(u, v) for u, v in subgraph.edges() if u in cut and v in cut]
    subgraph.remove_edges_from(edges_to_remove)        
    
    if (draw):
        pos = nx.spring_layout(G)  
        nx.draw_networkx_nodes(G, pos, node_color=colors["base"], alpha=0.2)
        nx.draw_networkx_edges(G, pos, edge_color=colors["base"], alpha=0.2)
        nx.draw_networkx_labels(G, pos)

        nx.draw_networkx_nodes(subgraph, pos, nodelist=subgraph.nodes(), node_color=colors["subgraph"], alpha=0.9)
        nx.draw_networkx_edges(subgraph, pos, edgelist=subgraph.edges(), edge_color=colors["subgraph"], alpha=0.9)

        nx.draw_networkx_nodes(G, pos, nodelist=cut, node_color=colors["cut"], alpha=0.9)
        nx.draw_networkx_nodes(G, pos, nodelist=[target_node], node_color=colors["target"], alpha=0.9)

        plt.show()
    return subgraph


def visualize_result(G, target_node, cut):       
    subgraph_nodes = set([target_node]) | set(cut)        
    pos = nx.spring_layout(G)  
    nx.draw_networkx_nodes(G, pos, node_color="grey", alpha=0.2)
    nx.draw_networkx_edges(G, pos, edge_color="grey", alpha=0.2)
    nx.draw_networkx_labels(G, pos)
    nx.draw_networkx_nodes(G, pos, nodelist=cut, node_color="red", alpha=0.9)
    nx.draw_networkx_nodes(G, pos, nodelist=[target_node], node_color="green", alpha=0.9)
    plt.show()

def evaluate_node(G, node, node_values):
    if node in node_values:
        return node_values[node]  
    if G.nodes[node].get('type') == 'output':
        source_node = list(G.in_edges(node))[0][0]
        node_values[node] = evaluate_node(G, source_node, node_values)
    else:
        incoming_edges = list(G.in_edges(node))
        if len(incoming_edges) == 1:
            source_node = incoming_edges[0][0]
            source_value = evaluate_node(G, source_node, node_values)
            node_values[node] = 1 - source_value  
        elif len(incoming_edges) == 2:
            source_node1 = incoming_edges[0][0]
            source_node2 = incoming_edges[1][0]
            source_value1 = evaluate_node(G, source_node1, node_values)
            source_value2 = evaluate_node(G, source_node2, node_values)
            node_values[node] = int(not (source_value1 or source_value2))  
        else:
            raise ValueError(f"Node {node} has an unsupported number of incoming edges: {len(incoming_edges)}")
    
    return node_values[node]

def calculate_truth_table(G):
    input_nodes = sorted([node for node in G.nodes() if G.in_degree(node) == 0])
    output_nodes = sorted([node for node in G.nodes() if G.out_degree(node) == 0])    
    truth_table = {}
    for inputs in itertools.product([0, 1], repeat=len(input_nodes)):
        node_values = dict(zip(input_nodes, inputs))    
        outputs = tuple(evaluate_node(G, node, node_values) for node in output_nodes)
        truth_table[inputs] = outputs
    return truth_table

def evaluate_node_v2(G, node, node_values):
    if node in node_values:
        return node_values[node]
    incoming_edges = list(G.in_edges(node))    
    if G.nodes[node].get('type') == 'output':
        or_result = 0
        for edge in incoming_edges:
            source_node = edge[0]
            source_value = evaluate_node_v2(G, source_node, node_values)
            or_result = or_result or source_value
        node_values[node] = or_result
    elif len(incoming_edges) == 1:
        source_node = incoming_edges[0][0]
        source_value = evaluate_node_v2(G, source_node, node_values)
        node_values[node] = 1 - source_value  
    elif len(incoming_edges) == 2:
        nor_result = 1
        for edge in incoming_edges:
            source_node = edge[0]
            source_value = evaluate_node_v2(G, source_node, node_values)
            nor_result = nor_result and (1 - source_value) 
        node_values[node] = nor_result
    else:
        raise ValueError(f"Node {node} cannot be evaluated. It has {len(incoming_edges)} incoming edges.")    
    return node_values[node]

def calculate_truth_table_v2(G):
    input_nodes = sorted([node for node in G.nodes() if G.in_degree(node) == 0])
    output_nodes = sorted([node for node in G.nodes() if G.out_degree(node) == 0])   
    truth_table = {}
    for inputs in itertools.product([0, 1], repeat=len(input_nodes)):
        node_values = dict(zip(input_nodes, inputs))  
        results = []
        for output_node in output_nodes:
            value = evaluate_node_v2(G, output_node, node_values)
            results.append(value)
        outputs = tuple(results)
        truth_table[inputs] = outputs
    return truth_table

def write_tt_files(G, truth_table, folder: Path, basename="truth_table"):
    folder.mkdir(parents=True, exist_ok=True)

    input_nodes  = sorted([n for n in G.nodes() if G.in_degree(n) == 0])
    output_nodes = sorted([n for n in G.nodes() if G.out_degree(n) == 0])

    combos = list(itertools.product([0, 1], repeat=len(input_nodes)))
    header = [*(str(x) for x in input_nodes), *(str(y) for y in output_nodes)]

    csv_path = folder / f"{basename}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for iv in combos:
            ov = truth_table.get(iv)
            if ov is None:  
                continue
            w.writerow([*iv, *ov])
    lines = []
    lines.append(" | ".join(header))
    lines.append("-" * len(lines[0]))
    for iv in combos:
        ov = truth_table.get(iv)
        if ov is None:
            continue
        lines.append(" ".join(map(str, iv)) + " | " + " ".join(map(str, ov)))
    (folder / f"{basename}.txt").write_text("\n".join(lines) + "\n")

def truth_table_to_index(truth_table):
    binary_string = ''.join(str(output[0]) for output in truth_table.values())  
    return int(binary_string, 2)

def find_feasible_cuts(G, target_node, max_cut_size=3, filter_redundant=True):
    feasible_cuts = []
    predecessors = nx.ancestors(G, target_node)
    predecessors.add(target_node)  
    PIs = [node for node in G.nodes() if G.in_degree(node) == 0 and node in predecessors]
    
    def is_fanout_free(cut):      
        ancestors_of_target = nx.ancestors(G, target_node)
        descendants_of_cut = set()
        for node in cut:
            descendants_of_cut.update(nx.descendants(G, node))      
        cone = ancestors_of_target.intersection(descendants_of_cut)
        fanout_free = True
        for node in cone:
            for successor in G.successors(node):
                if successor not in cone and successor != target_node:
                    fanout_free = False
                    return fanout_free  
        return fanout_free

    def is_valid_cut(cut, target):
        if target in cut:
            return False
        paths_meet_criteria = True  
        for pi_node in PIs:
            all_paths = list(nx.all_simple_paths(G, source=pi_node, target=target))
            path_includes_cut = all(set(path).intersection(cut) for path in all_paths)
            if not path_includes_cut:
                paths_meet_criteria = False
                return False  
        return is_fanout_free(cut)
    for cut_size in range(1, min(max_cut_size + 1, len(predecessors))): 
        for cut in combinations(predecessors, cut_size): 
            if is_valid_cut(cut, target_node): 
                feasible_cuts.append(set(cut))
    if filter_redundant:
        non_redundant_cuts = []
        for cut in sorted(feasible_cuts, key=len):
            if not any(other_cut <= cut for other_cut in non_redundant_cuts):
                non_redundant_cuts.append(cut)
        feasible_cuts = [tuple(cut) for cut in non_redundant_cuts]
    else:
        feasible_cuts = [tuple(cut) for cut in feasible_cuts]
    return feasible_cuts

def rename_nodes_by_mapping_input_nodes(dag_to_rename, mapping_source, mapping_target):    
    if len(mapping_source) != len(mapping_target):
        raise ValueError("The mapping arrays must be of equal length.")
    nodes_with_incoming_edges = [node for node in dag_to_rename.nodes() if dag_to_rename.in_degree(node) > 0]
    intermediate_mapping = {}
    for node in dag_to_rename.nodes():
        if node in nodes_with_incoming_edges:
            intermediate_mapping[node] = f"{node}*"
        else:
            if node in mapping_target:
                intermediate_mapping[node] = mapping_source[mapping_target.index(node)]
            else:
                intermediate_mapping[node] = node
    dag_copy = nx.relabel_nodes(dag_to_rename, intermediate_mapping, copy=True)
    return dag_copy

def rename_nodes_by_mapping_exit_points(dag_to_rename, mapping_source):
    exit_points = [node for node in dag_to_rename.nodes() if dag_to_rename.out_degree(node) == 0]   
    if len(mapping_source) != len(exit_points):
        print("mapping_source: ", mapping_source)
        print("exit_points: ", exit_points)
        raise ValueError("The number of source mappings does not match the number of exit points.")   
    mapping = dict(zip(exit_points, mapping_source))    

    dag_copy = nx.relabel_nodes(dag_to_rename, mapping, copy=True)
    
    return dag_copy
    
def substitute_subgraph(G, subgraph, replacement_graph, draw_relabeling = False):

    G_copy = copy.deepcopy(G)
    
    replacement_graph_copy = copy.deepcopy(replacement_graph)
    

    has_output_type = any(subgraph.nodes[node].get('type') == 'output' for node in subgraph.nodes)

    if not has_output_type:

        nodes_to_remove = [node for node in replacement_graph_copy.nodes if replacement_graph_copy.nodes[node].get('type') == 'output']
        for node in nodes_to_remove:
            replacement_graph_copy.remove_node(node)
    
    if (draw_relabeling):
        visualize_graph_rewriting(replacement_graph_copy, title="Replacement graph before relabeling")
    

    subgraph_input_nodes = sorted([node for node in subgraph.nodes() if subgraph.in_degree(node) == 0])
    subgraph_output_nodes = sorted([node for node in subgraph.nodes() if subgraph.out_degree(node) == 0])
    
    replacement_graph_input_nodes = sorted([node for node in replacement_graph_copy.nodes() if replacement_graph_copy.in_degree(node) == 0])
    replacement_graph_output_nodes = sorted([node for node in replacement_graph_copy.nodes() if replacement_graph_copy.out_degree(node) == 0])
    

    mapping_source = subgraph_input_nodes
    mapping_target = replacement_graph_input_nodes
    replacement_graph_relabeled_input_nodes = rename_nodes_by_mapping_input_nodes(replacement_graph_copy, mapping_source, mapping_target)
    
    if (draw_relabeling):
        visualize_graph_rewriting(replacement_graph_relabeled_input_nodes, title="Replacement graph after entry point relabeling")
    

    mapping_source = subgraph_output_nodes

    replacement_graph_relabeled_input_output_nodes = rename_nodes_by_mapping_exit_points(replacement_graph_relabeled_input_nodes, mapping_source)

    if (draw_relabeling):    
        visualize_graph_rewriting(replacement_graph_relabeled_input_output_nodes, title="Replacement graph after entry and exit point relabeling")


    cone = copy.deepcopy(subgraph)
    cone.remove_nodes_from(subgraph_input_nodes)
    cone.remove_nodes_from(subgraph_output_nodes)

    for cut_node in subgraph_input_nodes:
        for subgraph_output_node in subgraph_output_nodes:
            if G_copy.has_edge(cut_node, subgraph_output_node):  
                G_copy.remove_edge(cut_node, subgraph_output_node)


    for node in replacement_graph_relabeled_input_nodes:
        if node in replacement_graph_relabeled_input_output_nodes.nodes:
            if 'type' in replacement_graph_relabeled_input_output_nodes.nodes[node]:
                del replacement_graph_relabeled_input_output_nodes.nodes[node]['type']
    
    G_copy = nx.compose(G_copy, replacement_graph_relabeled_input_output_nodes)

    G_copy.remove_nodes_from(cone.nodes())
    
    nodes_with_star = [node for node in G_copy.nodes() if '*' in str(node)]
                
    max_id = max([node for node in G_copy.nodes() if isinstance(node, int)], default=0)
    new_ids = iter(range(max_id + 1, max_id + 1 + len(nodes_with_star)))
    
    star_to_int_mapping = {old_id: next(new_ids) for old_id in nodes_with_star}
    
    G_copy = nx.relabel_nodes(G_copy, star_to_int_mapping, copy=False) 
            
    return G_copy


def visualize_graph_rewriting(G, highlight_nodes=None, highlight_color='red', title="Graph"):
    plt.figure(figsize=(3, 3))  
    pos = nx.spring_layout(G)
    
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=200, edge_color='gray')  # Further reduced node_size to 200
    
    if highlight_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=highlight_nodes, node_color=highlight_color, node_size=200)  # Reduced node_size to 200
    
    plt.title(title)
    plt.show()


def check_implicit_OR_existence(G):

    G_copy = copy.deepcopy(G)
    
    nodes_to_remove = [node for node in G_copy.nodes if G_copy.nodes[node].get('type') == 'output']
    
    G_copy.remove_nodes_from(nodes_to_remove)    
    
    output_nodes = [node for node in G_copy.nodes() if G_copy.out_degree(node) == 0]
    
    for output_node in output_nodes:
        if G_copy.in_degree(output_node) != 1:
            return False  
        
        predecessor = next(G_copy.predecessors(output_node))
        
        if G_copy.in_degree(predecessor) != 2:
            return False  # Condition 2 is violated

    return True

def add_implicit_OR_to_dag_v2(G, output_node, cut, cone):

    G_copy = copy.deepcopy(G)
    
    for cut_node in cut:
        if G_copy.has_edge(cut_node, output_node):
            G_copy.remove_edge(cut_node, output_node)
    
    for node in cone:
        if node in G_copy.nodes():
            G_copy.remove_node(node)
    
    for cut_node in cut:
        G_copy.add_edge(cut_node, output_node)
    
    return G_copy


def check_implicit_OR_existence_v2(G, output_node, size_input_to_OR_gate):
    
    if size_input_to_OR_gate > 3:
        raise ValueError("Input size larger than 3 currently not supported")
    if size_input_to_OR_gate < 2:
        raise ValueError("Input size smaller than 2 is not allowed")

    G_copy = copy.deepcopy(G)
    results = {}

    feasible_cuts = find_feasible_cuts(G_copy, output_node, size_input_to_OR_gate, filter_redundant=True)
    
    feasible_cuts_of_size_size_input_to_OR_gate = [cut for cut in feasible_cuts if len(cut) == size_input_to_OR_gate]
    
    if not feasible_cuts_of_size_size_input_to_OR_gate:
        return {"None": {"is_there_an_implicit_OR": False, "number_of_nodes_available_for_removal": 0, "cut": [], "cone": []}}

    for cut_index, cut in enumerate(feasible_cuts_of_size_size_input_to_OR_gate):
        subgraph = generate_subgraph(G_copy, output_node, cut, draw=False)
        cone = set(subgraph.nodes()) - set(cut) - {output_node}
        truth_table = calculate_truth_table(subgraph)
        binary_str = ''.join(str(output[0]) for inputs, output in sorted(truth_table.items()))
        truth_table_int = int(binary_str, 2)

        key_name = f"implicit_OR_{cut_index}"
        if (size_input_to_OR_gate == 2 and truth_table_int == 7) or (size_input_to_OR_gate == 3 and truth_table_int == 127):
            number_of_nodes_available_for_removal = len(subgraph.nodes()) - len(cut) - 1
            results[key_name] = {
                "is_there_an_implicit_OR": True,
                "number_of_nodes_available_for_removal": number_of_nodes_available_for_removal,
                "cut": list(cut),
                "cone": list(cone)
            }
        else:
            results[key_name] = {
                "is_there_an_implicit_OR": False,
                "number_of_nodes_available_for_removal": 0,
                "cut": list(cut),
                "cone": list(cone)
            }

    results = {k: v for k, v in results.items() if v["is_there_an_implicit_OR"]}

    return results if results else {"None": {"is_there_an_implicit_OR": False, "number_of_nodes_available_for_removal": 0, "cut": [], "cone": []}}

def check_implicit_OR_existence_v3(G, output_node, size_input_to_OR_gate):   

    if size_input_to_OR_gate > 3:
        raise ValueError("Input size larger than 3 currently not supported")
    if size_input_to_OR_gate < 2:
        raise ValueError("Input size smaller than 2 is not allowed")

    G_copy = copy.deepcopy(G)
    results = {}    

    feasible_cuts = exhaustive_cut_enumeration_dag(G_copy, size_input_to_OR_gate, output_node, filter_redundant=True)
    feasible_cuts_of_size_n = [cut for cut in feasible_cuts if len(cut) == size_input_to_OR_gate]
    feasible_cuts_of_size_n_fof = [cut for cut in feasible_cuts_of_size_n if is_fanout_free_standalone(G_copy, output_node, cut) == True]    
    feasible_cuts_of_size_input_to_OR_gate = feasible_cuts_of_size_n_fof
    
    if not feasible_cuts_of_size_input_to_OR_gate:
        return {"None": {"is_there_an_implicit_OR": False, "number_of_nodes_available_for_removal": 0, "cut": [], "cone": []}}

    for cut_index, cut in enumerate(feasible_cuts_of_size_input_to_OR_gate):
        subgraph = generate_subgraph(G_copy, output_node, cut, draw=False)        

        if len([n for n in subgraph if subgraph.in_degree(n) == 0]) != len(cut):
            continue
        
        cone = set(subgraph.nodes()) - set(cut) - {output_node}
        truth_table = calculate_truth_table(subgraph)
        binary_str = ''.join(str(output[0]) for inputs, output in sorted(truth_table.items()))
        truth_table_int = int(binary_str, 2)

        key_name = f"implicit_OR_{cut_index}"
        if (size_input_to_OR_gate == 2 and truth_table_int == 7) or (size_input_to_OR_gate == 3 and truth_table_int == 127):
            number_of_nodes_available_for_removal = len(subgraph.nodes()) - len(cut) - 1
            results[key_name] = {
                "is_there_an_implicit_OR": True,
                "number_of_nodes_available_for_removal": number_of_nodes_available_for_removal,
                "cut": list(cut),
                "cone": list(cone)
            }
        else:
            results[key_name] = {
                "is_there_an_implicit_OR": False,
                "number_of_nodes_available_for_removal": 0,
                "cut": list(cut),
                "cone": list(cone)
            }

    results = {k: v for k, v in results.items() if v["is_there_an_implicit_OR"]}

    return results if results else {"None": {"is_there_an_implicit_OR": False, "number_of_nodes_available_for_removal": 0, "cut": [], "cone": []}}


def delete_files_in_folder(folder_path):
    if not os.path.exists(folder_path):
        print(f"The folder {folder_path} does not exist.")
        return

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")

def assign_random_repressors(adj_matrix, df, gate_max_incoming_signals_df):

    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)  

    disconnected_nodes = [node for node in G.nodes() if G.in_degree(node) == 0 and G.out_degree(node) == 0]
    G.remove_nodes_from(disconnected_nodes)   

    input_nodes = [node for node in G.nodes() if G.in_degree(node) == 0]
    output_nodes = [node for node in G.nodes() if G.out_degree(node) == 0]    

    non_io_nodes = [node for node in G.nodes() if node not in input_nodes and node not in output_nodes]

    non_io_nodes.sort()    

    node_representation_indices = []    

    available_repressors = df.copy()

    available_repressors = available_repressors.merge(gate_max_incoming_signals_df, left_index=True, right_index=True)    

    for node in non_io_nodes:
        incoming_edges = G.in_degree(node)        

        valid_repressors = available_repressors[available_repressors['gate_max_incoming_signals'] >= incoming_edges]        

        assigned_repressors = [G.nodes[n]['Repressor'] for n in G.nodes() if 'Repressor' in G.nodes[n]]
        valid_repressors = valid_repressors[~valid_repressors['Repressor'].isin(assigned_repressors)]
        
        if valid_repressors.empty:
            raise ValueError(f"No valid repressors available for node {node} with {incoming_edges} incoming edges.")       

        selected_repressor = valid_repressors.sample(n=1)
        rep_index = selected_repressor.index[0]        

        for col in df.columns:
            G.nodes[node][col] = df.loc[rep_index, col]        

        node_representation_indices.append(rep_index)        

        available_repressors = available_repressors[available_repressors['Repressor'] != df.loc[rep_index, 'Repressor']]    

    for node in input_nodes:
        G.nodes[node]['type'] = 'input'
    for node in output_nodes:
        G.nodes[node]['type'] = 'output'
    
    return G, node_representation_indices


def validate_graph_incoming_signals(G, cello_v1_hill_function_parameters, gate_max_incoming_signals_df):

    for node, attributes in G.nodes(data=True):

        if attributes.get("type") in {"input", "output"}:
            continue

        incoming_signals = G.in_degree(node)

        repressor = attributes.get('Repressor')
        rbs = attributes.get('RBS')

        if repressor is None or rbs is None:
            raise ValueError(f"Node {node} is missing 'Repressor' or 'RBS' attribute.")

        matching_rows = cello_v1_hill_function_parameters[
            (cello_v1_hill_function_parameters['Repressor'] == repressor) &
            (cello_v1_hill_function_parameters['RBS'] == rbs)
        ]

        if matching_rows.empty:
            raise ValueError(f"No entry found in cello_v1_hill_function_parameters for Repressor '{repressor}' and RBS '{rbs}'.")

        gate_index = matching_rows.index[0]


        if gate_index not in gate_max_incoming_signals_df.index:
            raise ValueError(f"Gate index '{gate_index}' not found in gate_max_incoming_signals_df.")

        max_incoming_signals = gate_max_incoming_signals_df.loc[gate_index, 'gate_max_incoming_signals']


        if incoming_signals > max_incoming_signals:

            return False 

    return True  


def exhaustive_cut_enumeration_dag(G, k, target_node=None, filter_redundant=False):
    import networkx as nx
    from itertools import product
    nx.algorithms.dag.topological_sort(G)
    topo_order = list(nx.topological_sort(G))
    memo = {}

    for node in topo_order:
        preds = list(G.predecessors(node))

        if not preds:
            memo[node] = [frozenset([node])]
            continue

        pred_cut_lists = [memo[p] for p in preds]
        combined_cuts = set()
        for combo in product(*pred_cut_lists):
            union_set = set()
            for cset in combo:
                union_set.update(cset)
            if len(union_set) <= k:
                combined_cuts.add(frozenset(union_set))

        combined_cuts.add(frozenset([node]))
        memo[node] = list(combined_cuts)

    memo_tuples = {}
    for node, cuts_list in memo.items():
        tuple_list = [tuple(sorted(cut_set)) for cut_set in cuts_list]
        tuple_list.sort()
        memo_tuples[node] = tuple_list

    def remove_supersets(list_of_tuples):
        sets_list = [set(t) for t in list_of_tuples]
        sets_sorted = sorted(sets_list, key=len)
        kept = []
        for s in sets_sorted:
            if any(ks.issubset(s) for ks in kept):
                continue
            else:
                kept.append(s)

        final_cuts = [tuple(sorted(s)) for s in kept]
        final_cuts.sort()
        return final_cuts

    if target_node is not None:
        result = memo_tuples.get(target_node, [])
        if filter_redundant:
            result = remove_supersets(result)
        result = [cut for cut in result if cut != (target_node,)]
        return result

    if filter_redundant:
        filtered_dict = {}
        for node, cuts_for_node in memo_tuples.items():
            filtered_dict[node] = remove_supersets(cuts_for_node)
        return filtered_dict
    else:
        return memo_tuples

def is_fanout_free_standalone(G, target_node, cut):
    ancestors_of_target = nx.ancestors(G, target_node)
    descendants_of_cut = set()
    for node in cut:
        descendants_of_cut.update(nx.descendants(G, node))        
    cone = ancestors_of_target.intersection(descendants_of_cut)
    fanout_free = True
    for node in cone:
        for successor in G.successors(node):
            if successor not in cone and successor != target_node:
                fanout_free = False
                return fanout_free 
    return fanout_free


def energy_score(G: nx.DiGraph, implicit_or_fn,*,fanin_size: int = 2) -> Tuple[int, Dict[str, Any]]:
    if G.number_of_nodes() == 0:
        raise ValueError("Graph must contain at least one node")

    output_nodes = [n for n in G.nodes() if G.out_degree(n) == 0]
    if not output_nodes:
        raise ValueError("Graph has no sink/output nodes")

    input_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]

    max_removal = 0
    best_key = None
    implicit_or_results = implicit_or_fn(G, output_nodes[0], fanin_size)

    for key, val in implicit_or_results.items():
        if val.get("is_there_an_implicit_OR", False) and val.get("number_of_nodes_available_for_removal", 0) > max_removal:
            max_removal = val["number_of_nodes_available_for_removal"]
            best_key = key

    energy = G.number_of_nodes() - len(input_nodes) - len(output_nodes) - max_removal

    details = dict(
        num_nodes=G.number_of_nodes(),
        num_inputs=len(input_nodes),
        num_outputs=len(output_nodes),
        max_removal=max_removal,
        best_pattern_key=best_key,
    )
    return energy, details

def energy_score_general(G):
    if G.number_of_nodes() == 0:
        raise ValueError("Graph must contain at least one node")

    output_nodes = [n for n in G.nodes() if G.out_degree(n) == 0]
    if not output_nodes:
        raise ValueError("Graph has no sink/output nodes")

    input_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]

    energy = G.number_of_nodes() - len(input_nodes) - len(output_nodes)

    details = dict(
        num_nodes=G.number_of_nodes(),
        num_inputs=len(input_nodes),
        num_outputs=len(output_nodes)
    )
    return energy, details


def plot_circuit_layered(
    G,
    outdir="circuit_plot",
    name="circuit",
    fmt="svg",               
    rankdir="LR",            
    show_in_notebook=False,  
    notebook_width=None,     
    use_graphviz=True,       
    compact=False,           
    gv_size=None,            
    gv_dpi=None,             
    gv_margin="0.15",        
    gv_pad="0.15",           
    mpl_scale=1.0,           
    save = True,
    input_names=None,
):

    if not isinstance(G, nx.DiGraph):
        raise ValueError("G must be a networkx.DiGraph")
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("G must be a DAG")

    def _infer_io_local(G):
        ins  = [n for n in G.nodes if G.in_degree(n)  == 0]
        outs = [n for n in G.nodes if G.out_degree(n) == 0]
        try:
            ins  = sorted(ins);  outs = sorted(outs)
        except TypeError:
            ins  = sorted(ins, key=str);  outs = sorted(outs, key=str)
        if not ins:  raise ValueError("No inputs (in_degree==0) found.")
        if not outs: raise ValueError("No outputs (out_degree==0) found.")
        return ins, outs

    def _label_for(n):
        indeg, outdeg = G.in_degree(n), G.out_degree(n)
        t = str(G.nodes[n].get("type", "")).lower()
        if indeg == 0 or t == "input":
            return "INPUT"
        if outdeg == 0 or t == "output":
            if indeg == 1: return "OUTPUT"
            if indeg == 2: return "OR/OUTPUT"
            return "OUT"
        if indeg == 1: return "NOT"
        if indeg == 2: return "NOR"
        return ""

    def _det_sorted(iterable):
        try:    return sorted(iterable)
        except: return sorted(iterable, key=str)

    ins, outs = _infer_io_local(G)
    for i in ins:
        if G.nodes[i].get("type") is None: G.nodes[i]["type"] = "input"
    for o in outs:
        if G.nodes[o].get("type") is None: G.nodes[o]["type"] = "output"

    if use_graphviz:
        try:
            import graphviz
            have_dot = shutil.which("dot") is not None
        except Exception:
            have_dot = False

        if have_dot:
            dist = {}
            for n in nx.topological_sort(G):
                preds = list(G.predecessors(n))
                dist[n] = 0 if not preds else 1 + max(dist[p] for p in preds)

            g = graphviz.Digraph(name, format=fmt)
            nodesep = "0.35" if compact else "0.5"
            ranksep = "0.55" if compact else "0.8"
            fontsize = "9" if compact else "10"

            g.attr(
                rankdir=rankdir, splines="polyline", concentrate="True",
                nodesep=nodesep, ranksep=ranksep, fontname="Helvetica",
                fontsize=fontsize, margin=str(gv_margin), pad=str(gv_pad),
                labelloc="t"
            )
            if gv_dpi:  g.attr(dpi=str(gv_dpi))
            if gv_size and not show_in_notebook:
                g.attr(size=str(gv_size))  # avoid when inline to prevent clipping

            g.node_attr.update(
                shape="box", style="rounded,filled", color="#585858",
                fontname="Helvetica", fontsize=fontsize, penwidth="1",
                margin="0.03,0.02" if compact else "0.06,0.04"
            )
            
            g.edge_attr.update(arrowsize="0.75", penwidth="2", color="#585858")

            for n in _det_sorted(G.nodes()):
                t = str(G.nodes[n].get("type", "")).lower()
                label_role = _label_for(n)

                main = (
                    f"{n} ({input_names[n]})"
                    if label_role == "INPUT" and input_names and n in input_names
                    else str(n)
                )

                sub  = ("\\n" + label_role) if label_role else ""
                fill = "#f2fef2" if t == "input" else ("#fcffe5" if t == "output" else "#c1e6fb")
                g.node(str(n), label=f"{main}{sub}", fillcolor=fill)           

            by_level = {}
            for n, d in dist.items():
                by_level.setdefault(d, []).append(n)
            for level in sorted(by_level.keys()):
                with g.subgraph() as s:
                    s.attr(rank="same")
                    for n in _det_sorted(by_level[level]):
                        s.node(str(n))

            for u, v in G.edges():
                g.edge(str(u), str(v), tailport="e", headport="w")

            outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
            outfile = str((outdir / name).resolve())
            
            if show_in_notebook:
                try:
                    from IPython.display import display, SVG, Image, HTML
                    if fmt.lower() == "svg":
                        svg_bytes = g.pipe(format="svg")
                        if notebook_width:
                            svg_text = svg_bytes.decode("utf-8", "ignore")
                            svg_text = re.sub(
                                r"<svg",
                                f'<svg style="max-width:{int(notebook_width)}px;width:{int(notebook_width)}px;height:auto;"',
                                svg_text, count=1
                            )
                            display(HTML(svg_text))
                        else:
                            display(SVG(svg_bytes))
                    elif fmt.lower() == "png":
                        png_bytes = g.pipe(format="png")
                        display(Image(png_bytes, width=int(notebook_width) if notebook_width else None))
                except Exception:
                    pass
            if save:
                path = g.render(outfile, cleanup=True)
                return Path(path)
            else:
                path = None
                return None   
    
def plot_circuit_with_parts_layered(
    G,
    outdir="circuit_plot",
    name="circuit",
    fmt="svg",               
    rankdir="LR",            
    show_in_notebook=False,  
    notebook_width=None,     
    use_graphviz=True,       
    compact=False,           
    gv_size=None,            
    gv_dpi=None,             
    gv_margin="0.15",        
    gv_pad="0.15",           
    mpl_scale=1.0,           
    save=True,
    seed=42,
    color_mapping=None,       
    input_names=None
):

    if not isinstance(G, nx.DiGraph):
        raise ValueError("G must be a networkx.DiGraph")
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("G must be a DAG")

    if color_mapping is None:
        color_mapping  = {
            "AmeR":  "#76c6c7",
            "AmtR":  "#80c582",
            "BetI":  "#cee3f4",
            "Bm3R1": "#f59390", 
            "BM3R1": "#f59390",
            "HlyIIR":"#f8e3ae",
            "IcaRA": "#cce1b9",
            "LitR":  "#f1bd69",
            "LmrA":  "#7ebde4", 
            "LmRA": "#7ebde4",
            "PhlF":  "#e5a06c",
            "PsrA":  "#c6a5cc",
            "QacR":  "#f06069",
            "SrpR":  "#3582c0",
            "YFP":   "#f3d04f",
        }

    input_nodes  = [n for n in G.nodes() if G.in_degree(n)  == 0]
    output_nodes = [n for n in G.nodes() if G.out_degree(n) == 0]

    for i in input_nodes:
        if G.nodes[i].get("type") is None:
            G.nodes[i]["type"] = "input"
    for o in output_nodes:
        if G.nodes[o].get("type") is None:
            G.nodes[o]["type"] = "output"

    labels, border_colors, fill_colors = {}, {}, {}
    for node, data in G.nodes(data=True):
        indeg, outdeg = G.in_degree(node), G.out_degree(node)
        t = str(G.nodes[node].get("type", "")).lower()

        if indeg == 0 or t == "input":
            if input_names and node in input_names:
                labels[node] = f"{node} ({input_names[node]})\nINPUT"
            else:
                labels[node] = f"{node}\nINPUT"
            border_colors[node] = "#585858"
            fill_colors[node]   = "#f2fef2"

        elif outdeg == 0 or t == "output":
            role = "OUTPUT" if indeg == 1 else ("OR/OUTPUT" if indeg == 2 else "OUT")
            labels[node] = f"{node}\n{role}"
            border_colors[node] = "#585858"
            fill_colors[node]   = "#fcffe5"   

        elif 'Repressor' in data and 'RBS' in data:
            rep = data['Repressor']; rbs = data['RBS']
            labels[node] = f"{rep}\n{rbs}"
            c = color_mapping.get(rep, "#666666")
            border_colors[node] = "#666666"
            try:
                r = int(c[1:3],16); g = int(c[3:5],16); b = int(c[5:7],16)
                factor = 0.82 
                rf = int(r + (255 - r) * factor)
                gf = int(g + (255 - g) * factor)
                bf = int(b + (255 - b) * factor)
                fill_colors[node] = f"#{rf:02x}{gf:02x}{bf:02x}"
            except Exception:
                fill_colors[node] = "#ffffff"

        # Fallback
        else:
            labels[node] = "N/A"
            border_colors[node] = "#585858"
            fill_colors[node]   = "#c1e6fb"  

    have_dot = False
    if use_graphviz:
        try:
            import graphviz  
            have_dot = shutil.which("dot") is not None
        except Exception:
            have_dot = False

    if use_graphviz and have_dot:
        import graphviz

        dist = {}
        for n in nx.topological_sort(G):
            preds = list(G.predecessors(n))
            dist[n] = 0 if not preds else 1 + max(dist[p] for p in preds)

        g = graphviz.Digraph(name, format=fmt)

        nodesep = "0.35" if compact else "0.5"
        ranksep = "0.55" if compact else "0.8"
        fontsize = "9" if compact else "10"

        g.attr(
            rankdir=rankdir, splines="polyline", concentrate="True",
            nodesep=nodesep, ranksep=ranksep, fontname="Helvetica",
            fontsize=fontsize, margin=str(gv_margin), pad=str(gv_pad),
            labelloc="t"
        )
        if gv_dpi:
            g.attr(dpi=str(gv_dpi))
        if gv_size and not show_in_notebook:
            g.attr(size=str(gv_size))

        g.node_attr.update(
            shape="box", style="rounded,filled",
            fontname="Helvetica", fontsize=fontsize,
            penwidth="1", color="#585858", fillcolor="white",
            margin="0.03,0.02" if compact else "0.06,0.04",
        )
        g.edge_attr.update(arrowsize="0.75", penwidth="2", color="#585858")

        def _det_sorted(iterable):
            try:    return sorted(iterable)
            except: return sorted(iterable, key=str)

        for n in _det_sorted(G.nodes()):
            gv_label = str(labels.get(n, str(n))).replace("\n", "\\n")
            g.node(
                str(n),
                label=gv_label,
                color=str(border_colors.get(n, "#585858")),
                fillcolor=str(fill_colors.get(n, "white")),
            )

        by_level = {}
        for n, d in dist.items():
            by_level.setdefault(d, []).append(n)
        for level in sorted(by_level.keys()):
            with g.subgraph() as s:
                s.attr(rank="same")
                for n in _det_sorted(by_level[level]):
                    s.node(str(n))
        for u, v in G.edges():
            g.edge(str(u), str(v), tailport="e", headport="w")

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        outfile = str((outdir / name).resolve())

        if show_in_notebook:
            try:
                from IPython.display import display, SVG, Image, HTML
                if fmt.lower() == "svg":
                    svg_bytes = g.pipe(format="svg")
                    if notebook_width:
                        svg_text = svg_bytes.decode("utf-8", "ignore")
                        svg_text = re.sub(
                            r"<svg",
                            f'<svg style="max-width:{int(notebook_width)}px;width:{int(notebook_width)}px;height:auto;"',
                            svg_text, count=1
                        )
                        display(HTML(svg_text))
                    else:
                        display(SVG(svg_bytes))
                elif fmt.lower() == "png":
                    png_bytes = g.pipe(format="png")
                    display(Image(png_bytes, width=int(notebook_width) if notebook_width else None))
            except Exception:
                pass

        if save:
            path = g.render(outfile, cleanup=True)
            return Path(path)
        else:
            return None
        
def meets_criteria(perm):
    group1 = {3, 4, 5}
    group2 = {10, 11, 12}
    group3 = {14, 15}
    group4 = {16, 17, 18, 19}

    group1_count = sum(1 for x in perm if x in group1)
    group2_count = sum(1 for x in perm if x in group2)
    group3_count = sum(1 for x in perm if x in group3)
    group4_count = sum(1 for x in perm if x in group4)

    return (group1_count <= 1 and
            group2_count <= 1 and
            group3_count <= 1 and
            group4_count <= 1)

def generate_and_filter_permutations(elements, r):
    total_count = math.perm(len(elements), r)  
    valid_permutations = []    
    perm_iterator = itertools.permutations(elements, r)      
    with tqdm(total=total_count, desc="Processing permutations") as pbar:
        for perm in perm_iterator:
            if meets_criteria(perm):
                valid_permutations.append(perm)
            pbar.update(1)    
    return valid_permutations

def meets_criteria_v2(perm, groups, max_per_group: int = 1):
    for group in groups:
        if sum(x in group for x in perm) > max_per_group:
            return False
    return True

def generate_and_filter_permutations_v2(
    elements, r, groups, max_per_group: int = 1
):
    total_count = math.perm(len(elements), r)
    valid_permutations = []
    with tqdm(total=total_count, desc="Processing permutations") as pbar:
        for perm in itertools.permutations(elements, r):
            if meets_criteria_v2(perm, groups, max_per_group):
                valid_permutations.append(perm)
            pbar.update(1)
    return valid_permutations

def count_valid_permutations_v2(elements, r, groups, max_per_group: int = 1):
    """Exact count of valid r-permutations of `elements` under the same
    max_per_group group constraint as meets_criteria_v2, without enumerating
    them. Used to size the gate_count>=7 sampling cap relative to a smaller
    gate_count's (e.g. 6) exact, already-enumerated population, so the cap
    scales with library size instead of being a fixed constant."""
    if max_per_group != 1:
        raise NotImplementedError("count_valid_permutations_v2 only supports max_per_group=1")

    n = len(elements)
    group_sizes = [len(g) for g in groups]
    n_singletons = n - sum(group_sizes)

    def _mul(poly, factor):
        new = [0] * (len(poly) + len(factor) - 1)
        for i, a in enumerate(poly):
            if a == 0:
                continue
            for j, b in enumerate(factor):
                new[i + j] += a * b
        return new[: r + 1] if len(new) > r + 1 else new

    poly = [1]
    for _ in range(n_singletons):
        poly = _mul(poly, [1, 1])
    for g in group_sizes:
        poly = _mul(poly, [1, g])

    if r >= len(poly):
        return 0
    return poly[r] * math.factorial(r)


def sample_valid_permutations(
    elements,
    r,
    groups,
    max_per_group = 1,
    n_samples = 10_000,
    max_tries = None,
    rng: random.Random = None,
):
    if rng is None:
        rng = random
    if max_tries is None:
        max_tries = 20 * n_samples  

    valid_samples = []
    tries = 0

    with tqdm(total=n_samples, desc="Sampling valid permutations") as pbar:
        while len(valid_samples) < n_samples and tries < max_tries:
            perm = tuple(rng.sample(elements, r))
            tries += 1

            if meets_criteria_v2(perm, groups, max_per_group):
                valid_samples.append(perm)
                pbar.update(1)

    if len(valid_samples) < n_samples:
        print(f"Warning: only found {len(valid_samples)} valid permutations after {tries} attempts (requested {n_samples}).")
    acceptance_rate = len(valid_samples) / max(tries, 1)
    print(f"Acceptance rate: {acceptance_rate:.4f}")
    return valid_samples

def save_valid_permutations(valid_permutations, file_path):
    # This cache file is keyed only by (gate_count, library), not by circuit --
    # every circuit that shares a gate_count+library writes to the same path.
    # With many circuits per gate_count run concurrently (as intended for the
    # multi-topology sweep), multiple jobs can race to write it at once. A
    # direct to_hdf(file_path, ...) write is not atomic: a reader (or another
    # writer) can observe a truncated/corrupted file mid-write, which is
    # exactly what happened for 0x2B (HDF5ExtError: truncated file) racing
    # against 0x2C for the same tetr7/gate_count=5 cache file. Fix: write to a
    # unique temp file in the same directory, then os.rename() into place --
    # rename is atomic on the same filesystem (POSIX), so any reader only
    # ever sees either no file yet or one fully-written complete file, never
    # a partial one.
    file_path = Path(file_path)
    tmp_path = file_path.with_name(f"{file_path.stem}.tmp{os.getpid()}{file_path.suffix}")
    df_valid_permutations = pd.DataFrame(valid_permutations)
    df_valid_permutations.to_hdf(tmp_path, key='df', mode='w', complevel=5, complib='blosc')
    os.replace(tmp_path, file_path)
    print(f"Valid permutations saved to '{file_path}'")

def load_valid_permutations(file_path):
    try:
        df_valid_permutations = pd.read_hdf(file_path, key='df')
    except Exception as e:
        # A pre-existing file from before the atomic-write fix (or any other
        # corruption) should be treated as a cache miss, not a hard crash --
        # the caller can regenerate it. Surface a clear message either way.
        raise OSError(
            f"Failed to read cached valid-permutations file '{file_path}' "
            f"(possibly corrupted/truncated from a concurrent-write race on "
            f"an older version of this cache): {e}"
        ) from e
    valid_permutations = [tuple(row) for row in df_valid_permutations.to_numpy()]
    return valid_permutations

def load_graph_pickle(filename):
    with open(filename, 'rb') as f:
        graph_list = pickle.load(f)    
    num_nodes, edges, node_attrs = graph_list    
    G = nx.DiGraph()    
    for node, attr in node_attrs.items():
        if attr is not None:
            G.add_node(node, type=attr)
        else:
            G.add_node(node)    
    G.add_edges_from(edges)    
    return G

def load_input_data(path):
    with open(path, "r") as f:
        cfg = json.load(f)
    inputs = cfg.get("inputs", {})
    ranges = {int(k): (float(v["low"]), float(v["high"])) for k, v in inputs.items()}
    names_cfg = cfg.get("names", {})
    names = {int(k): str(v) for k, v in names_cfg.items()}
    for i in ranges:
        names.setdefault(i, str(i))
    order_cfg = cfg.get("order")
    if order_cfg is None:
        idxs = sorted(ranges)
    else:
        name_to_idx = {v: k for k, v in names.items()}
        idxs = []
        for x in order_cfg:
            if isinstance(x, int) or (isinstance(x, str) and x.isdigit()):
                idxs.append(int(x))
            else:
                idxs.append(name_to_idx[x])
    levels = [[ranges[i][0], ranges[i][1]] for i in idxs]
    table = [{i: v for i, v in zip(idxs, combo)} for combo in product(*levels)]
    return table, names, idxs, [names[i] for i in idxs]

def binary_truth_table(n):
    idxs = list(range(n))
    return [{i: b for i, b in zip(idxs, combo)} for combo in product([0, 1], repeat=n)]

def pt_to_in(pt):
    return pt / 72

def script_path():
    try:
        return Path(__file__).resolve()
    except NameError:
        return Path(sys.argv[0]).resolve()