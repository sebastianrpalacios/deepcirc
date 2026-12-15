# DeepCirc

This is the repository of DeepCirc, a biological design framework that integrates artificial intelligence, high-performance computing (HPC), and synthetic biology to program living systems. 

----
## Table of Contents

- [Overview](#overview)
- [Use DeepCirc](#use-deepcirc)
  - [Use the Python code](#use-the-python-code)
  - [Use DeepCirc Studio](#use-deepcirc-studio)
    - [Connect the CPU runner](#connect-the-cpu-runner)
- [Repository structure](#repository-structure)
- [System requirements](#system-requirements)
  - [Hardware requirements](#hardware-requirements)
  - [Software requirements](#software-requirements)
  - [Dependencies](#dependencies)
- [Installation](#installation)
- [Running DeepCirc](#running-deepcirc)
  - [Designing from scratch with the RL agent](#canonical-configuration-for-learning-and-designing-from-scratch)
  - [Fine-tuning](#canonical-configuration-for-fine-tuning)
  - [Zero-shot](#canonical-configuration-for-zero-shot-design)
  - [Multi-processing registry parsing](#multi-processing-registry-parsing)
  - [Biological part assignments with neural networks](#canonical-configuration-for-neural-network-guided-assignment-of-biological-parts)
  - [Pre-training RL agent on multiple circuit functions](#canonical-configuration-for-pre-training-the-agent-on-multiple-circuit-functions)
  - [Launching on SLURM](#launching-on-slurm)
- [Band-pass Filter Circuit Design](#band-pass-filter-circuit-design)
- [Demos](#demos)
  - [Combinational Logic Demo](#combinational-logic-demo)
  - [Band-pass Demo](#band-pass-demo)
- [Interpretability](#interpretability)
- [Experimental Validation](#experimental-validation)

----
## Overview

Synthetic gene circuits enable the programming of biological systems with novel and customizable behaviors, a capability critical for addressing pressing challenges in medicine, energy, food, and the environment. Despite more than two decades of progress, gene circuit design remains complex, unpredictable, and resource-intensive, limiting our ability to reliably engineer biological function. Here, we introduce DeepCirc, a deep learning framework that reframes gene circuit design as a learnable problem. In DeepCirc, a designer specifies the desired circuit function, and deep neural networks automatically generate high-performing gene circuits that meet these specifications. The framework integrates deep reinforcement learning for circuit topology design with neural network models that learn the mapping from circuit composition to function, enabling the efficient *in silico* evaluation and physical realization of candidate designs. We experimentally validate a diverse set of DeepCirc-designed gene circuits in living cells, demonstrating that they function as intended and consistently outperform designs produced by existing methods. DeepCirc identifies diverse circuit topologies, solves previously unsolved design challenges, and substantially improves design efficiency and reliability. This work establishes a new paradigm for biological design and demonstrates how integrating artificial intelligence with synthetic biology can dramatically enhance our ability to program living systems.

----
## Use DeepCirc

### Use the Python code

See [Installation](#installation) and [Running DeepCirc](#running-deepcirc) to run DeepCirc using Python. The supercomputing workflow supports scripted runs, custom search settings, training topology policies from scratch, and fine-tuning existing policies.
### Use DeepCirc Studio

[DeepCirc Studio](https://deepcirc.onrender.com) is a version of DeepCirc with a graphical user interface. Choose an input profile and define the circuit function in your browser. Studio then uses DeepCirc's pretrained artificial intelligence agent to search for topologies and utilizes neural networks to assign biological parts.

#### Connect the CPU runner

1. **Set up the runner once.** Follow the [CPU runner setup guide](https://deepcirc.onrender.com/assets/local-runner.html). The setup has been verified on macOS and requires authorized access to the DeepCirc engine, model, and calibration files.
2. **Start the runner.** Open a terminal in the Studio checkout’s `website/` directory and run:

   ```sh
   npm run companion
   ```

3. **Connect Studio.** Keep the terminal open. In Studio, select **This computer · CPU**, paste the terminal’s **Connection code** into **Runner pairing code**, and click **Connect local runner**. If your browser asks for local-network access, allow it for the Studio site. Restarting the runner generates a new connection code.
4. **Generate candidates.** Set your circuit function and search preferences, then click **Generate candidates**. When the run finishes, explore the circuit diagrams, regulator assignments, simulated outputs, and growth scores. Select **Download run results** to save the results.

## Repository Structure 

```
.
├── dgd/               # Core DeepCirc components
│   ├── data/          # Data sources
│   ├── environments/  # RL environments
│   ├── models/        # RL agent neural network model 
│   ├── utils/         # Utilities and helper functions
├── libs/              # Additional dependencies
├── scripts/           # Launch scripts
└── README.md
```

----
## System Requirements

DeepCirc is designed to run in HPC environments with support for SLURM-based job scheduling and NVIDIA GPUs with CUDA support. HPC, parallel computing, and efficient algorithms in DeepCirc support its ability to perform effective learning and inference.

DeepCirc was developed and tested on MIT's SuperCloud infrastructure (TX-E1 supercomputer) and can be adapted to other SLURM-enabled HPC systems. All instructions and demonstrations have been executed and validated on this infrastructure.

### Hardware Requirements

- **GPUs:**  
  NVIDIA GPU with CUDA support. DeepCirc has been tested on NVIDIA Volta V100 GPUs.
- **CPUs:**  
  Runtime performance scales with core count. DeepCirc has been tested with 40 physical cores (80 virtual cores).  
- **Memory:**  
  ≥ 32 GB RAM recommended. Memory will depend on the number of parallel environments and design spaces. 
- **Storage:**  
  Sufficient disk space for experiment outputs, checkpoints, and logs.
  
### Software Requirements

- **Operating System:**  
  Linux (HPC environment). 
- **Scheduler:**  
  SLURM workload manager. 
- **Python:**  
  Python 3.9.16
- **Environment Management:**  
  Conda / Anaconda 
- **Accelerator Support:**  
  CUDA-enabled PyTorch installation compatible with the system CUDA version 

### Dependencies

- PyTorch Geometric 2.3.1
- PyTorch 2.0.0+cu117 
- NetworkX 3.1 
- Gymnasium 0.29.1
- Stable-Baselines3 2.3.2 
- sb3-contrib 2.3.0 
- NumPy 1.24.3 
- Pandas 2.0 
- scikit-learn 1.2.2
- SciPy 1.9.1 
- Graphviz 0.20.1
- TensorBoard 2.12.3
- Matplotlib 3.7.1
- ABC 1.01 (included with DeepCirc)
- AIGER 1.9.17 (included with DeepCirc)

DeepCirc has been tested with the dependencies above on Linux GridOS 24.04.2 (Ubuntu 24.04–based) and SLURM 23.02.7 in MIT's SuperCloud (TX-E1 supercomputer).

----
## Installation

Cloning and installing DeepCirc.

```
git clone https://github.com/sebastianrpalacios/DeepCirc
cd DeepCirc
pip install .
```

Typical clone and installation time is under 30 minutes.

----
## Running DeepCirc

Below are shell scripts illustrating the intended way to run DeepCirc using **SLURM**. This pattern is the recommended execution model.

### Canonical configuration for learning and designing from scratch

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --exclusive
#SBATCH --job-name=<job_name>

IDS=("<hex_id>")

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load <anaconda_module>

for ID in "${IDS[@]}"; do
    OUTPUT_FOLDER="<output_root_dir>/${ID}"
    mkdir -p "${OUTPUT_FOLDER}"

    (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python <path_to_design_circuits_main.py> \
        --n_envs <num_envs> \
        --learning_rate <learning_rate> \
        --max_steps <max_steps> \
        --n_steps <rollout_steps> \
        --n_epochs <num_epochs> \
        --batch_size <batch_size> \
        --output_folder_name "${OUTPUT_FOLDER}" \
        --total_timesteps <total_timesteps> \
        --use_registry \
        --store_every_new_graph \
        --registry_sampling \
        --initial_state_sampling_factor <sampling_factor> \
        --verilog_file "<path_to_verilog_files_dir>/${ID}.v"
    )
done
```

**Parameters**

- `<gpu_partition>`: Partition with GPU support.
- `<gpu_type>`: GPU type.
- `<num_gpus>`: Number of GPUs.
- `<num_cpus>`: Number of CPU cores.
- `<job_name>`: SLURM job name.
- `<anaconda_module>`: Module used to load the Python/Conda environment.
- `IDS=("<hex_id>")`: Hexadecimal identifier(s) of the target circuit function(s).
- `<output_root_dir>`: Root directory where experiment outputs are written.
- `<path_to_design_circuits_main.py>`: Path to `scripts/design_circuits_main.py`.
- `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: Threading controls.
- `<path_to_verilog_files_dir>`: Directory with HDL description(s). 

**CLI arguments**

- `--n_envs <num_envs>`:  Number of parallel environments.
- `--learning_rate <learning_rate>`: Learning rate.
- `--max_steps <max_steps>`: Maximum number of environment steps per episode.
- `--n_steps <rollout_steps>`: Number of steps collected per environment before each policy update.
- `--n_epochs <num_epochs>`: Number of epochs per update.
- `--batch_size <batch_size>`: Batch size used during learning.
- `--output_folder_name "${OUTPUT_FOLDER}"`: Directory where all files for this run are written.
- `--total_timesteps <total_timesteps>`: Total number of steps.
- `--initial_state_sampling_factor <sampling_factor>`: Controls initial states sampling from the shared registry at the start of each episode.
- `--verilog_file "<path_to_verilog_files_dir>/${ID}.v"`: HDL (verilog) `.v` file(s) in directory `<path_to_verilog_files_dir>` describing the target circuit function.
- `--registry_sampling`: Enables sampling from the shared registry.
- `--use_registry`: Enables the shared registry of solutions across parallel environments.
- `--store_every_new_graph`: Stores every newly discovered graph in the registry.

**Outputs**

- Location: `OUTPUT_FOLDER`
- `final_shared_registry.pkl`: Shared registry with circuit designs generated by DeepCirc.
- Logs, model, and all files produced during the run.

### Canonical configuration for fine-tuning 

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --exclusive
#SBATCH --job-name=<job_name>

IDS=("<hex_id>")

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load <anaconda_module>

for ID in "${IDS[@]}"; do
    OUTPUT_FOLDER="<output_root_dir>/${ID}"
    mkdir -p "${OUTPUT_FOLDER}"

    (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1
    python <path_to_design_circuits_main.py> \
        --n_envs <num_envs> \
        --learning_rate <learning_rate> \
        --max_steps <max_steps> \
        --n_steps <rollout_steps> \
        --n_epochs <num_epochs> \
        --batch_size <batch_size> \
        --output_folder_name "${OUTPUT_FOLDER}" \
        --total_timesteps <total_timesteps> \
        --use_registry \
        --store_every_new_graph \
        --registry_sampling \
        --initial_state_sampling_factor <sampling_factor> \
        --verilog_file "<path_to_verilog_files_dir>/${ID}.v" \
        --fine_tuning "<path_to_pretrained_agent>"
    )
done  
```

**Parameters**

- `<gpu_partition>`: Partition with GPU support.
- `<gpu_type>`: GPU type.
- `<num_gpus>`: Number of GPUs.
- `<num_cpus>`: Number of CPU cores.
- `<job_name>`: SLURM job name.
- `<anaconda_module>`: Module used to load the Python/Conda environment.
- `<hex_id>`: Hexadecimal identifier of the target circuit function.
- `<output_root_dir>`: Root directory where experiment outputs are written.
- `<path_to_design_circuits_main.py>`: Path to `scripts/design_circuits_main.py`.
- `<path_to_verilog_files_dir>`: Directory with HDL description(s). 
- `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: Threading controls.

**CLI arguments**

- `--n_envs <num_envs>`:  Number of parallel environments.
- `--learning_rate <learning_rate>`: Learning rate.
- `--max_steps <max_steps>`: Maximum number of environment steps per episode.
- `--n_steps <rollout_steps>`: Number of steps collected per environment before each policy update.
- `--n_epochs <num_epochs>`: Number of epochs per update.
- `--batch_size <batch_size>`: Batch size used during learning.
- `--output_folder_name "${OUTPUT_FOLDER}"`: Directory where all files for this run are written.
- `--total_timesteps <total_timesteps>`: Total number of steps.
- `--initial_state_sampling_factor <sampling_factor>`: Controls initial states sampling from the shared registry at the start of each episode.
- `--verilog_file "<path_to_verilog_files_dir>/${ID}.v"`: HDL (verilog) `.v` file(s) in directory `<path_to_verilog_files_dir>` defining the target circuit function.
- `--use_registry`: Enables the shared registry of solutions across parallel environments.
- `--registry_sampling`: Enables sampling from the shared registry.
- `--store_every_new_graph`: Stores every newly discovered graph in the registry.
- `--fine_tuning "<path_to_pretrained_agent>"`: Pretrained agent checkpoint used to initialize and fine-tune the policy.  

**Outputs**

- Location: `OUTPUT_FOLDER`
- `final_shared_registry.pkl`: Shared registry with circuit designs generated.
- Logs, model, and all files produced during the run.


### Canonical configuration for zero-shot design

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --exclusive
#SBATCH --job-name=<job_name>

IDS=("<hex_id>")

export OPENBLAS_NUM_THREADS=1 
export OMP_NUM_THREADS=1 

source /etc/profile
module load anaconda/2023a-pytorch
                 
for ID in "${IDS[@]}"; do

  OUTPUT_FOLDER="<output_root_dir>/${ID}"
  mkdir -p "${OUTPUT_FOLDER}"

  (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python <path_to_zero_shot_script>.py \
      --model_path "<path_to_trained_model>" \
      --verilog_file "<path_to_verilog_files_dir>/${ID}.v" \
      --output_folder_name "${OUTPUT_FOLDER}" \
      --episodes <num_episodes> \
      --initial_state_sampling_factor <sampling_factor> \
      --max_steps <max_steps> \
      --n_envs <num_envs>
  )
done
```

**Parameters**

- `<gpu_partition>`: Partition with GPU support.
- `<gpu_type>`: GPU type.
- `<num_gpus>`: Number of GPUs.
- `<num_cpus>`: Number of CPU cores.
- `<job_name>`: SLURM job name.
- `<hex_id>`: Hexadecimal identifier of the target circuit function.
- `<output_root_dir>`: Root directory where experiment outputs are written.
- `<path_to_zero_shot_script>`: Path to `scripts/zero_shot_mp_inference_with_registry_main.py`.
- `<path_to_trained_model>`: Path to the pretrained model.
- `<path_to_verilog_files_dir>`: Directory with HDL description(s). 
- `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: Threading controls.

**CLI arguments**

- `--model_path "<path_to_trained_model>"`: Path to pretrained RL agent.
- `--verilog_file "<path_to_verilog_files_dir>/${ID}.v"`: Path to HDL (verilog) `.v` file(s) in `<path_to_verilog_files_dir>` directory.
- `--output_folder_name "${OUTPUT_FOLDER}"`: Root directory containing run outputs.
- `--episodes <num_episodes>`: Number of episodes.
- `--initial_state_sampling_factor <sampling_factor>`: Initial state sampling factor for the shared registry.
- `--max_steps <max_steps>`: Maximum number of steps per episode.
- `--n_envs <num_envs>`: Number of parallel environments.

**Outputs**

- Location: `OUTPUT_FOLDER`
- `trained_masked/trained_final_shared_registry.pkl`: Shared registry storing the designs generated by DeepCirc.
- Logs and all files produced during the run.


###  Multi-processing registry parsing

After learning from scratch, fine-tuning, and zero-shot design, the shared registry across environments can be parsed to aggregate and extract the optimal circuit designs discovered during training and inference.

```
#!/bin/bash
#SBATCH --partition=<cpu_partition>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --job-name=<job_name>

IDS=("<hex_id>")

export OPENBLAS_NUM_THREADS=1 
export OMP_NUM_THREADS=1 

source /etc/profile
module load anaconda/2023a-pytorch
                 
for ID in "${IDS[@]}"; do

  OUTPUT_FOLDER="<output_root_dir>/${ID}"
  mkdir -p "${OUTPUT_FOLDER}"

  (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python <path_to_registry_parsing_script> \
      --hex_ID "${ID}" \
      --mode <mode> \
      --run_dir "${OUTPUT_FOLDER}"
  )
done
```

**Parameters**

- `<cpu_partition>`: Partition. No GPU required.
- `<num_cpus>`: Number of CPU cores.
- `<job_name>`: SLURM job name.
- `<hex_id>`: Hexadecimal identifier of the target circuit function.
- `<output_root_dir>`: Root directory where outputs will be written.
- `<path_to_registry_parsing_script>`: Path to the registry parsing script `scripts/shared_registry_parsing_HDL_main.py`.
- `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: Threading controls.

**CLI arguments**

- `--hex_ID "${ID}"`: Hexadecimal identifier of the target circuit function to parse.
- `--mode <mode>`: Mode that produced the registry being parsed (`scratch`, `fine-tune`, `zero-shot`).
- `--run_dir "${OUTPUT_FOLDER}"`: Path to the directory containing the shared registry.

**Outputs**

- Location: `OUTPUT_FOLDER/optimal_topologies/`: Directory containing the optimal circuit designs parsed from the shared registry.
- `optimal_topologies.pkl`: File containing the set of optimal circuit topologies designed by DeepCirc.
- `*.pdf`: Schematic visualizations of each optimal circuit topology designed.
- Visualizations, metrics, and logs produced during the run.


### Canonical configuration for neural network-guided assignment of biological parts

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --exclusive
#SBATCH --job-name=<job_name>

IDS=("<hex_id>")

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load <anaconda_module>

for ID in "${IDS[@]}"; do
    OUTPUT_FOLDER="<output_root_dir>/${ID}"
    mkdir -p "${OUTPUT_FOLDER}"

    (
    exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

    python "<path_to_script>" \
        --circuit_file_path "<path_to_optimal_topologies_dir>/optimal_topologies.pkl" \
        --circuit_name "${ID}" \
        --output_dir "${OUTPUT_FOLDER}" \
        --input_data_path "<path_to_input_data>" \
        --response_data_file_path "<path_to_response_data>" \
        --growth_data_file_path "<path_to_growth_data>" \
        --gate_max_incoming_signals_path "<path_to_part_constraints>" \
        --inputs_with_interference <input_indices> \
        --regulators_with_interference <regulator_names> \
        --interference_evaluation_excluded_node_types <excluded_node_types> \
        --compute_valid_permutations \
        --percentage <fraction_to_evaluate> \
        --permutation_indices <perm_indices> \
        --num_epochs_circuit_score_model <num_epochs_score_model> \
        --num_epochs_toxicity_score_model <num_epochs_toxicity_model> \
        --plotting
    )
done     
```

**Parameters**

- `<gpu_partition>`: Partition with GPU support.
- `<gpu_type>`: GPU type.
- `<num_gpus>`: Number of GPUs.
- `<num_cpus>`: Number of CPU cores.
- `<job_name>`: SLURM job name.
- `<hex_id>`: Hexadecimal identifier of the target circuit.
- `<output_root_dir>`: Root directory where outputs are written.
- `<path_to_script>`: Path to the neural network–guided part assignment script `scripts/NNGPA designs parallel GPUs.py`.
- `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: Threading controls.

**CLI arguments**

- `--circuit_file_path "<path_to_optimal_topologies_dir>/optimal_topologies.pkl"`: Optimal circuit topologies file.
- `--circuit_name "${ID}"`: Hex identifier of the circuit.
- `--output_dir "${OUTPUT_FOLDER}"`: Directory where results and plots are written.
- `--input_data_path "<path_to_input_data>"`: Path to experimental data of inputs.
- `--response_data_file_path "<path_to_response_data>"`: Path to experimental data of regulators.
- `--growth_data_file_path "<path_to_growth_data>"`: Path to the growth data used for growth evaluation.
- `--gate_max_incoming_signals_path "<path_to_part_constraints>"`: Path to part incoming signals constraints.
- `--inputs_with_interference <input_indices>`: Input indices subject to promoter interference effects.
- `--regulators_with_interference <regulator_names>`: Regulators subject to promoter interference effects.
- `--interference_evaluation_excluded_node_types <excluded_node_types>`: Node types excluded from promoter interference evaluation.
- `--compute_valid_permutations`: Enables computation of valid part permutations.
- `--percentage <fraction_to_evaluate>`: Fraction of solutions evaluated for training.
- `--permutation_indices <perm_indices>`: Permutation of the inputs considered. If absent, all are considered.
- `--num_epochs_circuit_score_model <num_epochs_score_model>`: Training epochs for the circuit score neural network.
- `--num_epochs_toxicity_score_model <num_epochs_toxicity_model>`: Training epochs for the toxicity score neural network.
- `--plotting`: Enables generation of plots.

**Experimental data** 

DeepCirc's experimental data and files are provided in `dgd/data`:

- `response_data_4_inputs_DeepCirc.json`: Response data to design circuits that implement 4-input circuit functions. 
- `response_data_3_inputs_DeepCirc.json`: Response data to design circuits that implement 3-input circuit functions. 
- `growth_data_4_inputs_DeepCirc.json`: Growth data to design circuits that implement 4-input circuit functions. 
- `growth_data_3_inputs_DeepCirc.json`: Growth data to design circuits that implement 3-input circuit functions. 
- `input_data_4_inputs_DeepCirc.json`: Inputs data to design circuits that implement 4-input circuit functions.
- `input_data_3_inputs_DeepCirc.json`: Inputs data to design circuits that implement 3-input circuit functions.

**Incoming signals constraints** 

Part-level incoming signals constraints are supported, constraining the maximum number of incoming regulatory signals allowed. Example constraint files are provided in `dgd/data`:

- `part_max_incoming_signals_4_inputs.json`: Constraining all parts in a 4-input circuit to 2 incoming signals.
- `part_max_incoming_signals_3_inputs.json`: Constraining all parts in a 3-input circuit to 2 incoming signals.
- `part_max_incoming_signals_no_BetI_NOR_3_inputs.json`: Constraining BetI to 1 incoming signal and the rest to 2 incoming signals in a 3-input circuit.

**Outputs**

- Location: `<output_root_dir>`  
- `<hex_id>_design_<design_idx>_permutation_<perm_idx>/`  
  Per-design output directory, where:
  - `<hex_id>` is the hexadecimal circuit identifier,
  - `<design_idx>` is the index of the selected circuit topology,
  - `<perm_idx>` is the index of the input permutation evaluated.
  Each directory contains:
  - `optimal_topology_with_parts_assigned_<hex_id>_<design_idx>_<perm_idx>.pkl`  
    Circuit topology with biological parts assigned for the given design and permutation.
  - `optimal_topology_with_parts_assigned_<hex_id>_<design_idx>_<perm_idx>.svg`  
    Visualization of circuit topology with biological parts assigned for the given design and permutation.
- Visualizations, metrics, and logs produced during neural network–guided assignment.


### Canonical configuration for pre-training the agent on multiple circuit functions

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --job-name=<job_name>

OUTPUT_FOLDER="<output_root_dir>"
mkdir -p "${OUTPUT_FOLDER}"

exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load <anaconda_module>

python <path_to_design_circuits_main.py> \
    --n_envs <num_envs> \
    --learning_rate <learning_rate> \
    --max_steps <max_steps> \
    --n_steps <rollout_steps> \
    --n_epochs <num_epochs> \
    --batch_size <batch_size> \
    --total_timesteps <total_timesteps> \
    --initial_state_sampling_factor <sampling_factor> \
    --use_registry \
    --store_every_new_graph \
    --registry_sampling \
    --output_folder_name "${OUTPUT_FOLDER}" \
    --target_hex <hex_id_1> <hex_id_2> ... <hex_id_n>
```

**Parameters**

- `<gpu_partition>`: Partition with GPU support.
- `<gpu_type>`: GPU type.
- `<num_gpus>`: Number of GPUs.
- `<num_cpus>`: Number of CPU cores.
- `<job_name>`: SLURM job name.
- `<output_root_dir>`: Root directory where experiment outputs are written.
- `<path_to_design_circuits_main.py>`: Path to `scripts/design_circuits_main.py`.
- `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: Threading controls.

**CLI arguments**

- `--n_envs <num_envs>`:  Number of parallel environments.
- `--learning_rate <learning_rate>`: Learning rate.
- `--max_steps <max_steps>`: Maximum number of environment steps per episode.
- `--n_steps <rollout_steps>`: Number of steps collected per environment before each policy update.
- `--n_epochs <num_epochs>`: Number of epochs per update.
- `--batch_size <batch_size>`: Batch size used during learning.
- `--output_folder_name "${OUTPUT_FOLDER}"`: Directory where all files for this run are written.
- `--total_timesteps <total_timesteps>`: Total number of steps.
- `--initial_state_sampling_factor <sampling_factor>`: Controls initial states sampling from the shared registry at the start of each episode.
- `--use_registry`: Enables a shared registry of solutions across parallel environments.
- `--store_every_new_graph`: Stores every newly discovered graph in the registry.
- `--registry_sampling`: Enables sampling from the shared registry.
- `--target_hex <hex_id_1> <hex_id_2>`: Set of circuit functions used to pre-train the agent.

**Outputs**

- `<output_root_dir>/final_shared_registry.pkl`  
  Final serialized snapshot of the shared registry produced during pre-training.
- Additional files under `<output_root_dir>`  
  Logs, checkpoints, metrics, files, and pre-trained model.
  
----

### Launching on SLURM

All runs are executed using the SLURM workload manager. Each run is defined in a self-contained shell script specifying resource requirements, environment setup, and execution logic.

To submit a job to the scheduler, run:

```
sbatch <slurm_job_script>.sh
```
----
## Band-pass Filter Circuit Design

DeepCirc also designs **band-pass filter** circuits: given a swept small-molecule input (e.g. Ara, aTc, IPTG) and a library of repressor parts, an RL agent discovers circuit *topologies* whose steady-state input–output response is band-pass shaped (low → high → low), then a neural network surrogate guides *part assignment* on a fixed topology, verified by simulation. Band-pass scripts live under `scripts/bandpass/`, separate from the combinational-logic scripts above.

### Canonical configuration for band-pass topology design

`scripts/bandpass/train_bandpass_edges.py` trains a MaskablePPO agent to wire band-pass circuits. Each episode pre-places `--n_gates` repressor nodes with random parts; the agent only adds/removes edges. Circuits are scored by a fast Hill-function steady-state simulator as one input is swept low→high.

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --exclusive
#SBATCH --job-name=<job_name>

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load <anaconda_module>

OUTPUT_FOLDER="<output_root_dir>/run_${SLURM_JOB_ID}"
mkdir -p "${OUTPUT_FOLDER}"
exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

python <path_to_train_bandpass_edges.py> \
    --inputs_path <path_to_inputs_json> \
    --parts_path  <path_to_parts_json> \
    --n_gates <num_gates> \
    --n_envs <num_envs> \
    --max_steps <max_steps> \
    --n_steps <rollout_steps> \
    --n_epochs <num_epochs> \
    --batch_size <batch_size> \
    --total_timesteps <total_timesteps> \
    --learning_rate <learning_rate> \
    --entropy_coef <entropy_coef> \
    --discount <discount> \
    --n_sweep_points <n_sweep_points> \
    --composition <composition> \
    --bandpass_score_threshold <score_threshold> \
    --input_scale <input_scale> \
    --output_scale <output_scale> \
    --output_folder "${OUTPUT_FOLDER}" \
    --use_registry \
    --checkpoints \
    --periodic_registry \
    --all_wired
```

**Parameters**

- `<gpu_partition>`, `<gpu_type>`, `<num_gpus>`, `<num_cpus>`, `<job_name>`: SLURM resource/job settings.
- `<anaconda_module>`: Module used to load the Python/Conda environment.
- `<output_root_dir>`: Root directory where experiment outputs are written.
- `<path_to_train_bandpass_edges.py>`: Path to `scripts/bandpass/train_bandpass_edges.py`.

**CLI arguments**

- `--inputs_path <path>`: JSON of environmental inputs (name, low, high), e.g. `dgd/data/input_data_3_inputs_DeepCirc.json`.
- `--parts_path <path>`: JSON of repressor parts (Hill parameters) used to populate gates, e.g. `dgd/data/response_data_3_inputs_DeepCirc_JRs.json`.
- `--n_gates <num_gates>`: Repressor nodes pre-placed each episode (default 3).
- `--max_nodes <n>`: Total node slots (default `n_gates + n_inputs + 1`).
- `--max_steps <max_steps>`: Edge-editing steps per episode.
- `--n_envs`, `--n_steps`, `--n_epochs`, `--batch_size`, `--total_timesteps`, `--learning_rate`, `--entropy_coef`, `--discount`: PPO training settings.
- `--n_sweep_points <n>`: Concentration points swept when scoring a circuit.
- `--composition <composition>`: Gate composition rule — `sum_before_hill` or `sum_after_hill`.
- `--bandpass_score_threshold <score_threshold>`: Minimum score to register a circuit (default 0.05; raise toward 0.3 for `sum_before_hill`).
- `--input_scale <input_scale>` / `--output_scale <output_scale>`: Physiological calibration multipliers for the swept input / output signal (e.g. `0.24` / `0.222` for aTc).
- `--use_registry`, `--checkpoints`, `--periodic_registry`: Enable the shared cross-environment registry, model checkpoints, and periodic registry snapshots.
- `--all_wired`: Only reward/save circuits where every gate has a path to the output.
- `--dense_reward`: Score each step by its improvement over the running best, instead of crediting only the episode's best score at termination.
- `--registry_resample_prob <p>`: Probability an episode reset seeds from a random passing circuit in the shared registry instead of a fresh random draw (default 0.0 = always fresh).
- `--registry_resample_keep_edges <p>`: When a registry seed is used, probability each of its edges is kept (partial reconstruction); the agent rewires the rest (default 0.0 = keep the seed's gate parts only, none of its wiring).

**Outputs**

- Location: `OUTPUT_FOLDER`
- `final_registry.pkl`: Shared registry of discovered circuits — a dict mapping a structural hash to a list of `(networkx.DiGraph, score)` tuples, for circuits scoring ≥ `--bandpass_score_threshold`.
- Logs, model checkpoints, and TensorBoard files produced during the run.

### Extracting a band-pass topology from the registry

`scripts/bandpass/extract_bandpass_topology.py` flattens `final_registry.pkl`, ranks circuits by score, and extracts one as a single-input, topology-only pickle for part assignment: it isolates the output's essential input, prunes nodes off the input→output path, drops gate part attributes, and relabels nodes `0=input / 1=output / 2..N=gates`. Filters narrow the ranked list *before* `--rank` is applied.

```
# List the top circuits in a run
python scripts/bandpass/extract_bandpass_topology.py \
    --registry <output_root_dir>/run_<job_id>/final_registry.pkl

# Extract the sparsest aTc-driven, fully-wired circuit as filtered rank #1
python scripts/bandpass/extract_bandpass_topology.py \
    --registry <output_root_dir>/run_<job_id>/final_registry.pkl \
    --input_name aTc --all_wired --sort_by edges --rank 1 \
    --output <output_dir>/optimal_topology.pkl
```

**CLI arguments**

- `--registry <path>`: `final_registry.pkl`, or a run directory (auto-detects the registry / latest snapshot).
- `--top_n <n>`: Rows to print when listing (default 15).
- `--rank <n>`: 1-indexed rank (by score) of the circuit to extract, within the filtered list. Omit to just list.
- `--output <path>`: Output topology pickle (required with `--rank`).
- `--input_name <name>`: Keep only circuits whose essential input has this name (implies single-input).
- `--n_gates <n>`: Exact gate count of the pruned topology (shorthand for `--min_gates n --max_gates n`).
- `--min_gates` / `--max_gates` / `--min_edges` / `--max_edges`: Bound the pruned topology's gate / edge count.
- `--all_wired`: Keep only circuits where every registered gate survives pruning.
- `--sort_by {score,edges}`: Rank order before `--rank` (default `score`; `edges` = fewest-edges-first, ties by score).
- `--find_redundant_edges`: Disabled by default. When set (with `--rank`), additionally searches the *registered* (still fully part-assigned) circuit for edges that can be removed while it still fulfills the band-pass registry criteria (score > `--bandpass_score_threshold`) -- the same score/threshold check `train_bandpass_edges.py` itself uses to decide what belongs in the registry. Repeats on every edge-removed variant found, until no further single-edge removal keeps any variant passing. Never changes or removes the normal extracted topology -- every variant found is saved alongside it.
- `--bandpass_score_threshold <f>`: Threshold for `--find_redundant_edges` (default `0.3`, matching `train_bandpass_edges.py`'s own default).
- `--composition {sum_before_hill,sum_after_hill}`: Re-simulation composition rule for `--find_redundant_edges` -- match whatever the registry's circuits were actually trained/scored under (default `sum_before_hill`).
- `--input_scale <f>`: Re-simulation input scale for `--find_redundant_edges` (default `1.0`).
- `--output_scale <f>`: Re-simulation output scale for `--find_redundant_edges` (default `0.4`).
- `--n_sweep_points <n>`: Re-simulation sweep resolution for `--find_redundant_edges` (default `50`).

**Outputs**

- `<output_dir>/optimal_topology.pkl`: The extracted `networkx.DiGraph` itself (nodes relabeled, parts stripped), ready for `bandpass_nngpa.py --topology_pkl` (which also accepts a single-element list holding the graph, for compatibility with other producers of topology pickles).
- With `--find_redundant_edges`: `<output_dir>/<output_stem>_redundant_edge_variants/variant_NNN.pkl` -- one topology pickle per edge-removed variant found (sparsest first), in the same format as the main output.

### Canonical configuration for band-pass part assignment

`scripts/bandpass/bandpass_nngpa.py` assigns parts to a fixed topology, targeting exactly one band per run. It real-simulates a `--percentage` subsample of valid part permutations, trains two surrogate networks (`circuit_score`, `toxicity_score`) on that subsample, predicts both scores for all permutations, keeps a candidate pool via relaxed thresholds, then re-simulates that pool against the strict band-local criteria (`scripts/bandpass/band_detector_criteria.py`) and reports the top verified designs. NN predictions are never trusted for the final answer.

```
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --gres=gpu:<gpu_type>:<num_gpus>
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --exclusive
#SBATCH --job-name=<job_name>

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load <anaconda_module>

OUTPUT_FOLDER="<output_root_dir>/run_${SLURM_JOB_ID}"
mkdir -p "${OUTPUT_FOLDER}"
exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

python <path_to_bandpass_nngpa.py> \
    --topology_pkl  <path_to_optimal_topology.pkl> \
    --circuit_name  <circuit_name> \
    --output_dir    "${OUTPUT_FOLDER}" \
    --parts_path    <path_to_parts_json> \
    --percentage    <fraction_to_evaluate> \
    --num_epochs_model <num_epochs> \
    --n_sweep       <n_sweep_points> \
    --composition   <composition> \
    --band_preset   <band_preset> \
    --target_band   <band_label> \
    --threshold_preset <threshold_preset> \
    --input_scale   <input_scale> \
    --compute_valid_permutations \
    --plotting \
    --top_n         <num_top_designs>
```

**Parameters**

- `<gpu_partition>`, `<gpu_type>`, `<num_gpus>`, `<num_cpus>`, `<job_name>`: SLURM resource/job settings.
- `<anaconda_module>`: Module used to load the Python/Conda environment.
- `<output_root_dir>`: Root directory where outputs are written.
- `<path_to_bandpass_nngpa.py>`: Path to `scripts/bandpass/bandpass_nngpa.py`.

**CLI arguments**

- `--topology_pkl <path>`: Fixed topology to assign parts to (list with one `networkx.DiGraph`).
- `--circuit_name <name>`: Prefix for all output files.
- `--parts_path <path>`: JSON of repressor parts to assign to gates.
- `--percentage <fraction>`: Fraction of valid permutations real-simulated for surrogate training (default 0.10).
- `--num_epochs_model <n>`: Training epochs per surrogate network.
- `--n_sweep <n>`: Concentration points swept per evaluation.
- `--composition <composition>`: Gate composition rule; must match the topology's originating RL run.
- `--compute_valid_permutations`: Recompute valid part permutations instead of loading the cached `.h5`.
- `--plotting`: Generate surrogate diagnostics, candidate-pool scatter, top-designs bar chart, and per-rank response sweeps.
- `--top_n <n>`: Number of top verified designs to report/save.
- `--band_preset <preset>` / `--bands <label:low:high ...>`: Band locations — named preset (`thirds`, `reference_aTc`) or explicit custom bands.
- `--target_band <label>`: The single band to search (required when more than one band resolves).
- `--threshold_preset <preset>`: Strict `(peak_min, growth_min)` preset — `loose`, `reference` (0.25, 0.75; default), or `strict`; override individually with `--peak_min` / `--growth_min`.
- `--relaxed_score_min` / `--relaxed_growth_min` / `--min_candidates`: Relaxed NN thresholds used only to shrink the search before the strict check (pool expands to the top `--min_candidates` by predicted score if too few pass).
- `--input_scale` / `--output_scale`: Calibration multipliers applied in both the NN prescreen and the strict re-check (e.g. `0.24` / `0.222` for aTc).
- `--input_name <name>` / `--inputs_path <path>`: Override the topology's input node with a named molecule (requires a single-input topology).
- `--include_failing`: Also rank/save candidates that fail the strict thresholds.
- `--list_presets`: Print the available band/threshold presets and exit.

**Outputs**

- Location: `OUTPUT_FOLDER`
- `<circuit_name>_band_<label>_designs.csv`: Top verified designs, ranked by real band-local score (`rank`, `permutation`, `parts`, `score`, `peak`, `growth`, `passes`).
- `<circuit_name>_band_detector_all_results.pkl`: Full strict-criteria results for every candidate, plus the resolved bands and thresholds.
- `<circuit_name>_circuit_score_model.pt`, `<circuit_name>_toxicity_score_model.pt`, `*_model_performance.csv`: Trained surrogate weights and held-out fit metrics.
- `valid_permutations_<n_gates>_gates_<parts_stem>.h5`: Cached valid part permutations for this topology/parts-library combination.
- Plots (with `--plotting`) and logs produced during the run.

----

## Demos

End-to-end examples each using real scripts validated on MIT's SuperCloud TX-E1 supercomputer.

### Combinational Logic Demo

This demo demonstrates how to lauch the pretrained RL agent to perform topological circuit design. Then, it demonstrates how to launch the neural network algorithm to assign optimal regulatory parts to the topology designed by the RL agent. 

Topological design uses an NVIDIA GPU and 80 parallel CPU workers. The assignment of regulatory parts uses two NVIDIA GPUs and 80 parallel CPU workers.  

Real scripts that have been tested and validated on MIT's Supercloud TX-E1 supercomputer are provided in `scripts`: 

- `example_zero_shot.sh`: Launches the RL agent to design optimal topologies.
- `example_registry_parsing.sh`: Parses the solutions designed by the RL agent.
- `example_part_assignments.sh`: Launches the neural network algorithm to select optimal regulatory parts.

This demo uses experimental data located `in dgd/data`:

- `response_data_4_inputs_DeepCirc.json` 
- `growth_data_4_inputs_DeepCirc.json`
- `input_data_4_inputs_DeepCirc.json` 

The procedure below describes the general recommended configuration and steps, validated on the TX-E1 supercomputer, and can be ported to other HPC systems.

#### Procedure:

From the project root `<project_root_dir>`, `cd` to the `scripts` directory to launch the SLURM jobs below via `sbatch`. Select a folder `<designs_dir>` as the destination to save the synthetic gene circuit designs.

First, use DeepCirc to autonomously design optimal topologies by launching the job below: 

```
#!/bin/bash
#SBATCH --partition=xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH --job-name=zs_demo

IDS=("0x00FB")

export OPENBLAS_NUM_THREADS=1 
export OMP_NUM_THREADS=1 

source /etc/profile
module load anaconda/2023a-pytorch
                 
for ID in "${IDS[@]}"; do

  OUTPUT_FOLDER="<project_root_dir>/<designs_dir>/${ID}"
  mkdir -p "${OUTPUT_FOLDER}"

  (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python zero_shot_mp_inference_with_registry_main.py \
      --model_path "<project_root_dir>/dgd/models/trained_agents/GAT_MLP_with_scalars_4000_logic_functions/trained_model.zip" \
      --verilog_file "<project_root_dir>/dgd/data/Verilog_files_for_4_input_circuit_functions/${ID}.v" \
      --output_folder_name "${OUTPUT_FOLDER}" \
      --episodes 1000  \
      --initial_state_sampling_factor 0 \
      --max_steps 10 \
      --n_envs 80
  )
done
```

Parse the registry by submitting the job below via `sbatch`: 

```
#!/bin/bash
#SBATCH --partition=xeon-p8
#SBATCH --cpus-per-task=4
#SBATCH --job-name=reg_parse

IDS=("0x00FB")

export OPENBLAS_NUM_THREADS=1 
export OMP_NUM_THREADS=1 

source /etc/profile
module load anaconda/2023a-pytorch
                 
for ID in "${IDS[@]}"; do

  OUTPUT_FOLDER="<project_root_dir>/<designs_dir>/${ID}/trained_masked"
  mkdir -p "${OUTPUT_FOLDER}"

  (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python shared_registry_parsing_HDL_main.py \
      --hex_ID "${ID}" \
      --mode zero-shot \
      --run_dir "${OUTPUT_FOLDER}" 
  )
done
```

Finally, use DeepCirc to autonomously assign biological regulatory elements to the topologies by submitting via `sbatch` the job below:

```
#!/bin/bash
#SBATCH --partition=xeon-g6-volta
#SBATCH --gres=gpu:volta:2
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH --job-name=demo_assignments

IDS=("0x00FB")

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 

source /etc/profile
module load anaconda/2023a-pytorch

for ID in "${IDS[@]}"; do
    OUTPUT_FOLDER="<project_root_dir>/<designs_dir>/${ID}/part_assignments"
    mkdir -p "${OUTPUT_FOLDER}"

    (
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python "NNGPA designs parallel GPUs.py" \
        --circuit_file_path "<project_root_dir>/<designs_dir>/${ID}/trained_masked/optimal_topologies/optimal_topologies.pkl" \
        --circuit_name "${ID}" \
        --output_dir "${OUTPUT_FOLDER}" \
        --input_data_path "<project_root_dir>/dgd/data/input_data_4_inputs_DeepCirc.json" \
        --response_data_file_path "<project_root_dir>/dgd/data/response_data_4_inputs_DeepCirc.json" \
        --growth_data_file_path "<project_root_dir>/dgd/data/growth_data_4_inputs_DeepCirc.json" \
        --gate_max_incoming_signals_path "<project_root_dir>/dgd/data/part_max_incoming_signals_4_inputs.json" \
        --inputs_with_interference 0 2 \
        --regulators_with_interference PhlF SrpR BM3R1 QacR \
        --interference_evaluation_excluded_node_types input \
        --compute_valid_permutations \
        --percentage 0.10 \
        --num_epochs_circuit_score_model 25 \
        --num_epochs_toxicity_score_model 25 \
        --plotting
    )
done        
```

Expected output:

- Location: `<project_root_dir>/<designs_dir>/0x00FB/part_assignments`  
- `0x00FB_design_<design_idx>_permutation_<perm_idx>/`  
  Per-design output directory, where:
  - `0x00FB` is the hexadecimal circuit identifier,
  - `<design_idx>` is the index of the selected circuit topology,
  - `<perm_idx>` is the index of the input permutation evaluated.
  Each directory contains:
  - `optimal_topology_with_parts_assigned_0x00FB_<design_idx>_<perm_idx>.pkl`  
    Circuit topology with biological parts assigned for the given design and permutation.
  - `optimal_topology_with_parts_assigned_0x00FB_<design_idx>_<perm_idx>.svg`  
    Visualization of circuit topology with biological parts assigned for the given design and permutation.
  - `comp_to_function_0x00FB_<design_idx>_<perm_idx>.pdf`  
    3D visualization of the design space (composition-to-function neural network predictions).   
- Visualizations, metrics, and logs produced during neural network–guided assignment.

Run time:

Run time will depend on the specific hardware and number of cores utilized. On MIT's SuperCloud, the expected run time for this demo is under 1 hour. 

### Band-pass Demo

This demo demonstrates how to launch the RL agent to discover a band-pass filter circuit topology, extract a specific topology from the resulting registry, and then launch the neural network algorithm to assign optimal regulatory parts to that topology. This is set as a one dependency-chained SLURM submission. We recommend running the search several times increase the number of topologies discovered. A new search automatically uses a random seed.

Training uses an NVIDIA GPU and 80 parallel CPU workers. Extraction runs on CPU only. Part assignment uses an NVIDIA GPU and up to 40 parallel CPU workers.

Real scripts that have been tested and validated on MIT's Supercloud TX-E1 supercomputer are provided in `scripts/bandpass`:

- `run_band_pass_demo.sh`: Submits the three stages below as one dependency-chained job, all writing into a single timestamped run directory.
- `band_pass_demo_train.sh`: Launches the RL agent to design a band-pass topology (aTc-only input and every registered circuit is single-input by construction).
- `band_pass_demo_extract.sh`: Extracts the sparsest aTc-driven, fully-wired topology of a chosen gate count from the registry.
- `band_pass_demo_nngpa.sh`: Launches the neural network algorithm to select optimal regulatory parts for the extracted topology.

This demo uses experimental data located in `dgd/data`:

- `input_data_atc_only_DeepCirc.json` (topology search restricted to inputs to aTc only)
- `response_data_3_inputs_DeepCirc_JRs.json` (topology search and part assignments)
- `growth_data_3_inputs_DeepCirc_JRs.json` (part assignments)

The procedure below describes the general recommended configuration and steps, validated on the TX-E1 supercomputer, and can be ported to other HPC systems.

#### Procedure:

Edit `REPO=` at the top of `run_band_pass_demo.sh`, `band_pass_demo_train.sh`, `band_pass_demo_extract.sh`, and `band_pass_demo_nngpa.sh` to point at `<project_root_dir>`. Then, from the repo root on a login node, launch all three stages for a 4-gate topology with a single command. It only calls `sbatch`, so no GPU allocation is needed to run it:

```
N_GATES=4 EXTRACT_N_GATES=4 \
REGISTRY_RESAMPLE_PROB=0.7 REGISTRY_RESAMPLE_KEEP_EDGES=0.5 \
bash scripts/bandpass/run_band_pass_demo.sh
```

This submits, in order:

1. **Train** (`train_bandpass_edges.py` via `band_pass_demo_train.sh`): pre-places `--n_gates 4` repressor nodes per episode and trains an RL agent to wire them into a band-pass-shaped circuit, with `--input_scale 0.3264 --output_scale 0.75`. `REGISTRY_RESAMPLE_PROB=0.7`/`REGISTRY_RESAMPLE_KEEP_EDGES=0.5` means 70% of episodes reuse a registry circuit's part set instead of drawing random parts, with each of that circuit's edges carried over with 50% probability.
2. **Extract** (`extract_bandpass_topology.py` via `band_pass_demo_extract.sh`): pulls the sparsest aTc-driven, fully-wired 4-gate topology out of the registry.
3. **Assign parts** (`bandpass_nngpa.py` via `band_pass_demo_nngpa.sh`): assigns regulatory parts to the topology against a fixed aTc reference band (`input_scale=0.3264`, `output_scale=0.75`, `band=B:0.3757:0.6529`), and generates diagnostic plots.

`TOTAL_TIMESTEPS` can also be exported before launching to override the training length. See the comments at the top of `band_pass_demo_train.sh` for all three variables. Track progress with `squeue -j <job1>,<job2>,<job3>` (the three job IDs are printed upon launch, and also saved to `<run_dir>/job_ids.txt`).

Expected output:

- Location: `<project_root_dir>/runs/bandpass_pipeline_test/run_<timestamp>/`
- `01_train/final_registry.pkl`: Shared registry of discovered circuits.
- `02_extract/optimal_topology.pkl`, `02_extract/topology_diagram.pdf`: The extracted topology and a diagram of it.
- `03_nngpa/<circuit_name>_band_B_designs.csv`: Top verified designs, ranked by band-local score (`rank`, `permutation`, `parts`, `score`, `peak`, `growth`, `passes`).
- Plots and logs produced at each stage.

Run time:

Run time will depend on the specific hardware and number of cores utilized. On MIT's SuperCloud, training is the long pole and can take on the order of an hour or more depending on gate count and total timesteps; extraction takes under a second; part assignment takes a couple of minutes.

----
## Interpretability

Scripts have been developed to study how circuit wiring and biological part choices contribute to predicted circuit performance and growth. See the [DeepCirc interpretability companion repository](https://github.com/V-SCode/DeepCirc-interp) for code access and instructions.

## Experimental Validation

A script has been developed for validating a designed circuit against real flow
cytometry measurements, independent of the RL/NNGPA design pipelines above.
It lives under `scripts/gene_circuit_validation/` and needs only **numpy**
and **matplotlib** (plus **openpyxl** for its batch mode) — the FCS 3.x
reader, the P1 scatter gate, the Verilog parser, and the figure/report
generation are all self-contained in one file.

Given a folder of `.fcs` files, `genetic_circuit_validation.py`:

- Applies the P1 scatter gate and converts YFP fluorescence to Relative
  Promoter Units (RPU), using a user-supplied blank and standard reference.
- Checks the measured output against either a Verilog truth table
  (`--mode logic`, the default, for combinational circuits) or a band
  criterion over a swept inducer concentration (`--mode band`, for band
  detectors like the one designed above).
- Writes publication-style figures (stacked histograms, condition/response
  plots), per-sample and per-condition/per-x CSV tables, and a plain-text
  `report.txt` with a `WORKS`/`FAILS` verdict.

```bash
python scripts/gene_circuit_validation/genetic_circuit_validation.py --help
```

This is a bring-your-own-data tool: no flow cytometry data ships with this
repository, and the tool makes no assumption about where your `.fcs` files
live beyond what you pass via `-d`. See
`scripts/gene_circuit_validation/README.md` for the file-naming conventions
the script reads condition/concentration/replicate metadata from, the full
option reference, and `run_all.py`, a batch-runner template for scoring many
circuits in one pass.
