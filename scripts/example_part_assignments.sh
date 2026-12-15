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
    OUTPUT_FOLDER="/home/gridsan/spalacios/DeepCirc/demos/zero_shot/${ID}/part_assignments"
    mkdir -p "${OUTPUT_FOLDER}"

    (
    # Per-ID logging
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python "NNGPA designs parallel GPUs.py" \
        --circuit_file_path "/home/gridsan/spalacios/DeepCirc/demos/zero_shot/${ID}/trained_masked/optimal_topologies/optimal_topologies.pkl" \
        --circuit_name "${ID}" \
        --output_dir "${OUTPUT_FOLDER}" \
        --input_data_path "/home/gridsan/spalacios/DeepCirc/dgd/data/input_data_4_inputs_DeepCirc.json" \
        --response_data_file_path "/home/gridsan/spalacios/DeepCirc/dgd/data/response_data_4_inputs_DeepCirc.json" \
        --growth_data_file_path "/home/gridsan/spalacios/DeepCirc/dgd/data/growth_data_4_inputs_DeepCirc.json" \
        --gate_max_incoming_signals_path "/home/gridsan/spalacios/DeepCirc/dgd/data/part_max_incoming_signals_4_inputs.json" \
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


