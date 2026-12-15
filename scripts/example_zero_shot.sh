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

  OUTPUT_FOLDER="/home/gridsan/spalacios/DeepCirc/demos/zero_shot/${ID}"
  mkdir -p "${OUTPUT_FOLDER}"

  (
    # Per-ID logging
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python zero_shot_mp_inference_with_registry_main.py \
      --model_path "/home/gridsan/spalacios/DeepCirc/dgd/models/trained_agents/GAT_MLP_with_scalars_4000_logic_functions/trained_model.zip" \
      --verilog_file "/home/gridsan/spalacios/DeepCirc/dgd/data/Verilog_files_for_4_input_circuit_functions/${ID}.v" \
      --output_folder_name "${OUTPUT_FOLDER}" \
      --episodes 1000  \
      --initial_state_sampling_factor 0 \
      --max_steps 10 \
      --n_envs 80
  )
done





