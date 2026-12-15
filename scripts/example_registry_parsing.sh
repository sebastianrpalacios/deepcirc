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

  OUTPUT_FOLDER="/home/gridsan/spalacios/DeepCirc/demos/zero_shot/${ID}/trained_masked"
  mkdir -p "${OUTPUT_FOLDER}"

  (
    # Per-ID logging
    exec > >(tee -a "$OUTPUT_FOLDER/slurm-${SLURM_JOB_ID}.log") 2>&1

    python shared_registry_parsing_HDL_main.py \
      --hex_ID "${ID}" \
      --mode zero-shot \
      --run_dir "${OUTPUT_FOLDER}" 
  )
done





