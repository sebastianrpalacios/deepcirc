#!/bin/bash
#SBATCH --partition=xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH --job-name=bp_demo_train

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load anaconda/2023a-pytorch

REPO="/home/gridsan/spalacios/DeepCirc_release"
OUTPUT_FOLDER="${RUN_DIR}/01_train"

N_GATES="${N_GATES:-3}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-200000}"
REGISTRY_RESAMPLE_PROB="${REGISTRY_RESAMPLE_PROB:-0.0}"
REGISTRY_RESAMPLE_KEEP_EDGES="${REGISTRY_RESAMPLE_KEEP_EDGES:-0.0}"

SEED_ARGS=()
if [ -n "${GLOBAL_SEED:-}" ]; then
    SEED_ARGS=(--global_seed "${GLOBAL_SEED}")
fi

exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

python "${REPO}/scripts/bandpass/train_bandpass_edges.py" \
    --inputs_path "${REPO}/dgd/data/input_data_atc_only_DeepCirc.json" \
    --parts_path  "${REPO}/dgd/data/response_data_3_inputs_DeepCirc_JRs.json" \
    --n_gates "${N_GATES}" \
    --n_envs 80 \
    --max_steps 15 \
    --n_steps 40 \
    --n_epochs 4 \
    --batch_size 160 \
    --total_timesteps "${TOTAL_TIMESTEPS}" \
    --learning_rate 0.0003 \
    --entropy_coef 0.01 \
    --discount 0.99 \
    --n_sweep_points 50 \
    --input_scale 0.3264 \
    --output_scale 0.75 \
    --composition sum_before_hill \
    --bandpass_score_threshold 0.3 \
    --output_folder "${OUTPUT_FOLDER}" \
    --use_registry \
    --checkpoints \
    --periodic_registry \
    --registry_resample_prob "${REGISTRY_RESAMPLE_PROB}" \
    --registry_resample_keep_edges "${REGISTRY_RESAMPLE_KEEP_EDGES}" \
    "${SEED_ARGS[@]}"
