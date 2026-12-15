#!/bin/bash
#SBATCH --partition=xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH --job-name=bp_demo_nngpa

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load anaconda/2023a-pytorch
set -eo pipefail

REPO="/home/gridsan/spalacios/DeepCirc_release"
cd "${REPO}"
OUTPUT_FOLDER="${RUN_DIR}/03_nngpa"
CIRCUIT_NAME="bandpass_pipeline_test"
LABEL="B"
TOPOLOGY_PKL="${RUN_DIR}/02_extract/optimal_topology.pkl"
PARTS_PATH="${REPO}/dgd/data/response_data_3_inputs_DeepCirc_JRs.json"
INPUTS_PATH="${REPO}/dgd/data/input_data_atc_only_DeepCirc.json"

exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

python "${REPO}/scripts/bandpass/bandpass_nngpa.py" \
    --topology_pkl  "${TOPOLOGY_PKL}" \
    --circuit_name  "${CIRCUIT_NAME}" \
    --output_dir    "${OUTPUT_FOLDER}" \
    --parts_path    "${PARTS_PATH}" \
    --input_name    aTc \
    --inputs_path   "${INPUTS_PATH}" \
    --percentage    0.30 \
    --num_epochs_model 25 \
    --n_sweep       50 \
    --composition   sum_before_hill \
    --input_scale   0.3264 \
    --output_scale  0.75 \
    --bands         B:0.3757:0.6529 \
    --threshold_preset reference \
    --compute_valid_permutations \
    --plotting \
    --top_n         100

python "${REPO}/scripts/bandpass/plot_nngpa_score_logy.py" \
    --run_dir "${OUTPUT_FOLDER}" \
    --circuit_name "${CIRCUIT_NAME}" \
    --label "${LABEL}"

python "${REPO}/scripts/bandpass/plot_nngpa_fullrange_score.py" \
    --run_dir "${OUTPUT_FOLDER}" \
    --circuit_name "${CIRCUIT_NAME}" \
    --label "${LABEL}" \
    --topology_pkl "${TOPOLOGY_PKL}" \
    --parts_path "${PARTS_PATH}" \
    --inputs_path "${INPUTS_PATH}" \
    --input_name aTc \
    --input_scale 0.3264 \
    --composition sum_before_hill \
    --n_sweep 50

echo "Done. Outputs in ${OUTPUT_FOLDER}"
