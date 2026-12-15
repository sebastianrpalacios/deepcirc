#!/bin/bash
#SBATCH --partition=xeon-g6-volta
#SBATCH --cpus-per-task=4
#SBATCH --job-name=bp_pipeline_extract

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

source /etc/profile
module load anaconda/2023a-pytorch

REPO="/home/gridsan/spalacios/DeepCirc_release"
OUTPUT_FOLDER="${RUN_DIR}/02_extract"

EXTRACT_N_GATES="${EXTRACT_N_GATES:-3}"

REDUNDANT_EDGE_ARGS=()
if [ "${FIND_REDUNDANT_EDGES:-0}" != "0" ]; then
    REDUNDANT_EDGE_ARGS=(--find_redundant_edges --input_scale 0.3264 --output_scale 0.75 \
        --composition sum_before_hill --bandpass_score_threshold 0.3)
fi

exec > >(tee -a "${OUTPUT_FOLDER}/slurm-${SLURM_JOB_ID}.log") 2>&1

python "${REPO}/scripts/bandpass/extract_bandpass_topology.py" \
    --registry "${RUN_DIR}/01_train/final_registry.pkl" \
    --input_name aTc --all_wired --n_gates "${EXTRACT_N_GATES}" --sort_by edges \
    --rank 1 --output "${OUTPUT_FOLDER}/optimal_topology.pkl" \
    "${REDUNDANT_EDGE_ARGS[@]}"

python "${REPO}/scripts/bandpass/plot_topology_diagram.py" \
    --topology_pkl "${OUTPUT_FOLDER}/optimal_topology.pkl" \
    --output       "${OUTPUT_FOLDER}/topology_diagram.pdf"

python "${REPO}/scripts/bandpass/plot_ranked_topologies.py" \
    --registry "${RUN_DIR}/01_train/final_registry.pkl" \
    --input_name aTc --all_wired --n_gates "${EXTRACT_N_GATES}" --sort_by edges \
    --top_n 5 --output_dir "${OUTPUT_FOLDER}/ranked_topologies"
