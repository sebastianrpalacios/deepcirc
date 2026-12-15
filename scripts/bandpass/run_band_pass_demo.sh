#!/bin/bash
set -euo pipefail

REPO="/home/gridsan/spalacios/DeepCirc_release"
STAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${REPO}/runs/bandpass_pipeline_test/run_${STAMP}"
mkdir -p "${RUN_DIR}/01_train" "${RUN_DIR}/02_extract" "${RUN_DIR}/03_nngpa"

echo "Pipeline output folder: ${RUN_DIR}"

JOB1=$(sbatch --parsable --export=ALL,RUN_DIR="${RUN_DIR}" \
    "${REPO}/scripts/bandpass/band_pass_demo_train.sh")
echo "Submitted step 1/3 (RL training):                 ${JOB1}"

JOB2=$(sbatch --parsable --dependency=afterok:${JOB1} --export=ALL,RUN_DIR="${RUN_DIR}" \
    "${REPO}/scripts/bandpass/band_pass_demo_extract.sh")
echo "Submitted step 2/3 (topology extraction):         ${JOB2}  (after ${JOB1})"

JOB3=$(sbatch --parsable --dependency=afterok:${JOB2} --export=ALL,RUN_DIR="${RUN_DIR}" \
    "${REPO}/scripts/bandpass/band_pass_demo_nngpa.sh")
echo "Submitted step 3/3 (part assignment):             ${JOB3}  (after ${JOB2})"

echo "${JOB1} ${JOB2} ${JOB3}" > "${RUN_DIR}/job_ids.txt"
echo ""
echo "Track with: squeue -j ${JOB1},${JOB2},${JOB3}"
echo "Logs land under ${RUN_DIR}/{01_train,02_extract,03_nngpa}/slurm-<jobid>.log"
