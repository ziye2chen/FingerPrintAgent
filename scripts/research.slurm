#!/usr/bin/env bash
#SBATCH --job-name=fingerprint-plan
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=fingerprint-plan-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${PLANNER_MODEL:?Set PLANNER_MODEL to a local Transformers checkpoint directory}"
: "${PLANNER_NAME:?Set PLANNER_NAME to its public model identifier}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export HF_HUB_OFFLINE=1
release_dir="${RELEASE_DIR:-artifacts/releases/$( "${PLANNER_PYTHON:-python}" -c 'import json; print(json.load(open("artifacts/current.json"))["release"])' )}"
"${PLANNER_PYTHON:-python}" -u scripts/llm_research.py --release "$release_dir" \
  --model "$PLANNER_MODEL" --model-name "$PLANNER_NAME" \
  --out "${PLANNER_OUTPUT:-llm-research.json}"
