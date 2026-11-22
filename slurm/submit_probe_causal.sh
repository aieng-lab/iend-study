#!/usr/bin/env bash
#SBATCH --job-name=probe_causal
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-logs/slurm-%A_%a.out
#SBATCH --error=slurm-logs/slurm-%A_%a.err
#SBATCH --array=0-5

set -euo pipefail
cd /shared/drechsel/gradiend-sae

MODELS=(
    "pythia-70m-deduped"
    "gpt2-small"
    "qwen3.5-2b-base"
    "gemma-2-2b"
    "mistral-7b"
    "llama-3.1-8b"
)

MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"

echo "Job $SLURM_JOB_ID array task $SLURM_ARRAY_TASK_ID: running probe causal on $MODEL"

python scripts/run_all_probes_causal.py --model "$MODEL" --out runs/_probe_baseline
