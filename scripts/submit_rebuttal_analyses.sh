#!/usr/bin/env bash
# Rebuttal analyses on Slurm, run from the HYBRID code copy so the main study tree and package stay untouched:
#   probe   supervised logistic-probe detection baseline (one GPU job per model x task)
#   dirs    learned decoder vs contrastive-mean direction cosine incl. the decoder bias, for all three signals
#           (PAIRS="actiend-caa gradiend-cga agiend-caga", default all; one CPU job per model; reads the stored
#           results.json + ACTIEND/GRADIEND/AGIEND and CGA/CAGA checkpoints of the MAIN tree). Files:
#           _direction_compare/<model>.json (actiend-caa) and <model>__gradiend-cga.json, <model>__agiend-caga.json
# Results go to /shared/drechsel/gradiend-sae/runs/_probe_baseline and _direction_compare and come back with
# scripts/rsync_analysis.sh.
#
#   WHAT=probe MODELS="gpt2-small pythia-70m-deduped" GO=1 bash scripts/submit_rebuttal_analyses.sh
#   WHAT=dirs  MODELS="gpt2-small pythia-70m-deduped qwen3.5-2b-base llama-3.1-8b" GO=1 bash scripts/submit_rebuttal_analyses.sh
# Run it from the hybrid study copy (the files must be copied there first, see the commit message / chat).
set -euo pipefail

BASE="${BASE:-/shared/drechsel/hybrid}"
export USER_DIR="${USER_DIR:-/shared/drechsel}"
export REPO_DIR="${BASE}/gradiend-sae"
export GRADIEND_REPO_DIR="${GRADIEND_REPO_DIR:-/shared/drechsel/gradiend}"   # cluster main package
export SLURM_DIR="${REPO_DIR}/slurm"
export SBATCH_NICE="${SBATCH_NICE:-0}"
WHAT="${WHAT:-probe}"
MODELS="${MODELS:-gpt2-small pythia-70m-deduped}"
TASKS="${TASKS:-gender_en emotion religion ravel_continent ravel_country language}"
PAIRS="${PAIRS:-actiend-caa gradiend-cga agiend-caga}"   # WHAT=dirs: signal pairs to compare
GO="${GO:-0}"
MAIN="${USER_DIR}/gradiend-sae/runs"

# Main-tree layout: gpt2/pythia full-suite results live in suite_full2, the other models directly under runs/<model>/<task>.
subdir_for() { case "$1" in gpt2-small|pythia-70m-deduped) echo "suite_full2";; *) echo "";; esac; }
profile_for() { case "$1" in llama-3.1-8b|qwen3.5-9b-base|mistral-7b|deepseek-r1-distill-llama-8b) echo "gpumem-80-1x";; *) echo "gpumem-24-1x";; esac; }

n=0
for m in ${MODELS}; do
  if [[ "${WHAT}" == "probe" ]]; then
    for t in ${TASKS}; do
      cmd="cd /workspace && export PYTHONUNBUFFERED=1 && python scripts/run_probe_baseline.py --model ${m} --tasks ${t} --out ${MAIN}/_probe_baseline"
      n=$((n + 1)); echo "[${n}] probe ${m} ${t}"
      [[ "${GO}" == "1" ]] && TRAIN_CMD="${cmd}" JOB_NAME="probe-${m}-${t}" bash "${SLURM_DIR}/submit_train.sh" "$(profile_for "$m")"
    done
  else
    cmd="cd /workspace && export PYTHONUNBUFFERED=1 && python scripts/compare_iend_caa_direction.py --runs ${MAIN} --model ${m} --subdir '$(subdir_for "$m")' --tasks ${TASKS} --pairs ${PAIRS} --out ${MAIN}/_direction_compare/${m}.json"
    n=$((n + 1)); echo "[${n}] dirs ${m}"
    [[ "${GO}" == "1" ]] && TRAIN_CMD="${cmd}" JOB_NAME="dirs-${m}" bash "${SLURM_DIR}/submit_train.sh" cpu-1x
  fi
done
[[ "${GO}" == "1" ]] || echo "dry run: ${n} jobs; rerun with GO=1 to submit"
