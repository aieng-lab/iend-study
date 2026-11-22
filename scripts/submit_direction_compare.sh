#!/usr/bin/env bash
# Submit direction comparison jobs on Slurm: ONE cpu-1x job per model.
# Compares learned IEND decoder directions vs contrastive-mean directions of the same signal:
#   - Act. Value (h)       : ACTIEND vs CAA
#   - Param. Grad (grad_w) : GRADIEND vs CGA
#   - Act. Grad (dL/dh)    : AGIEND vs CAGA
#
# Usage:
#   bash scripts/submit_direction_compare.sh              # dry run: lists jobs
#   GO=1 bash scripts/submit_direction_compare.sh         # submit
# Overridable: MODELS, TASKS, PAIRS, PROFILE, GO, SBATCH_NICE, USER_DIR, RUNS_DIR, OUT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export USER_DIR="${USER_DIR:-/shared/drechsel}"
export REPO_DIR="${REPO_DIR:-${DEFAULT_REPO_DIR}}"
export SLURM_DIR="${REPO_DIR}/slurm"
export SBATCH_NICE="${SBATCH_NICE:-0}"
MODELS="${MODELS:-pythia-70m-deduped gpt2-small gemma-3-1b-pt gemma-2-2b qwen3.5-2b-base gemma-3-4b-pt llama-3.1-8b mistral-7b}"
TASKS="${TASKS:-gender_en emotion pronoun_number ravel_country language key_value religion ioi_mib}"
PAIRS="${PAIRS:-actiend-caa gradiend-cga agiend-caga}"
PROFILE="${PROFILE:-cpu-1x}"
GO="${GO:-0}"
RUNS_DIR="${RUNS_DIR:-${USER_DIR}/gradiend-sae/runs}"
OUT="${OUT:-${USER_DIR}/gradiend-sae/runs/_direction_compare}"

for d in "${REPO_DIR}/scripts" "${SLURM_DIR}"; do
  [[ -d "${d}" ]] || { echo "missing ${d}; sync it first" >&2; exit 1; }
done
[[ -f "${REPO_DIR}/scripts/compare_iend_caa_direction.py" ]] || { echo "missing ${REPO_DIR}/scripts/compare_iend_caa_direction.py" >&2; exit 1; }

n=0
for m in ${MODELS}; do
  subdir_arg=""
  if [[ "${m}" == "gpt2-small" || "${m}" == "pythia-70m-deduped" ]]; then
    if [[ ! -d "${RUNS_DIR}" || -d "${RUNS_DIR}/${m}/suite_full2" ]]; then
      subdir_arg="--subdir suite_full2"
    fi
  fi

  n=$((n + 1))
  echo "[${n}] ${m} (${PROFILE}): subdir='${subdir_arg}' tasks=${TASKS} pairs=${PAIRS}"

  cmd="cd /workspace && export GRADIEND_SAE_ROOT=/workspace PYTHONUNBUFFERED=1 && python scripts/compare_iend_caa_direction.py --runs ${RUNS_DIR} --model ${m}"
  [[ -n "${subdir_arg}" ]] && cmd+=" ${subdir_arg}"
  cmd+=" --tasks ${TASKS} --pairs ${PAIRS} --out ${OUT}/${m}.json"

  if [[ "${GO}" == "1" ]]; then
    TRAIN_CMD="${cmd}" JOB_NAME="dircmp-${m}" bash "${SLURM_DIR}/submit_train.sh" "${PROFILE}"
  fi
done

[[ "${GO}" == "1" ]] || echo "dry run: ${n} jobs (nice ${SBATCH_NICE}); rerun with GO=1 to submit"
