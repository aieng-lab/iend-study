#!/usr/bin/env bash
# Submit missing linear probe baseline jobs on Slurm: ONE job per model across its missing tasks.
# Writes results to:
#   $USER_DIR/gradiend-sae/runs/_probe_baseline/<model>_<task>.json
#
# Usage:
#   bash scripts/submit_probe_missing.sh              # dry run: lists missing jobs
#   GO=1 bash scripts/submit_probe_missing.sh         # submit
# Overridable: MODELS, TASKS, PROFILE, SKIP_EXISTING, GO, SBATCH_NICE, USER_DIR, OUT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export USER_DIR="${USER_DIR:-/shared/drechsel}"
export REPO_DIR="${REPO_DIR:-${DEFAULT_REPO_DIR}}"
export SLURM_DIR="${REPO_DIR}/slurm"
export SBATCH_NICE="${SBATCH_NICE:-0}"
MODELS="${MODELS:-pythia-70m-deduped gpt2-small qwen3.5-2b-base gemma-2-2b mistral-7b llama-3.1-8b}"
TASKS="${TASKS:-gender_en emotion pronoun_number ravel_country language key_value religion ioi_mib}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
CAUSAL="${CAUSAL:-1}"
GO="${GO:-0}"
OUT="${OUT:-${USER_DIR}/gradiend-sae/runs/_probe_baseline}"

profile_for() {
  case "$1" in
    pythia-70m-deduped|gpt2-small|gemma-3-1b-pt|gemma-2-2b|qwen3.5-2b-base) echo "${PROFILE:-small-rtx-l40-1x}" ;;
    gemma-3-4b-pt|llama-3.1-8b|mistral-7b) echo "${PROFILE:-gpumem-48-1x}" ;;
    *) echo "${PROFILE:-gpumem-24-1x}" ;;
  esac
}

for d in "${REPO_DIR}/scripts" "${SLURM_DIR}"; do
  [[ -d "${d}" ]] || { echo "missing ${d}; sync it first" >&2; exit 1; }
done
[[ -f "${REPO_DIR}/scripts/run_probe_baseline.py" ]] || { echo "missing ${REPO_DIR}/scripts/run_probe_baseline.py" >&2; exit 1; }

n=0
for m in ${MODELS}; do
  missing_tasks=()
  for t in ${TASKS}; do
    target_file="${OUT}/${m}_${t}.json"
    if [[ "${SKIP_EXISTING}" == "1" && -f "${target_file}" ]]; then
      if grep -q "causal_signed_effect" "${target_file}" 2>/dev/null; then
        continue
      fi
    fi
    missing_tasks+=("${t}")
  done

  if [[ ${#missing_tasks[@]} -eq 0 ]]; then
    echo "skip ${m}: all probe JSONs (with causal steering) exist"
    continue
  fi

  missing_tasks_space_sep="${missing_tasks[*]}"
  prof="$(profile_for "${m}")"
  n=$((n + 1))
  echo "[${n}] ${m} (${prof}): tasks=${missing_tasks_space_sep}"

  causal_flag=""
  if [[ "${CAUSAL:-1}" == "1" ]]; then
    causal_flag="--causal"
  fi
  cmd="cd /workspace && export GRADIEND_SAE_ROOT=/workspace PYTHONUNBUFFERED=1 && python scripts/run_probe_baseline.py --model ${m} --tasks ${missing_tasks_space_sep} --out ${OUT} ${causal_flag}"
  if [[ "${GO}" == "1" ]]; then
    TRAIN_CMD="${cmd}" JOB_NAME="probe-${m}" bash "${SLURM_DIR}/submit_train.sh" "${prof}"
  fi
done

[[ "${GO}" == "1" ]] || echo "dry run: ${n} jobs (nice ${SBATCH_NICE}); rerun with GO=1 to submit"
