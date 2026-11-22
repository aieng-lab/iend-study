#!/usr/bin/env bash
# Submit AxBench & Contrastive-Direction IG/IxG baseline jobs on Slurm: ONE job per (model, task),
# looping over canonical cells from scripts/hybrid_native_cells.txt (55 cells across 5 models x 8 tasks).
# Writes JSON results to:
#   $USER_DIR/gradiend-sae/runs/_ig_ixg/<model>_<task>_<regime>[_<class>]_s<seed>.json
#
# Usage:
#   bash scripts/ig_ixg_submit.sh              # dry run: lists pending/all jobs
#   GO=1 bash scripts/ig_ixg_submit.sh         # submit
# Overridable: MODELS, TASKS, PROFILE, SEED, LAYER, VARIANT, IG_STEPS, MAX_TRAIN,
#   MAX_EVAL, NO_CAUSAL, FORCE, SKIP_EXISTING, CELLS, GO, SBATCH_NICE, USER_DIR,
#   REPO_DIR, GRADIEND_REPO_DIR, OUT, WORK.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export USER_DIR="${USER_DIR:-/shared/drechsel}"
export REPO_DIR="${REPO_DIR:-${DEFAULT_REPO_DIR}}"
export GRADIEND_REPO_DIR="${GRADIEND_REPO_DIR:-${USER_DIR}/gradiend}"
export SLURM_DIR="${REPO_DIR}/slurm"
export SBATCH_NICE="${SBATCH_NICE:-0}"

MODELS="${MODELS:-pythia-70m-deduped gpt2-small qwen3.5-2b-base gemma-2-2b mistral-7b}"
TASKS="${TASKS:-gender_en emotion pronoun_number ravel_country language key_value religion ioi_mib}"
CELLS="${CELLS:-${SCRIPT_DIR}/hybrid_native_cells.txt}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SEED="${SEED:-0}"
LAYER="${LAYER:-best_caa}"
VARIANT="${VARIANT:-all}"
IG_STEPS="${IG_STEPS:-20}"
MAX_TRAIN="${MAX_TRAIN:-200}"
MAX_EVAL="${MAX_EVAL:-}"
NO_CAUSAL="${NO_CAUSAL:-0}"
FORCE="${FORCE:-0}"
GO="${GO:-0}"
OUT="${OUT:-${USER_DIR}/gradiend-sae/runs/_ig_ixg}"
WORK="${WORK:-${USER_DIR}/gradiend-sae/runs/_ig_ixg_work}"

profile_for() {
  case "$1" in
    pythia-70m-deduped|gpt2-small|gemma-2-2b|qwen3.5-2b-base) echo "${PROFILE:-small-rtx-l40-1x}" ;;
    mistral-7b) echo "${PROFILE:-gpumem-48-1x}" ;;
    *) echo "${PROFILE:-gpumem-24-1x}" ;;
  esac
}

[[ -f "${CELLS}" ]] || { echo "missing ${CELLS}" >&2; exit 1; }
for d in "${REPO_DIR}/scripts" "${SLURM_DIR}"; do
  [[ -d "${d}" ]] || { echo "missing ${d}; sync it first" >&2; exit 1; }
done
[[ -f "${REPO_DIR}/scripts/ig_ixg_run.py" ]] || { echo "missing ${REPO_DIR}/scripts/ig_ixg_run.py" >&2; exit 1; }

n=0
for m in ${MODELS}; do
  prof="$(profile_for "${m}")"
  for t in ${TASKS}; do
    lines="$(awk -v m="${m}" -v t="${t}" '$1==m && $2==t {print $3 "|" $4}' "${CELLS}")"
    [[ -n "${lines}" ]] || { echo "skip ${m} ${t}: no cells in ${CELLS}"; continue; }

    active_lines=""
    for l in ${lines}; do
      regime="${l%%|*}"; cls="${l##*|}"
      if [[ "${cls}" == "-" ]]; then
        out_file="${OUT}/${m}_${t}_${regime}_s${SEED}.json"
      else
        out_file="${OUT}/${m}_${t}_${regime}_${cls}_s${SEED}.json"
      fi
      if [[ "${SKIP_EXISTING}" == "1" && "${FORCE}" != "1" && -f "${out_file}" ]]; then
        continue
      fi
      active_lines+="${l} "
    done
    if [[ -z "${active_lines}" ]]; then
      echo "skip ${m} ${t}: all output JSONs already exist in ${OUT}"
      continue
    fi

    cmd="cd /workspace && export GRADIEND_SAE_ROOT=/workspace PYTHONUNBUFFERED=1"
    desc=""
    for l in ${active_lines}; do
      regime="${l%%|*}"; cls="${l##*|}"
      run="python scripts/ig_ixg_run.py --model ${m} --task ${t} --regime ${regime} --out ${OUT} --work ${WORK} --seed ${SEED} --layer ${LAYER} --variant ${VARIANT} --ig-steps ${IG_STEPS} --max-train-samples ${MAX_TRAIN}"
      [[ "${cls}" == "-" ]] || run+=" --class ${cls}"
      [[ -n "${MAX_EVAL}" ]] && run+=" --max-eval-samples ${MAX_EVAL}"
      [[ "${NO_CAUSAL}" == "1" ]] && run+=" --no-causal"
      [[ "${FORCE}" == "1" ]] && run+=" --force"
      cmd+=" && ${run}"
      if [[ "${cls}" == "-" ]]; then
        desc+=" ${regime}"
      else
        desc+=" ${regime}:${cls}"
      fi
    done

    n=$((n + 1))
    echo "[${n}] ${m} / ${t} (${prof}):${desc} layer=${LAYER} variant=${VARIANT} ig_steps=${IG_STEPS} -> ${OUT}"
    if [[ "${GO}" == "1" ]]; then
      TRAIN_CMD="${cmd}" JOB_NAME="igixg-${m}-${t}" bash "${SLURM_DIR}/submit_train.sh" "${prof}"
    fi
  done
done

[[ "${GO}" == "1" ]] || echo "dry run: ${n} jobs (nice ${SBATCH_NICE}); rerun with GO=1 to submit"
