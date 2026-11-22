#!/usr/bin/env bash
# Submit the supervised IEND baseline ablations on Slurm: ONE job per (backend, model, task),
# looping over that task's regimes from scripts/hybrid_native_cells.txt.
# Each cell runs scripts/supervised_iend_run.py (--decoder-bias both, seed 0) and writes one JSON in
#   $USER_DIR/gradiend-sae/runs/_supervised_iend/
#
#   bash scripts/supervised_iend_submit.sh              # dry run: lists the jobs
#   GO=1 bash scripts/supervised_iend_submit.sh         # submit
# Overridable: MODELS, TASKS, BACKENDS, DECODER_BIAS, PROFILE, SBATCH_NICE, CELLS, SEED, SKIP_EXISTING, OUT.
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
BACKENDS="${BACKENDS:-gradiend actiend agiend}"
DECODER_BIAS="${DECODER_BIAS:-both}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SEED="${SEED:-0}"
GO="${GO:-0}"
CELLS="${CELLS:-${SCRIPT_DIR}/hybrid_native_cells.txt}"
OUT="${OUT:-${USER_DIR}/gradiend-sae/runs/_supervised_iend}"

profile_for() {
  case "$1" in
    pythia-70m-deduped|gpt2-small|gemma-3-1b-pt|gemma-2-2b|qwen3.5-2b-base) echo "${PROFILE:-small-rtx-l40-1x}" ;;
    gemma-3-4b-pt) echo "${PROFILE:-gpumem-80-1x}" ;;
    llama-3.1-8b|mistral-7b) echo "${PROFILE:-gpumem-80-host128-1x}" ;;
    *) echo "${PROFILE:-gpumem-24-1x}" ;;
  esac
}

[[ -f "${CELLS}" ]] || { echo "missing ${CELLS}" >&2; exit 1; }
for d in "${REPO_DIR}/scripts" "${GRADIEND_REPO_DIR}/gradiend" "${SLURM_DIR}"; do
  [[ -d "${d}" ]] || { echo "missing ${d}; sync it first" >&2; exit 1; }
done
[[ -f "${REPO_DIR}/scripts/supervised_iend_run.py" ]] || { echo "missing ${REPO_DIR}/scripts/supervised_iend_run.py" >&2; exit 1; }

n=0
for b in ${BACKENDS}; do
  for m in ${MODELS}; do
    for t in ${TASKS}; do
      lines="$(awk -v m="${m}" -v t="${t}" '$1==m && $2==t {print $3 "|" $4}' "${CELLS}")"
      [[ -n "${lines}" ]] || { echo "skip ${b} ${m} ${t}: no cells in ${CELLS}"; continue; }
      active_lines=""
      for l in ${lines}; do
        regime="${l%%|*}"; cls="${l##*|}"
        if [[ "${cls}" == "-" ]]; then
          out_file="${OUT}/${b}_${m}_${t}_${regime}_s${SEED}.json"
        else
          out_file="${OUT}/${b}_${m}_${t}_${regime}_${cls}_s${SEED}.json"
        fi
        if [[ "${SKIP_EXISTING}" == "1" && -f "${out_file}" ]]; then
          continue
        fi
        active_lines+="${l} "
      done
      if [[ -z "${active_lines}" ]]; then
        echo "skip ${b} ${m} ${t}: all output JSONs already exist in ${OUT}"
        continue
      fi
      work="${USER_DIR}/tmp/supervised_iend_work/${b}_${m}_${t}"
      pkg_commit="$(git -C "${GRADIEND_REPO_DIR}" rev-parse HEAD 2>/dev/null || echo "unknown")"
      cmd="cd /workspace && export GRADIEND_SAE_ROOT=/workspace PYTHONUNBUFFERED=1 GRADIEND_PKG_COMMIT=\"${pkg_commit}\" PYTHONPATH=\"${GRADIEND_REPO_DIR}:\${PYTHONPATH:-}\""
      desc=""
      for l in ${active_lines}; do
        regime="${l%%|*}"; cls="${l##*|}"
        run="python scripts/supervised_iend_run.py --backend ${b} --model ${m} --task ${t} --regime ${regime} --decoder-bias ${DECODER_BIAS} --seed ${SEED} --out ${OUT} --work ${work}"
        [[ "${cls}" == "-" ]] || run+=" --class ${cls}"
        cmd+=" && ${run}"
        desc+=" ${regime}${cls/#-/}"
        [[ "${cls}" == "-" ]] || desc+=":${cls}"
      done
      n=$((n + 1))
      prof="$(profile_for "${m}")"
      echo "[${n}] ${b} ${m} ${t} (${prof}):${desc}"
      if [[ "${GO}" == "1" ]]; then
        TRAIN_CMD="${cmd}" JOB_NAME="sup-${b:0:4}-${m}-${t}" bash "${SLURM_DIR}/submit_train.sh" "${prof}"
      fi
    done
  done
done
[[ "${GO}" == "1" ]] || echo "dry run: ${n} jobs (nice ${SBATCH_NICE}); rerun with GO=1 to submit"
