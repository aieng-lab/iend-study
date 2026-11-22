#!/usr/bin/env bash
# Submit the ReFT-r1 Appendix ablation on Slurm (4 models x 6 tasks = 24 jobs total).
#
# Per-model LR selection protocol (matching GRADIEND / ACTIEND / AGIEND):
#   - Stage 1 (4 jobs: 1 per model on gender_en):
#       Screens lr in {0.001, 0.003, 0.01, 0.03} strictly on gender_en validation Detection,
#       locks the winning LR for each model in runs/<model>/reft_r1/_gender_en_lr_screen.json,
#       and evaluates gender_en (Detection + Causal) at that winning LR.
#   - Stage 2 (20 jobs: 4 models x 5 remaining tasks, chained with --dependency=afterok:<stage1>):
#       Loads each model's locked gender_en LR and runs:
#         emotion, pronoun_number, ravel_country, language, key_value.
#
# Models (4): gpt2-small, qwen3.5-2b-base, gemma-3-4b-pt, llama-3.1-8b
# Tasks  (6, covering all 5 task families):
#   - Semantic    : gender_en, emotion
#   - Grammatical : pronoun_number
#   - Factual     : ravel_country
#   - Language ID : language
#   - Algorithmic : key_value
#
# Usage (on freia / Slurm login node):
#   DRY_RUN=1 bash slurm/submit_reft_grid.sh                        # preview (submits nothing)
#   bash slurm/submit_reft_grid.sh                                  # routes automatically via configs/slurm_profiles.yaml

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

MODELS="${MODELS:-pythia-70m-deduped,gpt2-small,gemma-3-1b-pt,gemma-2-2b,qwen3.5-2b-base,gemma-3-4b-pt,llama-3.1-8b}"
SCREEN_TASK="${SCREEN_TASK:-gender_en}"
FOLLOWUP_TASKS="${FOLLOWUP_TASKS:-emotion,pronoun_number,ravel_country,language,key_value}"
LR="${LR:-tune}"
OUTPUT_SUBDIR="${OUTPUT_SUBDIR:-reft_r1}"
REFT_MICRO_BATCH="${REFT_MICRO_BATCH:-2}"
SLURM_PROFILE="${SLURM_PROFILE:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
REFRESH_CAUSAL="${REFRESH_CAUSAL:-}"
REFRESH_ENCODER_EVAL="${REFRESH_ENCODER_EVAL:-}"
ARRAY_THROTTLE="${ARRAY_THROTTLE:-8}"

REFT_SET="rival_negatives=false,max_positives=null,max_neutrals=1000,lr=${LR},batch_size=8,max_steps=500,n_epochs=100"

echo "================================================================================"
echo "[ReFT-r1 Appendix Ablation] subdir=${OUTPUT_SUBDIR} (24 jobs total: 4 models x 6 tasks)"
echo "  models         : ${MODELS}"
echo "  stage 1 (4)    : ${SCREEN_TASK} (screens LR in {0.001, 0.003, 0.01, 0.03} per model)"
echo "  stage 2 (20)   : ${FOLLOWUP_TASKS} (uses each model's locked gender_en LR)"
echo "  reft_set       : ${REFT_SET} (micro_batch=${REFT_MICRO_BATCH})"
echo "================================================================================"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[DRY_RUN Stage 1] MODELS=${MODELS} TASKS=${SCREEN_TASK} METHODS=reft_r1 OUTPUT_SUBDIR=${OUTPUT_SUBDIR} REFT_SET=\"${REFT_SET}\" REFT_MICRO_BATCH=${REFT_MICRO_BATCH} SLURM_PROFILE=${SLURM_PROFILE} bash slurm/study_array.sh"
  echo "[DRY_RUN Stage 2] SBATCH_DEPENDENCY=afterok:<stage1_ids> MODELS=${MODELS} TASKS=${FOLLOWUP_TASKS} METHODS=reft_r1 OUTPUT_SUBDIR=${OUTPUT_SUBDIR} REFT_SET=\"${REFT_SET}\" REFT_MICRO_BATCH=${REFT_MICRO_BATCH} SLURM_PROFILE=${SLURM_PROFILE} bash slurm/study_array.sh"
  exit 0
fi

echo "--- Submitting Stage 1: per-model LR screen on ${SCREEN_TASK} ---"
STAGE1_OUT="$(
  MODELS="${MODELS}" \
  TASKS="${SCREEN_TASK}" \
  METHODS="reft_r1" \
  ARRAY_BY_METHOD=1 \
  SKIP_LOCALIZATION=1 \
  SKIP_EXISTING="${SKIP_EXISTING}" \
  REFRESH_CAUSAL="${REFRESH_CAUSAL}" \
  REFRESH_ENCODER_EVAL="${REFRESH_ENCODER_EVAL}" \
  ARRAY_THROTTLE="${ARRAY_THROTTLE}" \
  SLURM_PROFILE="${SLURM_PROFILE}" \
  OUTPUT_SUBDIR="${OUTPUT_SUBDIR}" \
  REFT_SET="${REFT_SET}" \
  REFT_MICRO_BATCH="${REFT_MICRO_BATCH}" \
  bash "${SCRIPT_DIR}/study_array.sh" | tee /dev/stderr
)"

STAGE1_IDS="$(printf '%s\n' "${STAGE1_OUT}" | awk '/Submitted batch job/ {print $4}' | paste -sd: -)"
if [[ -z "${STAGE1_IDS}" ]]; then
  echo "ERROR: Could not parse Stage 1 Slurm job IDs." >&2
  exit 1
fi

if [[ -n "${FOLLOWUP_TASKS}" ]]; then
  echo "--- Submitting Stage 2: ${FOLLOWUP_TASKS} (afterok:${STAGE1_IDS}) ---"
  SBATCH_DEPENDENCY="afterok:${STAGE1_IDS}" \
  MODELS="${MODELS}" \
  TASKS="${FOLLOWUP_TASKS}" \
  METHODS="reft_r1" \
  ARRAY_BY_METHOD=1 \
  SKIP_LOCALIZATION=1 \
  SKIP_EXISTING="${SKIP_EXISTING}" \
  REFRESH_CAUSAL="${REFRESH_CAUSAL}" \
  REFRESH_ENCODER_EVAL="${REFRESH_ENCODER_EVAL}" \
  ARRAY_THROTTLE="${ARRAY_THROTTLE}" \
  SLURM_PROFILE="${SLURM_PROFILE}" \
  OUTPUT_SUBDIR="${OUTPUT_SUBDIR}" \
  REFT_SET="${REFT_SET}" \
  REFT_MICRO_BATCH="${REFT_MICRO_BATCH}" \
  bash "${SCRIPT_DIR}/study_array.sh"
fi
