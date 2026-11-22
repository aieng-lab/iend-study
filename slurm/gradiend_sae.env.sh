#!/usr/bin/env bash

# Study-repo Slurm env (mirrors gradiend/slurm/gradiend.env.sh).
# The study repo lives at ${USER_DIR}/gradiend-sae, so USER_DIR (the base dir for
# conda, caches, logs, ...) defaults to the parent of this checkout. No user
# name is hard-coded; export USER_DIR to override.
: "${USER_DIR:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${REPO_URL:=}"
: "${REPO_DIR:=${USER_DIR}/gradiend-sae}"
: "${GRADIEND_REPO_DIR:=${USER_DIR}/gradiend}"
: "${DATASET_DIR:=${USER_DIR}/datasets}"

: "${SIF_DIR:=${USER_DIR}/apptainer/images}"
: "${MINICONDA_IMAGE:=docker://anaconda/miniconda:26.3.2}"
: "${APPTAINER_IMAGE:=${SIF_DIR}/miniconda-26.3.2-sandbox}"

: "${CONDA_HOME:=${USER_DIR}/conda-home}"
: "${CONDA_ENV_DIR:=${USER_DIR}/conda-envs/gradiend}"
: "${CONDA_PKGS_DIR:=${USER_DIR}/conda-pkgs}"
: "${PYTHON_VERSION:=3.11}"

: "${HF_TOKEN_FILE:=${USER_DIR}/hf_token.txt}"
if [[ -z "${HF_TOKEN:-}" && -f "${HF_TOKEN_FILE}" ]]; then
  HF_TOKEN="$(tr -d '[:space:]' < "${HF_TOKEN_FILE}")"
fi

: "${HF_HOME:=${USER_DIR}/hf-cache}"
: "${HF_HUB_DISABLE_XET:=1}"
: "${TORCH_HOME:=${USER_DIR}/torch-cache}"
: "${XDG_CACHE_HOME:=${USER_DIR}/cache}"
: "${TMPDIR:=${USER_DIR}/tmp}"

: "${SLURM_LOG_DIR:=${USER_DIR}/slurm-logs}"
# Failure notifications go here. Every submit wrapper validates it (require_mail_user) and refuses to
# submit with a placeholder such as you@example.org, so a failed job can never go unreported.
: "${SBATCH_MAIL_USER:=jonathan.drechsel@uni-passau.de}"
: "${SBATCH_MAIL_TYPE:=FAIL}"
: "${LOCAL_BASE:=${USER_DIR}/local}"
: "${SLURM_DIR:=${REPO_DIR}/slurm}"
# Nodes that GPU jobs must never run on (comma list, passed as sbatch --exclude). viserion: excluded 2026-10-13 to
# 2026-10-19 ("GPU is lost" in NVML, torch fell back to the CPU), allowed again on 2026-10-19, and broken AGAIN on
# 2026-10-20/21 (array 4588023: "slurmstepd-viserion: error: Failed to get device handle for GPU 0: Unknown Error",
# tasks dead after 5 s, others "CUDA error: unknown error" after hours). Excluded again. slurm/study_run.sh runs
# slurm/cuda_check.py and fails fast, but a lost GPU still wastes every slot it is handed to. Remove it here only
# rhaegal: had no usable CUDA in the container on 2026-10-23 (281 tasks dead after 5 s); excluded for a day, passed
# slurm/cuda_check.py on 2026-10-24 and is the only open gpumem.80gib node (kuat2, starforge draining), so allowed again.
# after the admins confirm the node (test: `srun -p gpu -w viserion --gres=gpu:1 nvidia-smi -L`).
# skadi: ran jobs fine until 2026-11-03 00:27, then 7 of 7 jobs failed (CUDA index assertion / identical encoder outputs) while
# every job on corellia (9) and deathstar (4) succeeded. Preflight passes there, the fault shows mid-run. Excluded until checked.
: "${SLURM_EXCLUDE_NODES=viserion,skadi}"

: "${TRAIN_CMD:=python run_study.py --model pythia-70m-deduped --task gender_en}"

export USER_DIR REPO_URL REPO_DIR GRADIEND_REPO_DIR DATASET_DIR
export SIF_DIR MINICONDA_IMAGE APPTAINER_IMAGE
export CONDA_HOME CONDA_ENV_DIR CONDA_PKGS_DIR PYTHON_VERSION
export HF_TOKEN HF_TOKEN_FILE HF_HOME HF_HUB_DISABLE_XET TORCH_HOME XDG_CACHE_HOME TMPDIR
export SLURM_LOG_DIR LOCAL_BASE SLURM_DIR TRAIN_CMD SBATCH_MAIL_USER SBATCH_MAIL_TYPE SLURM_EXCLUDE_NODES

# Validate SBATCH_MAIL_USER and fill MAIL_ARGS (passed to every sbatch call). Exits on a missing,
# malformed or placeholder address (example.org/com/net, you@..., user@...).
require_mail_user() {
  local mail="${SBATCH_MAIL_USER:-}"
  local lower="${mail,,}"
  if [[ ! "${mail}" =~ ^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$ ]] \
     || [[ "${lower}" =~ @(.*\.)?example\.(org|com|net)$ ]] \
     || [[ "${lower}" =~ ^(you|user|your\.name|name)@ ]]; then
    echo "Refusing to submit: SBATCH_MAIL_USER=${mail@Q} is not a real mail address (placeholder or malformed)." >&2
    echo "Set SBATCH_MAIL_USER in slurm/gradiend_sae.env.sh or the environment." >&2
    exit 1
  fi
  MAIL_ARGS=(--mail-user="${mail}" --mail-type="${SBATCH_MAIL_TYPE:-FAIL}")
}
