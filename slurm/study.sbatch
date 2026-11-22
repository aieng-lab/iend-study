#!/usr/bin/env bash
#SBATCH --job-name=sae-study
#SBATCH --chdir=/path/to/workdir
#SBATCH --output=/path/to/workdir/slurm-logs/slurm-%j.out
#SBATCH --error=/path/to/workdir/slurm-logs/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpumem.24gib&nvidiagpu"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --mail-user=jonathan.drechsel@uni-passau.de
#SBATCH --mail-type=FAIL

set -euo pipefail

CONFIG_FILE="${CONFIG_FILE:-/path/to/workdir/gradiend-sae/slurm/gradiend_sae.env.sh}"

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Config file not found: ${CONFIG_FILE}" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${CONFIG_FILE}"

RUN_SCRIPT="${SLURM_DIR}/study_run.sh"
if [[ ! -f "${RUN_SCRIPT}" ]]; then
  echo "Missing run script: ${RUN_SCRIPT}" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${RUN_SCRIPT}"
