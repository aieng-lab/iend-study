#!/usr/bin/env bash
# Shared study runtime (Apptainer + conda + TRAIN_CMD). Sourced by study.sbatch.

set -euo pipefail

: "${USER_DIR:?USER_DIR must be set}"
: "${REPO_DIR:?REPO_DIR must be set}"
: "${CONDA_ENV_DIR:?CONDA_ENV_DIR must be set}"
: "${APPTAINER_IMAGE:?APPTAINER_IMAGE must be set}"
: "${TRAIN_CMD:?TRAIN_CMD must be set}"

mkdir -p "${SLURM_LOG_DIR}" "${TMPDIR}" "${HF_HOME}" "${TORCH_HOME}" "${XDG_CACHE_HOME}" "${LOCAL_BASE}"

if [[ ! -d "${APPTAINER_IMAGE}" && ! -f "${APPTAINER_IMAGE}" ]]; then
  echo "Apptainer image not found: ${APPTAINER_IMAGE}" >&2
  exit 1
fi

if [[ ! -d "${CONDA_ENV_DIR}" ]]; then
  echo "Conda environment not found: ${CONDA_ENV_DIR}" >&2
  exit 1
fi

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Repo dir: ${REPO_DIR}"
echo "Train command: ${TRAIN_CMD}"

export APPTAINERENV_HF_TOKEN="${HF_TOKEN:-}"
export APPTAINERENV_REFT_SET="${REFT_SET:-}"
export APPTAINERENV_REFT_MICRO_BATCH="${REFT_MICRO_BATCH:-}"
export APPTAINERENV_HUGGINGFACE_HUB_TOKEN="${HF_TOKEN:-}"

BIND_ARGS=(--bind "${USER_DIR}:${USER_DIR}" --bind "${REPO_DIR}:/workspace")
if [[ -n "${GRADIEND_REPO_DIR:-}" && -d "${GRADIEND_REPO_DIR}" ]]; then
  BIND_ARGS+=(--bind "${GRADIEND_REPO_DIR}:${GRADIEND_REPO_DIR}")
fi
BIND_ARGS+=(--bind "${TMPDIR}:${TMPDIR}")

NV_ARGS=()
if [[ "${APPTAINER_NV:-1}" != "0" ]]; then
  NV_ARGS+=(--nv)
fi

# The study binds its shared storage explicitly and sets HOME inside the
# container.  Avoid Apptainer's redundant automatic host-home mount: on skadi
# that mount fails during container creation because /home/USER is an
# automount/symlink-backed path.
apptainer exec --no-home "${NV_ARGS[@]}" \
  "${BIND_ARGS[@]}" \
  --pwd /workspace \
  "${APPTAINER_IMAGE}" \
  bash -lc '
set -euo pipefail
# Stage timing: every line is prefixed with wall clock and seconds since the container shell started, so a slow
# job log shows which startup stage (conda, imports, CUDA init, ...) costs the minutes.
ts() { printf "[startup %s +%ss] %s
" "$(date +%T)" "$SECONDS" "$*"; }
ts "container shell up"

export HOME="'"${CONDA_HOME}"'"
export CONDA_PKGS_DIRS="'"${CONDA_PKGS_DIR}"'"
export CONDA_ENVS_DIRS="$(dirname "'"${CONDA_ENV_DIR}"'")"
export HF_HOME="'"${HF_HOME}"'"
export HF_HUB_DISABLE_XET="'"${HF_HUB_DISABLE_XET:-1}"'"
export TORCH_HOME="'"${TORCH_HOME}"'"
export XDG_CACHE_HOME="'"${XDG_CACHE_HOME}"'"
export TMPDIR="'"${TMPDIR}"'"
# Native crashes (segfault/abort in CUDA, NCCL, tokenizers) print a Python-level stack trace instead of
# vanishing: 4328879_1 / 4331467_0 died with exit 122 / 120 and no traceback at all.
export PYTHONFAULTHANDLER=1
export PYTHONPATH="'"${GRADIEND_REPO_DIR:-}"':${PYTHONPATH:-}"

unset TRANSFORMERS_CACHE SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE

set +u
source /opt/miniconda3/etc/profile.d/conda.sh
set -u
conda activate "'"${CONDA_ENV_DIR}"'"
ts "conda env activated"

# Triton needs a C compiler when it JIT-compiles GPU kernels. The AxBench
# installer supplies this compiler in its dedicated conda prefix; leave other
# environments unchanged and honor an explicitly supplied CC.
if [[ -z "${CC:-}" && -x "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc" ]]; then
  export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
fi

# Torch must work before anything else (sae_lens imports torch).
if ! python -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda)" ; then
  echo "ERROR: torch import failed in ${CONDA_ENV_DIR}." >&2
  echo "Typical cause: NCCL mismatch (undefined symbol ncclCommResume)." >&2
  echo "Fix the env once (do not pip-install torch from a Slurm job):" >&2
  echo "  python -m pip install --force-reinstall \"nvidia-nccl-cu12\"" >&2
  echo "  # or reinstall the cluster-matched torch CUDA wheel" >&2
  exit 1
fi
ts "torch imported"

# A GPU job must really have a working GPU. A node with lost GPUs (viserion, 2026-10-13) used to let torch fall
# back to the CPU silently; fail within seconds instead. SKIP_CUDA_CHECK=1 disables this.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" && "${SKIP_CUDA_CHECK:-0}" != "1" ]]; then
  if [[ -f slurm/cuda_check.py ]]; then
    # timeout: a GPU call that hangs must fail the job, not hold the GPU until the 48 h limit. 300 s because a
    # cold start on a slow node can take minutes before the check even runs (viserion needed ~4 min in total).
    if ! timeout 300 python slurm/cuda_check.py ; then
      echo "ERROR: CUDA is not usable (or hung) on $(hostname) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}); failing instead of falling back to the CPU." >&2
      exit 1
    fi
  else
    echo "WARNING: slurm/cuda_check.py not found; skipping the CUDA health check (sync the repo)." >&2
  fi
fi
ts "cuda check done"

# Install sae-lens only if missing. --no-deps so pip cannot upgrade/break torch/NCCL.
# The check reads the package metadata instead of importing sae_lens: the import alone takes ~100 s (measured on
# viserion, 2026-10-19) and only SAE jobs use it (sae_eval.py imports it lazily), so a version check must not pay it.
if SAE_LENS_VERSION="$(python -c "import importlib.metadata as m; print(m.version(\"sae-lens\"))" 2>/dev/null)"; then
  echo "sae_lens ${SAE_LENS_VERSION} (installed; imported lazily by SAE jobs only)"
else
  echo "sae-lens missing; installing with --no-deps (will not touch torch) …"
  python -m pip install --no-cache-dir --no-deps "sae-lens>=5.0" || true
  if SAE_LENS_VERSION="$(python -c "import importlib.metadata as m; print(m.version(\"sae-lens\"))" 2>/dev/null)"; then
    echo "sae_lens ${SAE_LENS_VERSION}"
  else
    echo "WARNING: sae_lens still not installed; SAE baselines will fail until the env is fixed." >&2
  fi
fi
ts "sae_lens checked"

SSL_CERT_FILE="$(python - <<PY
import certifi
print(certifi.where())
PY
)"
export SSL_CERT_FILE REQUESTS_CA_BUNDLE="${SSL_CERT_FILE}" CURL_CA_BUNDLE="${SSL_CERT_FILE}"
ts "certifi resolved"

cd /workspace
if [[ -n "${REFT_SET:-}" && "${TRAIN_CMD}" == *"run_study.py"* && "${TRAIN_CMD}" != *"--reft-set"* ]]; then
  for item in ${REFT_SET//,/ }; do
    TRAIN_CMD+=" --reft-set ${item}"
  done
fi
if [[ -n "${REFT_MICRO_BATCH:-}" && "${TRAIN_CMD}" == *"run_study.py"* && "${TRAIN_CMD}" != *"--reft-micro-batch"* ]]; then
  TRAIN_CMD+=" --reft-micro-batch ${REFT_MICRO_BATCH}"
fi
ts "starting command"
echo "Running: '"${TRAIN_CMD}"'"
eval "'"${TRAIN_CMD}"'"
ts "command finished"
'

echo "Job finished: $(date)"
