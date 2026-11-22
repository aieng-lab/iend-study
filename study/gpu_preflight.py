"""Fail fast when Slurm granted a GPU but CUDA is unusable on the node.

A node whose driver is broken makes ``torch.cuda.is_available()`` return False (the only trace is
``UserWarning: CUDA initialization: CUDA unknown error`` on stderr). Every device choice in the study
(``"cuda" if torch.cuda.is_available() else "cpu"``) then silently falls back to the CPU and a job that
should take minutes runs for days (270M SAE feature selection: 4.5 h per layer instead of 40 s).
"""

from __future__ import annotations

import os
import socket
from typing import Callable, Mapping, Optional

# Set by Slurm's gres plugin when a GPU was allocated to the job/step.
_GPU_COUNT_VARS = ("SLURM_GPUS_ON_NODE", "SLURM_GPUS", "SLURM_GPUS_PER_NODE")
_GPU_LIST_VARS = ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS")
OPT_OUT = "ALLOW_CPU_FALLBACK"


_NO_GPU_VALUES = ("", "-1", "nodevfiles", "void")


def gpu_allocated(env: Mapping[str, str]) -> bool:
    visible = str(env.get("CUDA_VISIBLE_DEVICES", "")).strip().lower()
    if visible not in _NO_GPU_VALUES:
        return True  # a GPU was handed to this process (Slurm gres, or set by hand); "" hides GPUs on purpose
    for var in _GPU_LIST_VARS:
        if str(env.get(var, "")).strip():
            return True
    for var in _GPU_COUNT_VARS:
        value = str(env.get(var, "")).strip().split(":")[-1]
        if value.isdigit() and int(value) > 0:
            return True
    return False


def assert_cuda_if_gpu_allocated(
    env: Optional[Mapping[str, str]] = None,
    cuda_available: Optional[Callable[[], bool]] = None,
) -> None:
    """Raise ``RuntimeError`` when a GPU was allocated but torch cannot use CUDA."""
    env = os.environ if env is None else env
    if str(env.get(OPT_OUT, "")).strip() in ("1", "true", "True"):
        return
    if not gpu_allocated(env):
        return
    if cuda_available is None:
        import torch

        cuda_available = torch.cuda.is_available
    if cuda_available():
        return
    host = env.get("SLURMD_NODENAME") or socket.gethostname()
    raise RuntimeError(
        f"Slurm allocated a GPU on {host} (CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')!r}, "
        f"SLURM_JOB_GPUS={env.get('SLURM_JOB_GPUS')!r}) but torch.cuda.is_available() is False, so the study "
        f"would silently run on the CPU. Refusing to start. Resubmit this task on a healthy node, e.g. "
        f"SBATCH_EXCLUDE={host} (set {OPT_OUT}=1 only for a deliberate CPU run)."
    )
