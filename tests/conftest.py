"""Keep a bare ``pytest`` invocation cheap on memory-constrained machines.

pytest imports *every* collected test file before applying ``-k``/``-m``
filters — so ``pytest -k "sae"`` still pays the full import cost of files
it will end up deselecting. Testing with PyTorch on the local dev machine
can easily exceed 2-16GB RAM and freeze the system.

Hard guardrail:
- Tests in ``_TORCH_HEAVY_TEST_FILES`` or tests that import ``torch`` are
  AUTOMATICALLY SKIPPED both during collection and direct invocation, unless
  ``GRADIEND_RUN_HEAVY_TESTS=1`` is explicitly passed in the environment.
- Run heavy model tests on ``workstation1`` via SSH instead!
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest

_TORCH_HEAVY_TEST_FILES = {
    "test_actiend_signal_scale_and_claim.py",
    "test_activation_protocol.py",
    "test_caa_neutral_tokens.py",
    "test_caa_padding_side.py",
    "test_caa_streaming_fit.py",
    "test_caga_deferred_reload.py",
    "test_caga_eval.py",
    "test_caga_task_shapes.py",
    "test_causal_base_stats_cache.py",
    "test_cga_eval.py",
    "test_cga_wiring.py",
    "test_clm_score_patch.py",
    "test_large_model_dtype_wiring.py",
    "test_lms_protocol_versioning.py",
    "test_neutral_protocol.py",
    "test_random_control_same_split.py",
    "test_reft_training_examples.py",
    "test_religion_report_fixes.py",
    "test_sae_causal_clamp.py",
    "test_supervised_iend_smoke.py",
}

_RUN_HEAVY = os.environ.get("GRADIEND_RUN_HEAVY_TESTS", "").strip().lower() in {
    "1",
    "true",
    "yes",
}

if not _RUN_HEAVY:
    collect_ignore_glob = list(_TORCH_HEAVY_TEST_FILES)
    print(
        f"tests/conftest.py: skipping {len(_TORCH_HEAVY_TEST_FILES)} torch-importing "
        "test file(s) (set GRADIEND_RUN_HEAVY_TESTS=1 or run on workstation1 to include them)",
        flush=True,
    )


def pytest_collection_modifyitems(config, items):
    """Hard safeguard: skip heavy/torch tests even when directly invoked by path."""
    if _RUN_HEAVY:
        return

    skip_marker = pytest.mark.skip(
        reason=(
            "BLOCKED: Local execution of PyTorch/model test is disabled on this laptop to prevent "
            "RAM exhaustion (>2GB) and system lockup. Run on workstation1 via ssh, or explicitly set "
            "GRADIEND_RUN_HEAVY_TESTS=1 if running on a machine with sufficient resources."
        )
    )

    for item in items:
        fspath = getattr(item, "fspath", None)
        file_name = Path(str(fspath)).name if fspath else ""
        is_heavy = file_name in _TORCH_HEAVY_TEST_FILES or item.get_closest_marker("heavy") is not None
        if not is_heavy and hasattr(item, "module") and item.module is not None:
            if "torch" in sys.modules and getattr(item.module, "torch", None) is not None:
                is_heavy = True
        if is_heavy:
            item.add_marker(skip_marker)
