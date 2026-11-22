"""Global LMS-protocol view: read ONE protocol's causal scores consistently everywhere.

A results.json can hold causal scores of two LMS protocols (see ``study.results_merge``): the current
entries/rows, and the superseded ones archived under ``raw.causal.by_method_lms_v<N>`` (sweeps) and
``archived_causal["lms_v<N>"]`` (method rows). Tables and plots must not mix them, so every loader applies
this view right after reading a payload.

Mode (env var ``STUDY_LMS_VIEW``, default ``v2``; or ``set_mode``):

* ``v2`` / ``v1``  - show ONLY that protocol. Entries/rows of the other protocol are replaced by their archived
  counterpart of the requested protocol when one exists, otherwise removed (their cells become missing, never
  silently the other protocol).
* ``raw``          - legacy behaviour: no filtering (a mixture, whatever is stored as current).

Unstamped entries/rows are protocol 1 (as everywhere in the study). The view never mutates its input.
"""

from __future__ import annotations

import copy
import os
import sys
from typing import Any, Dict, Optional

from study.results_merge import (
    ROW_CAUSAL_ARCHIVE_KEY,
    _row_has_causal_payload,
    causal_entry_lms_version,
    row_causal_lms_version,
)

ENV_VAR = "STUDY_LMS_VIEW"
DEFAULT_MODE = "v2"
MODES = ("v1", "v2", "raw")
VIEW_KEY = "_lms_view"

_mode_override: Optional[str] = None
_banner_printed = False
_totals: Dict[str, int] = {}


def normalize_mode(value: Any) -> str:
    text = str(value).strip().lower()
    if text in ("1", "lms_v1"):
        text = "v1"
    elif text in ("2", "lms_v2"):
        text = "v2"
    if text not in MODES:
        raise ValueError(f"unknown LMS view {value!r}; expected one of {MODES}")
    return text


def current_mode() -> str:
    """The active view: ``set_mode`` override, else ``$STUDY_LMS_VIEW``, else the default."""
    if _mode_override is not None:
        return _mode_override
    env = os.environ.get(ENV_VAR)
    return normalize_mode(env) if env else DEFAULT_MODE


def set_mode(mode: Optional[str]) -> None:
    """Override the view for this process (``None`` goes back to env/default)."""
    global _mode_override, _banner_printed
    _mode_override = None if mode is None else normalize_mode(mode)
    _banner_printed = False


def add_argument(parser) -> None:
    """Add ``--lms-view`` to an argparse parser; call ``apply_args(args)`` after parsing."""
    parser.add_argument(
        "--lms-view",
        choices=MODES,
        default=None,
        help=f"which LMS protocol's causal scores to read (default: ${ENV_VAR} or {DEFAULT_MODE}; "
        "raw = legacy mixture)",
    )


def apply_args(args) -> str:
    value = getattr(args, "lms_view", None)
    if value:
        set_mode(value)
    return current_mode()


def _version_key(version: int) -> str:
    return f"lms_v{int(version)}"


def _count(name: str, n: int = 1) -> None:
    _totals[name] = _totals.get(name, 0) + n


def _banner(mode: str) -> None:
    global _banner_printed
    if _banner_printed:
        return
    _banner_printed = True
    print(
        f"[lms-view] causal scores are read as '{mode}' "
        f"(${ENV_VAR}={os.environ.get(ENV_VAR) or '<unset, default ' + DEFAULT_MODE + '>'}; "
        "raw = legacy mixture). Cells without data of that protocol are missing, not filled from the other.",
        file=sys.stderr,
    )


def coverage_report() -> str:
    """One line with what the view kept / restored / removed in this process so far."""
    if not _totals:
        return "[lms-view] nothing loaded yet"
    keys = (
        "rows_causal",
        "rows_kept",
        "rows_restored_from_archive",
        "rows_causal_cleared",
        "rows_dropped",
        "entries_kept",
        "entries_restored_from_archive",
        "entries_dropped",
    )
    return "[lms-view] " + ", ".join(f"{k}={_totals.get(k, 0)}" for k in keys)


def _entries_for_version(raw_causal: Dict[str, Any], version: int) -> Dict[str, Any]:
    by_method = raw_causal.get("by_method") or {}
    out = {k: v for k, v in by_method.items() if causal_entry_lms_version(v) == version}
    kept = len(out)
    archive = raw_causal.get(f"by_method_{_version_key(version)}") or {}
    restored = 0
    for key, entry in archive.items():
        if key not in out:
            out[key] = entry
            restored += 1
    _count("entries_kept", kept)
    _count("entries_restored_from_archive", restored)
    _count("entries_dropped", len(by_method) - kept)
    return out


def _clear_row_causal(row: Dict[str, Any]) -> None:
    metrics = row.get("metrics")
    if isinstance(metrics, dict):
        for key in [k for k in metrics if str(k).startswith("causal_")]:
            metrics.pop(key, None)
    extras = row.get("extras")
    if isinstance(extras, dict):
        for key in ("causal", "causal_lms_curve"):
            extras.pop(key, None)


def _view_row(row: Any, version: int) -> Optional[Dict[str, Any]]:
    """The row as seen under ``version``; ``None`` if the row has nothing left to show."""
    if not isinstance(row, dict) or not _row_has_causal_payload(row):
        return row
    _count("rows_causal")
    if row_causal_lms_version(row) == version:
        _count("rows_kept")
        return row
    out = copy.deepcopy(row)
    snapshot = (out.get(ROW_CAUSAL_ARCHIVE_KEY) or {}).get(_version_key(version))
    _clear_row_causal(out)
    if isinstance(snapshot, dict) and (snapshot.get("metrics") or snapshot.get("extras")):
        out.setdefault("metrics", {}).update(copy.deepcopy(snapshot.get("metrics") or {}))
        if snapshot.get("extras"):
            out.setdefault("extras", {}).update(copy.deepcopy(snapshot["extras"]))
        _count("rows_restored_from_archive")
        return out
    metrics = out.get("metrics") or {}
    if metrics.get("readout_kind") == "causal_only":
        _count("rows_dropped")  # a causal-only row without data of this protocol carries nothing
        return None
    _count("rows_causal_cleared")
    return out


def apply_lms_view(payload: Any, mode: Optional[str] = None) -> Any:
    """Return ``payload`` as seen under the LMS view (never mutates the input)."""
    if not isinstance(payload, dict):
        return payload
    mode = current_mode() if mode is None else normalize_mode(mode)
    if mode == "raw":
        return payload
    _banner(mode)
    if (payload.get(VIEW_KEY) or {}).get("mode") == mode:
        return payload
    version = 2 if mode == "v2" else 1
    out = dict(payload)
    out[VIEW_KEY] = {"mode": mode}
    rows = payload.get("methods")
    if isinstance(rows, list):
        viewed = [_view_row(r, version) for r in rows]
        out["methods"] = [r for r in viewed if r is not None]
    raw = payload.get("raw")
    if isinstance(raw, dict) and isinstance(raw.get("causal"), dict):
        raw = dict(raw)
        causal = dict(raw["causal"])
        causal["by_method"] = _entries_for_version(causal, version)
        causal["lms_protocol_version"] = version
        raw["causal"] = causal
        out["raw"] = raw
    return out
