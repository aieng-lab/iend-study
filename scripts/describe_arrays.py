#!/usr/bin/env python
"""Say what each study_array.sh array job computes, from Slurm accounting + the submit job table.

``slurm/study_array.sh`` writes ``runs/_submit/<YYYYMMDD_HHMMSS_pid>/job_table.json`` (one row per array index:
model, task, method) and submits one array job per Slurm profile group. A pending array has no log yet, but its
index set is in ``sacct`` (``4588026_[2-26:2%8]``) and its submit time names the table, so the cells are
recoverable without any task having started.

  python scripts/describe_arrays.py 4588026 4588027 4562113          # on the cluster, in the repo dir
  python scripts/describe_arrays.py --user $USER                      # every array of mine in the queue
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SUBMIT_DIR_RE = re.compile(r"^(\d{8})_(\d{6})_")


def is_truncated(job_field: str) -> bool:
    """Slurm abbreviates a long pending-array spec with ``...`` (and drops the closing bracket)."""
    return "..." in job_field


def parse_indices(job_field: str) -> List[int]:
    """Array indices named by a ``sacct`` JobID field: ``123_5``, ``123_[2-26:2%8]``, ``123_[0-3,7]``.

    A spec that Slurm cut short (``123_[3-101:7%8...``) yields the parts that are complete; check
    :func:`is_truncated` to know that the list is partial.
    """
    field = job_field.strip()
    m = re.match(r"^\d+_(\[(.*?)(\]|\.\.\.)?|(\d+))(\.\w+)?$", field)
    if not m:
        return []
    if m.group(4) is not None:
        return [int(m.group(4))]
    spec = m.group(2).split("%")[0].rstrip(",")
    out: List[int] = []
    for part in spec.split(","):
        if not re.fullmatch(r"\d+(-\d+)?(:\d+)?", part):
            continue  # the piece the truncation cut in half
        body, _, step = part.partition(":")
        lo, _, hi = body.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1, int(step or 1)))
    return out


def find_submit_dir(root: Path, submitted: datetime, window_min: int = 20) -> Optional[Path]:
    """The newest submit dir created at or before ``submitted`` (within ``window_min`` minutes)."""
    best: Optional[Tuple[datetime, Path]] = None
    for d in root.iterdir() if root.is_dir() else []:
        m = SUBMIT_DIR_RE.match(d.name)
        if not m or not (d / "job_table.json").is_file():
            continue
        made = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        if timedelta(0) <= submitted - made <= timedelta(minutes=window_min) and (best is None or made > best[0]):
            best = (made, d)
    return best[1] if best else None


def summarise(rows: Sequence[Dict[str, str]]) -> str:
    by_model: Dict[str, Dict[str, set]] = collections.defaultdict(lambda: {"tasks": set(), "methods": set()})
    for r in rows:
        by_model[r["model"]]["tasks"].add(r["task"])
        by_model[r["model"]]["methods"].add(str(r.get("methods") or "(all)"))
    return "; ".join(
        f"{m}: {len(v['tasks'])} tasks x {','.join(sorted(v['methods']))}" for m, v in sorted(by_model.items())
    )


def sacct_rows(job_ids: Iterable[str]) -> List[List[str]]:
    out = subprocess.run(
        ["sacct", "-X", "-P", "-n", "-j", ",".join(job_ids), "-o", "JobID,Submit,State"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [line.split("|") for line in out.splitlines() if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*", help="array job ids")
    ap.add_argument("--user", help="describe every array of this user currently in the queue")
    ap.add_argument("--root", default="runs/_submit")
    args = ap.parse_args(argv)
    ids = list(args.jobs)
    if args.user:
        q = subprocess.run(["squeue", "-u", args.user, "-h", "-o", "%F"], capture_output=True, text=True).stdout
        ids += sorted({x for x in q.split() if x.isdigit()})
    if not ids:
        print("no job ids", file=sys.stderr)
        return 2
    by_job: Dict[str, List[List[str]]] = collections.defaultdict(list)
    for row in sacct_rows(ids):
        by_job[row[0].split("_")[0]].append(row)
    for jid in ids:
        rows = by_job.get(jid)
        if not rows:
            print(f"{jid}: unknown to sacct")
            continue
        submitted = datetime.fromisoformat(rows[0][1])
        sdir = find_submit_dir(Path(args.root), submitted)
        states = collections.Counter(r[2].split()[0] for r in rows)
        if sdir is None:
            print(f"{jid}: {dict(states)}; no matching submit dir under {args.root} for {submitted}")
            continue
        table = json.loads((sdir / "job_table.json").read_text(encoding="utf-8"))["jobs"]
        idx = sorted({i for r in rows for i in parse_indices(r[0])})
        cells = [table[i] for i in idx if 0 <= i < len(table)]
        sub = {str(r.get("output_subdir") or "") for r in cells}
        partial = any(is_truncated(r[0]) for r in rows)
        print(f"{jid}: {len(idx)}{'+' if partial else ''} tasks, states {dict(states)}, table {sdir.name}"
              + (f", subdir {','.join(sorted(sub))}" if sub != {""} else "")
              + (" (Slurm truncated the pending index list; the tasks shown are the visible ones)" if partial else ""))
        print(f"    {summarise(cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
