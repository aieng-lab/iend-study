"""Automatic (methods x tasks [x models]) selection for complete-case headline scatters.

A complete-case figure shows only (model, task, method) cells from a block where EVERY shown method
has a complete Detection+Intervention row on EVERY shown task (and, for a pooled figure, for every
shown model). Adding a method removes the tasks it is missing on, adding a task removes the methods
missing on it, so the block is chosen by maximising the number of plotted cells::

    score = n_models * n_methods * n_tasks      (subject to minimum sizes)

This is an exact search (bitmask over method subsets, optionally over model subsets), not a
heuristic, and it is deterministic: ties go to more tasks, then more methods, then more models,
then the lexicographically smallest tuple. ``frontier`` returns the whole tradeoff curve (best task
set for every method-set size) so the choice can be audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

Cell = Tuple[str, str, str]  # (model, task, method)


@dataclass(frozen=True)
class Block:
    models: Tuple[str, ...]
    methods: Tuple[str, ...]
    tasks: Tuple[str, ...]

    @property
    def score(self) -> int:
        return len(self.models) * len(self.methods) * len(self.tasks)

    def key(self) -> tuple:
        # larger is better; the trailing tuples make the choice deterministic
        return (self.score, len(self.tasks), len(self.methods), len(self.models),
                tuple(-ord(c) for c in "|".join(self.methods + self.tasks + self.models)))


@dataclass
class Selection:
    best: Optional[Block]
    dropped_models: Tuple[str, ...] = ()
    frontier: List[Block] = field(default_factory=list)
    reason: str = ""


def _masks(
    present: Set[Cell], models: Sequence[str], tasks: Sequence[str], methods: Sequence[str]
) -> Dict[Tuple[str, str], int]:
    """(model, method) -> bitmask over ``tasks`` where the cell is present."""
    out: Dict[Tuple[str, str], int] = {}
    for model in models:
        for method in methods:
            mask = 0
            for i, task in enumerate(tasks):
                if (model, task, method) in present:
                    mask |= 1 << i
            out[(model, method)] = mask
    return out


def _best_methods_for(
    models: Sequence[str],
    tasks: Sequence[str],
    methods: Sequence[str],
    masks: Mapping[Tuple[str, str], int],
    *,
    min_methods: int,
    min_tasks: int,
    collect_frontier: bool,
) -> Tuple[Optional[Block], Dict[int, Block]]:
    n = len(methods)
    per_method = []
    for method in methods:
        mask = (1 << len(tasks)) - 1
        for model in models:
            mask &= masks[(model, method)]
        per_method.append(mask)
    full = (1 << len(tasks)) - 1
    tmask = [0] * (1 << n)
    tmask[0] = full
    best: Optional[Block] = None
    frontier: Dict[int, Block] = {}
    for subset in range(1, 1 << n):
        low = subset & -subset
        tmask[subset] = tmask[subset ^ low] & per_method[low.bit_length() - 1]
        size = bin(subset).count("1")
        count = bin(tmask[subset]).count("1")
        if size < min_methods or count < min_tasks:
            continue
        cand = Block(
            tuple(models),
            tuple(methods[i] for i in range(n) if subset >> i & 1),
            tuple(tasks[i] for i in range(len(tasks)) if tmask[subset] >> i & 1),
        )
        if best is None or cand.key() > best.key():
            best = cand
        if collect_frontier:
            old = frontier.get(size)
            if old is None or cand.key() > old.key():
                frontier[size] = cand
    return best, frontier


def select_complete_case(
    present: Iterable[Cell],
    *,
    models: Sequence[str],
    tasks: Sequence[str],
    methods: Sequence[str],
    min_methods: int = 4,
    min_tasks: int = 3,
    min_models: int = 1,
    joint: bool = True,
    collect_frontier: bool = False,
) -> Selection:
    """Best complete block over ``models`` (all shown together when ``joint``).

    ``present`` holds the (model, task, method) cells that have a complete Detection+Intervention row;
    cells that are not applicable must simply not be offered as ``methods``/``tasks`` by the caller.
    With ``joint=False`` this is the single-model problem and ``models`` must have one entry.
    """
    present = set(present)
    models = list(models)
    tasks = list(tasks)
    methods = list(methods)
    if not models or not tasks or len(methods) < min_methods:
        return Selection(None, reason="nothing to select from")
    masks = _masks(present, models, tasks, methods)
    best: Optional[Block] = None
    best_frontier: Dict[int, Block] = {}
    if joint and len(models) > 1:
        # subsets of models, largest first; score already multiplies by the model count
        for r in range(len(models), max(min_models, 1) - 1, -1):
            for subset in combinations(models, r):
                cand, front = _best_methods_for(
                    subset, tasks, methods, masks,
                    min_methods=min_methods, min_tasks=min_tasks, collect_frontier=False,
                )
                if cand is not None and (best is None or cand.key() > best.key()):
                    best = cand
        if best is not None and collect_frontier:
            _, best_frontier = _best_methods_for(
                best.models, tasks, methods, masks,
                min_methods=min_methods, min_tasks=min_tasks, collect_frontier=True,
            )
    else:
        best, best_frontier = _best_methods_for(
            models[:1] if not joint else models, tasks, methods, masks,
            min_methods=min_methods, min_tasks=min_tasks, collect_frontier=collect_frontier,
        )
    if best is None:
        return Selection(None, reason=f"no block with >= {min_methods} methods and >= {min_tasks} tasks")
    dropped = tuple(m for m in models if m not in best.models)
    return Selection(best, dropped_models=dropped, frontier=[best_frontier[k] for k in sorted(best_frontier)])
