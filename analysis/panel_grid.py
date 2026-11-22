"""Grid shape for one-panel-per-model figures (no hard-coded model count)."""

from __future__ import annotations

from typing import List, Tuple

MAX_COLS = 5


def model_grid(n_panels: int, max_cols: int = MAX_COLS) -> Tuple[int, int]:
    """(rows, cols) for ``n_panels`` panels: one row up to ``max_cols``, otherwise the grid with the fewest empty cells.

    Candidates have at most ``max_cols`` columns and at least as many columns as rows.  Ties go to fewer rows, then
    to the wider grid, so 6 -> 2x3, 7 -> 2x4, 9 -> 3x3, 10 -> 2x5, 11 -> 3x4, 14 -> 3x5.
    """
    if n_panels < 1:
        raise ValueError(f"need at least one panel, got {n_panels}")
    if n_panels <= max_cols:
        return 1, n_panels
    best = None
    for rows in range(2, n_panels + 1):
        cols = -(-n_panels // rows)  # ceil
        if cols > max_cols or cols < rows:
            continue
        key = (rows * cols - n_panels, rows, -cols)
        if best is None or key < best[0]:
            best = (key, rows, cols)
    if best is None:  # more panels than a max_cols-wide square grid holds: grow the rows
        rows = -(-n_panels // max_cols)
        return rows, max_cols
    return best[1], best[2]


def panel_axes(figure_axes, n_panels: int) -> List:
    """Row-major list of the first ``n_panels`` axes of a ``subplots(rows, cols, squeeze=False)`` array; hides the rest."""
    flat = [axis for row in figure_axes for axis in row]
    for axis in flat[n_panels:]:
        axis.set_visible(False)
    return flat[:n_panels]
