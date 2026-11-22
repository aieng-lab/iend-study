import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from analysis.panel_grid import model_grid, panel_axes


@pytest.mark.parametrize("n,expected", [
    (1, (1, 1)), (3, (1, 3)), (5, (1, 5)), (6, (2, 3)), (7, (2, 4)), (8, (2, 4)), (9, (3, 3)), (10, (2, 5)),
    (11, (3, 4)), (12, (3, 4)), (13, (3, 5)), (14, (3, 5)), (15, (3, 5)), (16, (4, 4)),
])
def test_grid_shape(n, expected):
    rows, cols = model_grid(n)
    assert (rows, cols) == expected
    assert rows * cols >= n and cols <= 5


def test_large_counts_grow_rows_not_columns():
    rows, cols = model_grid(23)
    assert cols <= 5 and rows * cols >= 23


def test_unused_axes_are_hidden():
    rows, cols = model_grid(7)
    _fig, axes = plt.subplots(rows, cols, squeeze=False)
    used = panel_axes(axes, 7)
    assert len(used) == 7 and all(a.get_visible() for a in used)
    assert [a.get_visible() for row in axes for a in row].count(False) == rows * cols - 7
    plt.close("all")


def test_no_panels_is_an_error():
    with pytest.raises(ValueError):
        model_grid(0)
