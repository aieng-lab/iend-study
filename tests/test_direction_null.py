"""Reference distributions must follow the comparison dimensions and pooling."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.direction_null import mean_null_sd, mixture_interval, record_dimension


def test_mixed_model_mean_uses_weights_before_combining_variances():
    dims = [100, 400]
    assert mean_null_sd(dims) == pytest.approx(np.sqrt((1 / 100 + 1 / 400) / 4))
    assert mean_null_sd(dims, [0.25, 0.75]) == pytest.approx(np.sqrt(0.25**2 / 100 + 0.75**2 / 400))
    assert mean_null_sd(dims) != pytest.approx(1 / np.sqrt(np.mean(dims)))


def test_pooled_mixture_is_not_null_of_model_average():
    # d=3 is Uniform[-1,1]; the other component is concentrated near zero.
    low, high = mixture_interval([3, 10000])
    assert low == pytest.approx(-0.9, abs=1e-8)
    assert high == pytest.approx(0.9, abs=1e-8)
    assert high > 1.96 * mean_null_sd([3, 10000])


def test_equal_dimension_exact_uniform_interval():
    assert mixture_interval([3, 3, 3]) == pytest.approx((-0.95, 0.95))


def test_parameter_dimension_uses_pruned_support_not_hidden_width():
    row = {"pair": "gradiend-cga", "model": "m", "n_coords": 85055,
           "cos_W_plus_b_per_layer": {"1": 0.7}}
    assert record_dimension(row, {"m": 768}) == 85055
    del row["n_coords"]
    with pytest.raises(ValueError, match="retained-support"):
        record_dimension(row, {"m": 768})


def test_legacy_joint_activation_and_explicit_layer_dimensions():
    row = {"pair": "actiend-caa", "model": "m",
           "cos_W_plus_b_per_layer": {"1": 0.5, "3": 0.6}}
    assert record_dimension(row, {"m": 768}) == 1536
    row["n_coords_per_layer"] = {"1": 3, "3": 5}
    assert record_dimension(row, {"m": 768}) == 8
    assert record_dimension(row, {"m": 768}, layer="3") == 5
    row["n_coords_per_layer"] = {1: 3, 3: 5}
    assert record_dimension(row, {"m": 768}, layer="3") == 5
    with pytest.raises(ValueError, match="Missing dimension"):
        record_dimension(row, {"m": 768}, layer="2")


@pytest.mark.parametrize("bad", [0, 1, -3, 2048.0, True, None])
def test_invalid_dimensions_fail_instead_of_using_reference_default(bad):
    with pytest.raises(ValueError, match="integer dimension"):
        mixture_interval([bad])


def test_invalid_weighting_fails():
    with pytest.raises(ValueError, match="weights"):
        mean_null_sd([100, 200], [0.5, 0.6])
