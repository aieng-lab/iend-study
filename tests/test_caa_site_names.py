import pytest

from caa_eval import site_names_for_layers


def test_subset_of_layers_is_matched_by_block_index_not_position():
    sites = [f"layers.{i}" for i in range(32)]
    assert site_names_for_layers(sites, [7, 15, 23]) == ["layers.7", "layers.15", "layers.23"]


def test_multimodal_and_gpt2_names_and_requested_order():
    assert site_names_for_layers([f"language_model.layers.{i}" for i in range(4)], [2, 0]) == [
        "language_model.layers.2", "language_model.layers.0"]
    assert site_names_for_layers([f"transformer.h.{i}" for i in range(12)], [0, 1]) == [
        "transformer.h.0", "transformer.h.1"]


def test_all_layers_keep_their_old_positional_result():
    sites = [f"model.layers.{i}" for i in range(5)]
    assert site_names_for_layers(sites, range(5)) == sites


def test_unhooked_layer_raises():
    with pytest.raises(ValueError, match="not hooked"):
        site_names_for_layers(["layers.0", "layers.1"], [1, 9])
