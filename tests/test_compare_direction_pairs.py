"""CPU-only synthetic checks for scripts/compare_iend_caa_direction.py (all three signal pairs)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_SPEC = importlib.util.spec_from_file_location(
    "compare_dirs", Path(__file__).resolve().parents[1] / "scripts" / "compare_iend_caa_direction.py")
cmp_ = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cmp_)

RNG = np.random.default_rng(0)


def _write_art(art: Path, w, b=None, *, source="both", target="diff", enc=None, blocks=None):
    """Tiny checkpoint: decoder weight [D,1] (+ bias [D]), gradiend_context.json, optional mapping in config.json."""
    m = art / "model"
    m.mkdir(parents=True)
    sd = {"gradiend.decoder.0.linear.weight": torch.tensor(np.asarray(w, dtype=np.float32)).reshape(-1, 1)}
    if b is not None:
        sd["gradiend.decoder.0.linear.bias"] = torch.tensor(np.asarray(b, dtype=np.float32))
    torch.save(sd, m / "pytorch_model.bin")
    (m / "gradiend_context.json").write_text(json.dumps(
        {"source": source, "target": target, "feature_class_encoding_direction": enc or {"A": 1.0}}))
    if blocks is not None:
        param_map, idx = [], {}
        for i, (name, shape, pos) in enumerate(blocks):
            e = {"name": name, "shape": list(shape), "repr": "all" if pos is None else "indices"}
            if pos is not None:
                e["key"] = f"L{i}"
                idx[f"L{i}"] = torch.tensor(pos, dtype=torch.int64)
            param_map.append(e)
        mapping = {"mode": "mixed", "param_map": param_map}
        if idx:
            torch.save(idx, m / "mapping_indices.pth")
            mapping["indices_file"] = "mapping_indices.pth"
        (m / "config.json").write_text(json.dumps({"mapping": mapping}))


# ------------------------------------------------------------------ sign logic

@pytest.mark.parametrize("source,expected", [("both", -1.0), ("factual", -1.0), ("alternative", 1.0)])
def test_gradient_sign(source, expected):
    assert cmp_.feature_factor(1.0, source, "diff", "gradient") == expected
    assert cmp_.feature_factor(-1.0, source, "diff", "gradient") == -expected


@pytest.mark.parametrize("source,expected", [("both", 1.0), ("alternative", -1.0)])
def test_activation_sign_is_negated_gradient_sign(source, expected):
    assert cmp_.feature_factor(1.0, source, "diff", "activation") == expected


def test_activation_requires_diff_target():
    with pytest.raises(ValueError):
        cmp_.feature_factor(1.0, "both", "factual", "activation")


def test_sign_matches_package_rule():
    src = pytest.importorskip("gradiend.model._source_target")
    for kind in ("gradient", "activation"):
        for source in ("both", "alternative", "factual"):
            for d in (1.0, -1.0):
                assert cmp_.feature_factor(d, source, "diff", kind) == \
                    src.intervention_feature_factor_from_encoding_direction(d, source, "diff", signal_kind=kind)


# ------------------------------------------------------------------ gradiend-cga / agiend-caga

def _tree(tmp_path, pair, *, l_source, l_sign, m_enc, dim=6, blocks=None, l_blocks=None, l_idx=None):
    """task dir with learned + mean artifacts; learned applied vector == l_sign * mean applied vector."""
    learned_b, mean_b, kind = cmp_.PAIRS[pair]
    base = tmp_path / "m" / "t"
    d = RNG.normal(size=dim)
    ff_m = cmp_.feature_factor(m_enc, "factual", "diff", "gradient")
    ff_l = cmp_.feature_factor(1.0, l_source, "diff", kind)
    w_l = l_sign * ff_m * d / ff_l
    if l_idx is not None:
        w_l = w_l[l_idx]
    _write_art(base / "artifacts" / f"{mean_b}__onepole__A", d, None, source="factual", enc={"A": m_enc}, blocks=blocks)
    _write_art(base / "artifacts" / f"{learned_b}__onepole__A", w_l, np.zeros_like(w_l), source=l_source,
               enc={"A": 1.0}, blocks=l_blocks if l_blocks is not None else blocks)
    return base


@pytest.mark.parametrize("pair", ["gradiend-cga", "agiend-caga"])
@pytest.mark.parametrize("l_source", ["both", "alternative"])
@pytest.mark.parametrize("m_enc", [1.0, -1.0])
def test_identical_direction_cos_plus_one_and_flipped_minus_one(tmp_path, pair, l_source, m_enc):
    base = _tree(tmp_path, pair, l_source=l_source, l_sign=1.0, m_enc=m_enc)
    (row,) = cmp_.rows_artifact_pair(pair, base, "m", "t")
    assert row["cos_W"] == pytest.approx(1.0, abs=1e-5) and row["cos_W_plus_b"] == pytest.approx(1.0, abs=1e-5)
    flipped = _tree(tmp_path / "f", pair, l_source=l_source, l_sign=-1.0, m_enc=m_enc)
    (row,) = cmp_.rows_artifact_pair(pair, flipped, "m", "t")
    assert row["cos_W_plus_b"] == pytest.approx(-1.0, abs=1e-5)


def test_pair_artifact_both_classes_cos_plus_one(tmp_path):
    """Pairwise artifact: opposite encoding directions flip ff for the two classes on BOTH sides alike."""
    base = tmp_path / "m" / "t"
    d = RNG.normal(size=5)
    enc = {"A": 1.0, "B": -1.0}
    _write_art(base / "artifacts" / "cga__pair__A-B", d, None, source="factual", enc=enc)
    _write_art(base / "artifacts" / "gradiend__pair__A-B", d, np.zeros(5), source="both", enc=enc)  # W = d: ff_both = ff_factual
    rows = cmp_.rows_artifact_pair("gradiend-cga", base, "m", "t")
    assert sorted(r["class"] for r in rows) == ["A", "B"]
    assert all(r["cos_W_plus_b"] == pytest.approx(1.0, abs=1e-5) for r in rows)


def test_mean_context_source_is_ignored(tmp_path):
    """Legacy CGA checkpoints carry the trainer's source; the estimator's orientation is always 'factual'."""
    base = _tree(tmp_path, "gradiend-cga", l_source="both", l_sign=1.0, m_enc=1.0)
    ctx = base / "artifacts" / "cga__onepole__A" / "model" / "gradiend_context.json"
    c = json.loads(ctx.read_text()); c["source"] = "alternative"; ctx.write_text(json.dumps(c))
    (row,) = cmp_.rows_artifact_pair("gradiend-cga", base, "m", "t")
    assert row["cos_W_plus_b"] == pytest.approx(1.0, abs=1e-5)


def test_missing_counterpart_raises(tmp_path):
    base = _tree(tmp_path, "gradiend-cga", l_source="both", l_sign=1.0, m_enc=1.0)
    import shutil
    shutil.rmtree(base / "artifacts" / "cga__onepole__A")
    with pytest.raises(FileNotFoundError):
        cmp_.rows_artifact_pair("gradiend-cga", base, "m", "t")


def test_dimension_mismatch_raises(tmp_path):
    base = _tree(tmp_path, "agiend-caga", l_source="both", l_sign=1.0, m_enc=1.0)
    art = base / "artifacts" / "agiend__onepole__A"
    import shutil
    shutil.rmtree(art)
    _write_art(art, np.ones(4), np.zeros(4), source="both", enc={"A": 1.0})   # 4 vs 6, no mapping
    with pytest.raises(ValueError, match="has shape"):
        cmp_.rows_artifact_pair("agiend-caga", base, "m", "t")


def test_pruned_learned_support_is_compared_on_its_support(tmp_path):
    idx = np.array([1, 3, 4])
    full = [("p", (6,), None)]
    pruned = [("p", (6,), idx)]
    base = _tree(tmp_path, "gradiend-cga", l_source="both", l_sign=1.0, m_enc=1.0, blocks=full,
                 l_blocks=pruned, l_idx=idx)
    (row,) = cmp_.rows_artifact_pair("gradiend-cga", base, "m", "t")
    assert row["n_coords"] == 3 and 0.0 < row["mean_energy_on_support"] < 1.0
    assert row["cos_W_plus_b"] == pytest.approx(1.0, abs=1e-5)


def test_learned_support_outside_mean_support_raises(tmp_path):
    mean_blocks = [("p", (6,), np.array([0, 1, 2]))]
    learn_blocks = [("p", (6,), np.array([1, 3]))]
    base = tmp_path / "m" / "t"
    _write_art(base / "artifacts" / "cga__onepole__A", np.ones(3), None, source="factual", blocks=mean_blocks)
    _write_art(base / "artifacts" / "gradiend__onepole__A", np.ones(2), np.zeros(2), blocks=learn_blocks)
    with pytest.raises(ValueError, match="not contained"):
        cmp_.rows_artifact_pair("gradiend-cga", base, "m", "t")


def test_agiend_per_layer_cosines(tmp_path):
    blocks = [("activation:h.0", (3,), None), ("activation:h.1", (3,), None)]
    base = _tree(tmp_path, "agiend-caga", l_source="both", l_sign=1.0, m_enc=1.0, blocks=blocks)
    (row,) = cmp_.rows_artifact_pair("agiend-caga", base, "m", "t")
    assert set(row["cos_W_plus_b_per_layer"]) == {0, 1}
    assert row["n_coords_per_layer"] == {0: 3, 1: 3}
    assert all(v == pytest.approx(1.0, abs=1e-5) for v in row["cos_W_plus_b_per_layer"].values())


# ------------------------------------------------------------------ actiend-caa

def _caa_tree(tmp_path, *, hidden=3, n_layers=4, caa_layers=(1, 3), source="both", sign=1.0):
    base = tmp_path / "m" / "t"
    w = RNG.normal(size=hidden * n_layers)
    idx = np.concatenate([np.arange(L * hidden, (L + 1) * hidden) for L in caa_layers])
    s = cmp_.feature_factor(1.0, source, "diff", "activation")
    caa = sign * s * w[idx]     # CAA vector equal to the applied ACTIEND direction (up to sign)
    _write_art(base / "artifacts" / "actiend__onepole__A", w, np.zeros_like(w), source=source, enc={"A": 1.0})
    (base).mkdir(parents=True, exist_ok=True)
    (base / "results.json").write_text(json.dumps({"raw": {"caa": {"vectors": {"prediction": {
        "layers": list(caa_layers), "by_concat": {"one_pole:A": caa.tolist()}}}}}}))
    return base


@pytest.mark.parametrize("source", ["both", "alternative"])
def test_caa_subset_of_layers_alignment_and_sign(tmp_path, source):
    base = _caa_tree(tmp_path, source=source)
    (row,) = cmp_.rows_actiend_caa(base, "m", "t", "actiend", "prediction")
    assert row["pair"] == "actiend-caa"
    assert row["cos_W_plus_b"] == pytest.approx(1.0, abs=1e-5)
    assert set(row["cos_W_plus_b_per_layer"]) == {1, 3}
    assert row["n_coords"] == 6
    assert row["n_coords_per_layer"] == {1: 3, 3: 3}
    base = _caa_tree(tmp_path / "f", source=source, sign=-1.0)
    (row,) = cmp_.rows_actiend_caa(base, "m", "t", "actiend", "prediction")
    assert row["cos_W_plus_b"] == pytest.approx(-1.0, abs=1e-5)


def test_caa_dimension_mismatch_raises(tmp_path):
    base = _caa_tree(tmp_path)
    res = json.loads((base / "results.json").read_text())
    res["raw"]["caa"]["vectors"]["prediction"]["by_concat"]["one_pole:A"] = [1.0] * 5   # not divisible by 2 layers
    (base / "results.json").write_text(json.dumps(res))
    with pytest.raises(ValueError, match="cannot align"):
        cmp_.rows_actiend_caa(base, "m", "t", "actiend", "prediction")


def test_main_writes_one_file_per_pair(tmp_path):
    base = _caa_tree(tmp_path)
    for pair, (lb, mb, kind) in list(cmp_.PAIRS.items())[1:]:
        d = RNG.normal(size=4)
        _write_art(base / "artifacts" / f"{mb}__onepole__A", d, None, source="factual")
        _write_art(base / "artifacts" / f"{lb}__onepole__A", d, np.zeros(4), source="both")
    out = tmp_path / "out" / "m.json"
    assert cmp_.main(["--runs", str(tmp_path), "--model", "m", "--tasks", "t", "--out", str(out)]) == 0
    assert out.exists()
    assert (out.parent / "m__gradiend-cga.json").exists() and (out.parent / "m__agiend-caga.json").exists()
