"""How close is a learned encoder-decoder direction to the contrastive-mean direction of the SAME signal?

Reviewer question (RJeG Q3): learned (IEND) and contrastive-mean estimators work on the same signal, so their
intervention directions should be close -- are they? One pair per signal of the study's 3x2 grid:

    pair          signal               learned decoder   contrastive mean   mean stored in
    actiend-caa   activation value     ACTIEND           CAA                results.json raw.caa.vectors
    gradiend-cga  parameter gradient   GRADIEND          CGA                CGA artifact decoder (checkpoint)
    agiend-caga   activation gradient  AGIEND            CAGA               CAGA artifact decoder (checkpoint)

Reads only STORED results (no model, no GPU; runs on the slurm login node's python or locally):

    python scripts/compare_iend_caa_direction.py --runs runs --model gpt2-small --subdir suite_full2 \
        --tasks gender_en emotion ravel_continent --out runs/_direction_compare/gpt2-small.json [--pairs ...]

Output (``--out`` = ``X.json``): the activation pair keeps writing ``X.json`` (unchanged rows, plus a ``pair`` field);
the other pairs write ``X__gradiend-cga.json`` / ``X__agiend-caga.json`` next to it.

What is compared. For every learned artifact (pairwise ``<b>__pair__A-B`` or one-sided ``<b>__onepole__c``) and every
class c with a non-zero encoding direction, the INTERVENTION VECTOR the causal sweep applies at feature factor
ff_c: ``eff_c = ff_c * W + b`` (decoder ``dec(z) = b + W z``). The pieces reported: ``cos_W`` (``ff_c W``, bias
dropped), ``cos_W_plus_b`` (the full ``eff_c``), ``cos_b`` (bias alone vs the mean), ``|b|/|W|`` and a per-layer cosine.

The mean direction of class c:
  * CAA: the stored vector ``pair:A-B:c`` / ``one_pole:c`` (mean(c) - mean(rival)), added directly.
  * CGA / CAGA: closed form ``delta = sum label*(grad factual - grad alternative) / sum label^2`` (label +1 for the
    positive pole), installed into the decoder of a latent_dim=1 checkpoint with the bias zeroed
    (``cga_eval.install_cga_direction``; ``caga_eval`` reuses it). The checkpoint decoder IS the stored mean, so it is
    read from the sibling artifact ``<cga|caga>__<same kind>__<same key>``. Its applied vector is
    ``ff_c * delta`` with ff_c computed for source='factual', target='diff' (``cga_eval.set_cga_direction_semantics``;
    the context's ``source`` is the trainer's and is ignored for these artifacts).

SIGN. ff_c is the package's rule (``gradiend.model._source_target.intervention_feature_factor_from_encoding_direction``),
re-stated in ``feature_factor`` so no package import is needed: gradient kinds use ``-dir`` (``+dir`` for
source='alternative'); activation kind is the negation of that (target must be 'diff'). ACTIEND is 'activation'; GRADIEND,
CGA, CAGA and AGIEND are all 'gradient' (``resolve_model_signal_kind`` maps ``activation_gradient`` to gradient
semantics). The CAA vector needs no factor: it is already the direction added when strengthening c.

ALIGNMENT. Vectors are aligned by (parameter/site name, flat position) from ``config.json['mapping']`` of each
checkpoint. CGA is unpruned while GRADIEND is pre/post-pruned: the learned support must then be contained in the mean's
support and the comparison is made on the LEARNED support (reported: ``n_coords``, ``mean_energy_on_support``). A learned
coordinate missing in the mean, a different shape, or (activation gradient) different sites raises with the shapes.
ACTIEND vs CAA keeps the old rule: CAA may store only some layers (decoder block i = layer i).

Fails fast on any missing artifact or unrecognised layout instead of guessing.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

# pair name -> (learned backend, mean backend, signal kind of both estimators for the sign rule)
PAIRS = {
    "actiend-caa": ("actiend", "caa", "activation"),
    "gradiend-cga": ("gradiend", "cga", "gradient"),
    "agiend-caga": ("agiend", "caga", "gradient"),
}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a64), np.linalg.norm(b64)
    return float(a64 @ b64 / (na * nb)) if na > 1e-12 and nb > 1e-12 else float("nan")


def _load_state(model_dir: Path, *, only_decoder: bool = False) -> dict:
    st, pt = model_dir / "model.safetensors", model_dir / "pytorch_model.bin"
    if st.exists():
        from safetensors import safe_open   # stream only needed keys; avoids loading encoder.weight into 8G RAM
        out = {}
        with safe_open(str(st), framework="pt", device="cpu") as f:
            for k in f.keys():
                if only_decoder and "decoder" not in k:
                    continue
                out[k] = f.get_tensor(k).float().numpy()
        return out
    if pt.exists():
        import torch
        sd = torch.load(pt, map_location="cpu")
        return {k: v.float().numpy() for k, v in sd.items() if not only_decoder or "decoder" in k}
    raise FileNotFoundError(f"no model.safetensors / pytorch_model.bin in {model_dir}")


def _load_decoder(model_dir: Path, *, allow_none_bias: bool = False):
    """(W [D], b [D]|None) of the latent_dim=1 decoder. CGA/CAGA checkpoints have no bias (b = 0)."""
    sd = _load_state(model_dir, only_decoder=True)
    wk = [k for k in sd if "decoder" in k and k.endswith("weight")]
    bk = [k for k in sd if "decoder" in k and k.endswith("bias")]
    if len(wk) != 1 or len(bk) > 1:
        raise KeyError(f"expected exactly one decoder weight and at most one bias in {model_dir}, got {wk} / {bk}; keys={list(sd)[:12]}")
    w = np.asarray(sd[wk[0]], dtype=np.float32).reshape(-1)
    if bk:
        b = np.asarray(sd[bk[0]], dtype=np.float32).reshape(-1)
        if w.shape != b.shape:
            raise ValueError(f"decoder weight {w.shape} vs bias {b.shape} in {model_dir}")
    else:
        b = None if allow_none_bias else np.zeros_like(w)
    del sd
    return w, b


def _model_dir(artifact: Path) -> Path:
    for cand in (artifact / "model", artifact):
        if (cand / "model.safetensors").exists() or (cand / "pytorch_model.bin").exists():
            return cand
    hits = [p.parent for p in artifact.rglob("model.safetensors")] + [p.parent for p in artifact.rglob("pytorch_model.bin")]
    if len(hits) != 1:
        raise FileNotFoundError(f"cannot locate the checkpoint under {artifact} (candidates: {hits})")
    return hits[0]


def _context(model_dir: Path, artifact: Path) -> dict:
    for d in (model_dir, artifact):
        f = d / "gradiend_context.json"
        if f.exists():
            ctx = json.loads(f.read_text(encoding="utf-8"))
            if ctx.get("feature_class_encoding_direction") and ctx.get("source") and ctx.get("target"):
                return ctx
    raise FileNotFoundError(f"no source/target/feature_class_encoding_direction in gradiend_context.json under {artifact}")


def feature_factor(direction: float, source: str, target: str, signal_kind: str) -> float:
    """The package's intervention feature factor, re-stated (see module docstring, SIGN)."""
    grad_ff = float(direction) if source == "alternative" else -float(direction)
    if signal_kind == "gradient":
        return grad_ff
    if signal_kind == "activation":
        if target != "diff":
            raise ValueError(f"only target='diff' is an additive steering direction, got {target!r}")
        return -grad_ff
    raise ValueError(f"unknown signal kind {signal_kind!r}")


def _vector_key(artifact_name: str, cls: str, enc: dict) -> str:
    """CAA vector key for this artifact: pairwise ``pair:A-B:c`` (sorted pair) or one-sided ``one_pole:c``."""
    poles = sorted(k for k, v in enc.items() if v != 0)
    if len(poles) == 2 and "one_pole" not in artifact_name and "onepole" not in artifact_name:
        return f"pair:{'-'.join(poles)}:{cls}"
    return f"one_pole:{cls}"


# ---------------------------------------------------------------- coordinate mapping (gradient pairs)

def _load_tensor_file(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return {k: v.numpy() for k, v in load_file(str(path)).items()}
    import torch
    return {k: v.numpy() for k, v in torch.load(path, map_location="cpu").items()}


def _blocks(model_dir: Path, n: int) -> list:
    """Ordered ``[(name, full_shape, positions|None)]`` of the checkpoint's input space (positions None = all).

    Without a ``mapping`` in config.json the checkpoint is a single anonymous block of ``n`` entries."""
    cfg_path = model_dir / "config.json"
    mapping = json.loads(cfg_path.read_text(encoding="utf-8")).get("mapping") if cfg_path.exists() else None
    if not mapping:
        return [("", (n,), None)]
    idx = _load_tensor_file(model_dir / mapping["indices_file"]) if "indices_file" in mapping else {}
    msk = _load_tensor_file(model_dir / mapping["masks_file"]) if "masks_file" in mapping else {}
    out, total = [], 0
    for e in mapping["param_map"]:
        shape, rep = tuple(e["shape"]), e["repr"]
        if rep == "all":
            pos, cnt = None, int(np.prod(shape))
        elif rep == "indices":
            pos = np.asarray(idx[e["key"]], dtype=np.int64).reshape(-1)
            cnt = pos.size
        elif rep == "mask":
            pos = np.flatnonzero(np.asarray(msk[e["key"]]).reshape(-1)).astype(np.int64)
            cnt = pos.size
        else:
            raise ValueError(f"{model_dir}: unknown mapping repr {rep!r} for {e['name']}")
        out.append((e["name"], shape, pos))
        total += cnt
    if total != n:
        raise ValueError(f"{model_dir}: mapping covers {total} entries but the decoder has {n}")
    return out


def _split(vec: np.ndarray, blocks: list) -> dict:
    """name -> (shape, positions|None, values) with positions sorted ascending when present."""
    out, off = {}, 0
    for name, shape, pos in blocks:
        cnt = int(np.prod(shape)) if pos is None else pos.size
        v = vec[off:off + cnt]
        if pos is None:
            out[name] = (shape, None, v)
        else:
            order = np.argsort(pos, kind="stable")
            out[name] = (shape, pos[order], v[order])
        off += cnt
    return out


def align(vl: np.ndarray, bl: list, vm: np.ndarray, bm: list, *, same_blocks: bool, what: str = ""):
    """Restrict ``vm`` to the support of ``vl``. Returns (vl_aligned, vm_aligned, [(name, slice)], energy_fraction).

    Raises (with the shapes) when the learned support is not contained in the mean's."""
    L, M = _split(vl, bl), _split(vm, bm)
    if same_blocks and set(L) != set(M):
        raise ValueError(f"{what}: sites differ, learned {sorted(L)} vs mean {sorted(M)}")
    extra = set(L) - set(M)
    if extra:
        raise ValueError(f"{what}: learned blocks {sorted(extra)[:5]} absent from the mean (dims {vl.shape} vs {vm.shape})")
    la, ma, spans, off = [], [], [], 0
    for name, (shape, pl, xl) in L.items():
        shape_m, pm, xm = M[name]
        if shape != shape_m:
            raise ValueError(f"{what}: block {name!r} has shape {shape} (learned) vs {shape_m} (mean)")
        if pm is None:
            if pl is None:
                la.append(xl)
                ma.append(xm)
                n_this = xl.size
            else:
                if pl.size and (pl[0] < 0 or pl[-1] >= xm.size):
                    raise ValueError(f"{what}: learned support of {name!r} out of bounds for mean ({pl.size} vs {xm.size})")
                la.append(xl)
                ma.append(xm[pl])
                n_this = pl.size
        elif pl is None:
            if pm.size != xl.size:
                raise ValueError(f"{what}: learned block {name!r} is full ({xl.size}) but mean is sparse ({pm.size})")
            la.append(xl)
            ma.append(xm)
            n_this = xl.size
        else:
            at = np.searchsorted(pm, pl)
            safe_at = np.minimum(at, max(pm.size - 1, 0))
            found = (at < pm.size) & (pm[safe_at] == pl) if pm.size else np.zeros(pl.size, dtype=bool)
            if not bool(found.all()):
                raise ValueError(f"{what}: learned support of {name!r} is not contained in the mean support")
            la.append(xl)
            ma.append(xm[safe_at])
            n_this = pl.size
        spans.append((name, slice(off, off + n_this)))
        off += n_this
    ma_c = np.concatenate(ma) if ma else np.zeros(0, dtype=np.float32)
    ma_c64 = ma_c.astype(np.float64)
    vm_norm_sq = float(np.dot(vm.astype(np.float64), vm.astype(np.float64)))
    energy = float((ma_c64 @ ma_c64) / max(vm_norm_sq, 1e-300))
    return (np.concatenate(la) if la else np.zeros(0, dtype=np.float32)), ma_c, spans, energy


def _layer_of(name: str) -> Optional[int]:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- the three pairs

def rows_actiend_caa(base: Path, model: str, task: str, backend: str, policy: str) -> list:
    res = json.loads((base / "results.json").read_text(encoding="utf-8"))
    vecs = ((res.get("raw") or {}).get("caa") or {}).get("vectors", {}).get(policy)
    if not vecs:
        raise KeyError(f"{base}/results.json: no raw.caa.vectors[{policy!r}]")
    by_concat, layers = vecs["by_concat"], vecs["layers"]
    artifacts = sorted(p for p in (base / "artifacts").glob(f"{backend}*") if p.is_dir())
    if not artifacts:
        raise FileNotFoundError(f"no {backend}* artifacts under {base}/artifacts")
    rows = []
    for art in artifacts:
        mdir = _model_dir(art)
        w, b = _load_decoder(mdir)
        ctx = _context(mdir, art)
        enc = {str(k): float(v) for k, v in ctx["feature_class_encoding_direction"].items()}
        for cls, d in enc.items():
            if d == 0:
                continue
            s = feature_factor(d, ctx["source"], ctx["target"], "activation")   # the factor the causal sweep uses
            key = _vector_key(art.name, cls, enc)
            if key not in by_concat:
                raise KeyError(f"{art.name}: CAA vector {key!r} missing (have {sorted(by_concat)})")
            caa = np.asarray(by_concat[key], dtype=np.float64)
            eff_full = s * w + b
            if caa.shape == w.shape:
                w_use, b_use, eff = w, b, eff_full
                blocks = np.array_split(np.arange(w.size), len(layers))
            else:
                # CAA stores only some layers (e.g. [7,15,23]) while the ACTIEND decoder covers every layer block:
                # compare on the CAA layers (decoder block i = layer i).
                hidden, rem = divmod(caa.size, len(layers))
                n_dec, rem2 = divmod(w.size, hidden) if rem == 0 else (0, 1)
                if rem or rem2 or max(layers) >= n_dec:
                    raise ValueError(f"{art.name}: cannot align CAA dim {caa.shape} (layers {layers}) with decoder dim {w.shape}")
                idx = np.concatenate([np.arange(L * hidden, (L + 1) * hidden) for L in layers])
                w_use, b_use, eff = w[idx], b[idx], eff_full[idx]
                blocks = np.array_split(np.arange(idx.size), len(layers))
            rows.append({
                "pair": "actiend-caa", "model": model, "task": task, "source": ctx["source"], "artifact": art.name,
                "class": cls, "vector_key": key,
                "cos_W": _cos(s * w_use, caa), "cos_W_plus_b": _cos(eff, caa), "cos_b": _cos(b_use, caa),
                "bias_to_weight_norm": float(np.linalg.norm(b_use) / max(np.linalg.norm(w_use), 1e-12)),
                "n_coords": int(eff.size),
                "n_coords_per_layer": {int(L): int(i.size) for L, i in zip(layers, blocks)},
                "cos_W_plus_b_per_layer": {int(L): _cos(eff[i], caa[i]) for L, i in zip(layers, blocks)},
            })
    return rows


def _artifact_root_for(base: Path, runs_root: Path, model: str, task: str, backend: str) -> Path:
    res_file = base / "results.json"
    if res_file.is_file():
        res = json.loads(res_file.read_text(encoding="utf-8"))
        from_sub = (((res.get("raw") or {}).get("promoted") or {}).get(backend) or {}).get("from_subdir")
        if from_sub:
            cand = Path(runs_root) / model / str(from_sub) / task / "artifacts"
            if cand.is_dir():
                return cand
    if model == "gemma-2-2b" and backend in ("gradiend", "cga", "agiend", "caga"):
        cand = Path(runs_root) / model / "postfix" / task / "artifacts"
        if cand.is_dir():
            return cand
    return base / "artifacts"


def rows_artifact_pair(pair: str, base: Path, model: str, task: str, runs_root: Optional[Path] = None) -> list:
    learned_b, mean_b, kind = PAIRS[pair]
    r_root = Path(runs_root) if runs_root is not None else base.parents[1]
    l_root = _artifact_root_for(base, r_root, model, task, learned_b)
    m_root = _artifact_root_for(base, r_root, model, task, mean_b)
    learned = sorted(p for p in l_root.glob(f"{learned_b}__*") if p.is_dir() and len(p.name.split("__")) == 3)
    if not learned:
        raise FileNotFoundError(f"[{pair}] no {learned_b}__<kind>__<key> artifacts under {l_root}")
    rows = []
    for art in learned:
        mean_art = m_root / (mean_b + art.name[len(learned_b):])
        if not mean_art.is_dir():
            raise FileNotFoundError(f"[{pair}] {art.name}: counterpart {mean_art.name} missing under {m_root}")
        ldir, mdir = _model_dir(art), _model_dir(mean_art)
        wl, bl = _load_decoder(ldir, allow_none_bias=True)
        wm, bm = _load_decoder(mdir, allow_none_bias=True)
        lctx, mctx = _context(ldir, art), _context(mdir, mean_art)
        lenc = {str(k): float(v) for k, v in lctx["feature_class_encoding_direction"].items()}
        menc = {str(k): float(v) for k, v in mctx["feature_class_encoding_direction"].items()}
        blocks_l, blocks_m = _blocks(ldir, wl.size), _blocks(mdir, wm.size)
        what = f"[{pair}] {art.name} vs {mean_art.name}"
        kw = dict(same_blocks=(pair == "agiend-caga"), what=what)
        w_l_raw, w_m_raw, spans, energy = align(wl, blocks_l, wm, blocks_m, **kw)
        if bl is not None and bm is not None:
            b_l, b_m, _, _ = align(bl, blocks_l, bm, blocks_m, **kw)
        elif bl is not None:
            b_l, _, _, _ = align(bl, blocks_l, wl, blocks_l, same_blocks=True, what=what)
            b_m = np.zeros_like(b_l)
        else:
            b_l = np.zeros_like(w_l_raw)
            b_m = np.zeros_like(w_m_raw)
        del wl, bl, wm, bm
        for cls, d in lenc.items():
            if d == 0:
                continue
            if menc.get(cls, 0) == 0:
                raise KeyError(f"{what}: class {cls!r} has no encoding direction in the mean artifact ({menc})")
            ff_l = feature_factor(d, lctx["source"], lctx["target"], kind)
            ff_m = feature_factor(menc[cls], "factual", "diff", "gradient")   # cga_eval.set_cga_direction_semantics
            w_l, w_m = ff_l * w_l_raw, ff_m * w_m_raw
            eff_l, eff_m = w_l + b_l, w_m + b_m
            per_layer = {}
            if pair == "agiend-caga":
                per_layer = {_layer_of(n): _cos(eff_l[s], eff_m[s]) for n, s in spans if _layer_of(n) is not None}
            rows.append({
                "pair": pair, "model": model, "task": task, "source": lctx["source"], "artifact": art.name,
                "mean_artifact": mean_art.name, "class": cls, "vector_key": mean_art.name.split("__", 1)[1],
                "cos_W": _cos(w_l, w_m), "cos_W_plus_b": _cos(eff_l, eff_m), "cos_b": _cos(b_l, eff_m),
                "bias_to_weight_norm": float(np.linalg.norm(b_l) / max(np.linalg.norm(w_l), 1e-12)),
                "n_coords": int(w_l.size), "mean_energy_on_support": energy,
                "n_coords_per_layer": {
                    _layer_of(n): int(s.stop - s.start)
                    for n, s in spans
                    if pair == "agiend-caga" and _layer_of(n) is not None
                },
                "cos_W_plus_b_per_layer": per_layer,
            })
    return rows


def _summary(pair: str, rows: list) -> str:
    if not rows:
        return f"[{pair}] 0 rows"
    c = np.array([r["cos_W_plus_b"] for r in rows], dtype=float)
    return f"[{pair}] {len(rows)} rows: cos(W+b) mean={np.nanmean(c):+.3f} min={np.nanmin(c):+.3f} max={np.nanmax(c):+.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--model", required=True)
    ap.add_argument("--subdir", default="")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="+", choices=sorted(PAIRS), default=list(PAIRS))
    ap.add_argument("--policy", default="prediction", help="CAA vector policy (actiend-caa only)")
    ap.add_argument("--backend", default="actiend", help="learned backend of the actiend-caa pair")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    for pair in a.pairs:
        rows = []
        for task in a.tasks:   # first missing artifact of a requested pair aborts the run
            base = Path(a.runs) / a.model / a.subdir / task
            new = (rows_actiend_caa(base, a.model, task, a.backend, a.policy) if pair == "actiend-caa"
                   else rows_artifact_pair(pair, base, a.model, task, Path(a.runs)))
            for r in new:
                print(f"{a.model} {task} {r['artifact']} {r['class']} [{pair}]: cos(W)={r['cos_W']:+.3f} "
                      f"cos(W+b)={r['cos_W_plus_b']:+.3f} cos(b)={r['cos_b']:+.3f} |b|/|W|={r['bias_to_weight_norm']:.2f}", flush=True)
            rows.extend(new)
        print(_summary(pair, rows), flush=True)
        if a.out:
            out = Path(a.out)
            if pair != "actiend-caa":
                out = out.with_name(f"{out.stem}__{pair}{out.suffix}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(f"wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
