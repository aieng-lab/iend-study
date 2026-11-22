"""Supervised logistic-probe detection baseline, same protocol as the CAA stage.

    python scripts/run_probe_baseline.py --model gpt2-small --tasks gender_en emotion ravel_continent

Per (model, task) it fits one L2 logistic probe per layer and pole regime (``probe_eval``), scores validation and
test with the CAA machinery (same activations, neutrals, frozen validation decision rules, metrics) and writes
``runs/_probe_baseline/<model>_<task>.json`` (small; pulled by scripts/rsync_analysis.sh). Detection only: a probe
direction is not an intervention. Fails fast on any error.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_cell(model_key: str, task: str, out_dir: Path, *, max_train: int, policy: str, smoke: bool, causal: bool = False) -> Path:
    from caa_eval import encode_caa_scores, fit_caa_vectors, caa_encoder_id
    from probe_eval import dot_score, logistic_probe_direction
    from study.config import load_study_config
    from study.method_ids import label_tokens_from_config
    from study.registry import build_task
    from study.stages.caa import resolve_caa_layers
    from study.stages.sae import _hf_trainer_stub
    from study.tasks import encode_target_classes, labeled_df_for_eval

    t0 = time.time()
    cfg = load_study_config(model=model_key, task=task, suite="core")
    bundle = build_task(task, cfg.raw, smoke=smoke)
    trainer = _hf_trainer_stub(cfg)
    model, tokenizer = trainer.get_model().base_model, trainer.tokenizer
    eval_df = labeled_df_for_eval(bundle, expand_one_pole=True)
    classes = encode_target_classes(bundle, eval_df)
    layers = resolve_caa_layers(cfg)
    template = (cfg.model or {}).get("hf_resid_template") or "transformer.h.{layer}"
    label_tokens = label_tokens_from_config(classes, cfg.raw.get("causal") or {})
    ablations = cfg.raw.get("ablations") or {}
    bs = int((cfg.training or {}).get("train_batch_size") or 8)
    eval_cap = int((cfg.training or {}).get("encoder_eval_max_size") or 200)
    print(f"probe: {model_key}/{task} classes={classes} layers={layers} policy={policy} causal={causal}", flush=True)

    fitted = fit_caa_vectors(
        model, tokenizer, eval_df, target_classes=classes, layers=layers, policies=[policy],
        max_train=max_train, batch_size=bs, hf_resid_template=str(template), label_tokens=label_tokens,
        include_pair=bool(ablations.get("pair", True)), include_one_pole=bool(ablations.get("one_pole", True)),
        direction_fn=logistic_probe_direction,
    )
    metrics = {}
    for pol, vecs in fitted.items():
        enc = encode_caa_scores(
            model, tokenizer, eval_df, bundle.neutrals, vecs, target_classes=classes,
            max_eval=eval_cap, max_neutral=eval_cap, batch_size=bs,
            n_bootstrap=int((cfg.training or {}).get("encoder_bootstrap_auc") or 100),
            label_tokens=label_tokens, excluded_words=list(bundle.excluded_words or []), score_fn=dot_score,
        )
        if enc.get("error"):
            raise RuntimeError(f"probe encode failed: {enc['error']}")
        metrics.update(enc["method_metrics"])

    if causal:
        from caa_eval import run_caa_causal_sweep, specs_for_part, DEFAULT_CAUSAL_STRENGTHS
        from causal_eval import stratified_causal_texts
        from causal_study import selected_caa_part_by_validation_detection

        val_rows = stratified_causal_texts(
            eval_df, bundle.neutrals, target_classes=classes, split="validation"
        )
        test_rows = stratified_causal_texts(
            eval_df, bundle.neutrals, target_classes=classes, split="test"
        )
        print(f"probe: running causal steering sweep on {len(val_rows)} val / {len(test_rows)} test texts ...", flush=True)

        for pol, vecs in fitted.items():
            for vector_key, contrast in vecs.contrasts():
                cls = str(contrast.get("target_class"))
                pair = contrast.get("pair")
                selected_part = selected_caa_part_by_validation_detection(
                    metrics,
                    cls=cls,
                    policy=str(pol),
                    pair=pair,
                    layers=vecs.layers,
                )
                if selected_part is None or selected_part == "__concat__":
                    cand_parts = [f"L{L}" for L in vecs.layers]
                    best_part = None
                    best_auc = -1.0
                    for cp in cand_parts:
                        mid = caa_encoder_id(cls, policy=pol, part=cp, pair=pair)
                        if mid in metrics:
                            m = metrics[mid]
                            val_r = m.get("val_readout") or {}
                            auc = val_r.get("roc_auc") or m.get("roc_auc") or m.get("roc_auc_val", -1.0)
                            if auc > best_auc:
                                best_auc = auc
                                best_part = cp
                    selected_part = best_part or (cand_parts[0] if cand_parts else None)
                if selected_part is None:
                    continue

                specs = specs_for_part(vecs, vector_key, selected_part)
                print(f"  steering {cls} (pair={pair}) via probe {selected_part} ...", flush=True)
                cres = run_caa_causal_sweep(
                    model,
                    tokenizer,
                    val_rows,
                    specs=specs,
                    target_class=cls,
                    strengths=DEFAULT_CAUSAL_STRENGTHS,
                    report_rows=test_rows,
                    include_random_control=True,
                    token_selector="all",
                    act_policy=str(pol),
                    part=selected_part,
                )
                mid_part = caa_encoder_id(cls, policy=pol, part=selected_part, pair=pair)
                mid_head = caa_encoder_id(cls, policy=pol, part=None, pair=pair)
                for mid in (mid_part, mid_head):
                    if mid in metrics:
                        if cres.selected is not None:
                            metrics[mid]["causal_signed_effect"] = float(cres.selected.signed_effect)
                            metrics[mid]["causal_selected_strength"] = float(cres.selected.strength)
                            metrics[mid]["causal_lms"] = float(cres.selected.lms) if cres.selected.lms is not None else None
                            metrics[mid]["causal_base_lms"] = float(cres.selected.base_lms) if cres.selected.base_lms is not None else None
                            metrics[mid]["causal_lms_ok"] = bool(cres.selected.lms_ok)
                        if cres.weaken_selected is not None:
                            metrics[mid]["causal_weaken_signed_effect"] = float(cres.weaken_selected.signed_effect)
                            metrics[mid]["causal_weaken_selected_strength"] = float(cres.weaken_selected.strength)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_key}_{task}.json"
    payload = {"model": model_key, "task": task, "estimator": "logistic_probe", "classes": classes,
               "layers": list(layers), "policy": policy, "seconds": round(time.time() - t0, 1),
               "method_metrics": metrics}
    path.write_text(json.dumps(payload, default=float), encoding="utf-8")
    print(f"probe: wrote {path} ({len(metrics)} readouts, {payload['seconds']} s)", flush=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "_probe_baseline"))
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--policy", default="prediction")
    ap.add_argument("--causal", action="store_true", help="Run LMS-gated causal steering on probe directions")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    for task in a.tasks:   # no try/except: a systematic error must stop the run
        run_cell(a.model, task, Path(a.out), max_train=a.max_train, policy=a.policy, smoke=a.smoke, causal=a.causal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
