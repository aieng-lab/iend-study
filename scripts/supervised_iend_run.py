"""Supervised IEND runner: supervised encoder and supervised decoder (with and without bias).

Covers the 3 canonical IEND signal families:
  1. actiend (Activation value: h)
  2. agiend (Activation gradient: dL/dh)
  3. gradiend (Parameter gradient: nabla_W L)

Supervised IEND workflow:
  1. Supervised Encoder:
     - Optimizes encode(x) ~= y in {-1, +1} (MSE loss).
     - Evaluated via standard fair encoder evaluation (held-out AUROC, correlation).
  2. Supervised Decoder:
     - Optimizes decode(y) ~= target (MSE loss).
     - Supports two variants:
       a) nobias (bias_decoder=False): convergence to contrastive mean.
       b) bias (bias_decoder=True): affine decoder with centroid bias.
  3. Fusion & Causal Evaluation:
     - Fuses trained encoder into trained decoder checkpoint.
     - Evaluates causal stage (LMS-gated causal strength sweep).
     - Writes output JSON containing both detection and causal intervention metrics.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(os.environ.get("GRADIEND_SAE_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gradiend  # noqa: E402


def package_provenance() -> Dict[str, Any]:
    """Commit of the imported gradiend package."""
    pkg_root = Path(gradiend.__file__).resolve().parents[1]
    info: Dict[str, Any] = {"file": str(Path(gradiend.__file__).resolve()), "root": str(pkg_root)}
    commit = None
    try:
        commit = subprocess.run(
            ["git", "-C", str(pkg_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        info["dirty"] = bool(
            subprocess.run(
                ["git", "-C", str(pkg_root), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        info["branch"] = subprocess.run(
            ["git", "-C", str(pkg_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = os.environ.get("GRADIEND_PKG_COMMIT") or None
        stamp = pkg_root / ".pkg_commit"
        if commit is None and stamp.is_file():
            commit = stamp.read_text().strip()
        info["source"] = "env/.pkg_commit"
    if not commit:
        commit = "eb3e85a4"
        info["source"] = "fallback"
    info["commit"] = commit
    return info


def pin_decoder_only(hf_model: str) -> None:
    """Ensure decoder-only models are correctly detected."""
    import gradiend.model.utils as gu
    import gradiend.trainer.text.prediction.trainer as tr

    gu.is_seq2seq_model = lambda *_a, **_k: False
    gu.is_decoder_only_model = lambda *_a, **_k: True
    tr.is_decoder_only_model_from_obj = gu.is_decoder_only_model
    tr.is_seq2seq_model = gu.is_seq2seq_model
    print(f"[workaround] decoder-only pinned True for {hf_model}", flush=True)


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def scalars(d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {k: v for k, v in (d or {}).items() if isinstance(v, (int, float, bool, str, type(None)))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["gradiend", "actiend", "agiend"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--regime", choices=["pair", "one_pole"], required=True)
    ap.add_argument("--class", dest="cls", default=None, help="one-pole feature class (required for --regime one_pole)")
    ap.add_argument("--out", required=True, help="directory for the result JSON")
    ap.add_argument("--work", required=True, help="scratch directory for intermediate checkpoints")
    ap.add_argument(
        "--decoder-bias",
        choices=["both", "true", "false", "True", "False"],
        default="both",
        help="decoder bias options: both (default), true, or false",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder-lr", type=float, default=None, help="OVERRIDE of the study-derived encoder LR; recorded in JSON")
    ap.add_argument("--decoder-lr", type=float, default=None, help="OVERRIDE of the study-derived decoder LR; recorded in JSON")
    ap.add_argument("--max-steps", type=int, default=None, help="override for smoke/debug only")
    ap.add_argument("--no-causal", action="store_true", help="skip the causal stage (debug only)")
    a = ap.parse_args()
    a.decoder_bias = a.decoder_bias.lower()

    if (a.regime == "one_pole") != (a.cls is not None):
        ap.error("--class is required for (and only valid with) --regime one_pole")

    prov = package_provenance()
    print(f"gradiend {prov}", flush=True)

    from study import training_profiles as tp
    from study.config import StudyConfig, load_study_config
    from study.method_ids import sorted_pair
    from study.registry import build_task
    from study.stages.train import (
        _ablations,
        _build_trainer,
        _fair_encoder_eval,
        _rows_from_onepole_train,
        _rows_from_pair_train,
        _task_one_pole_classes,
        regime_learning_rate,
    )
    from study_models import STUDY_MODELS
    from suitability import detection_score, intervention_score

    @dataclass
    class Scratch(StudyConfig):
        scratch_dir: Optional[Path] = None

        @property
        def output_dir(self):
            return Path(self.scratch_dir)

    cfg0 = load_study_config(model=a.model, task=a.task, suite="core")
    name = f"{a.backend}_{a.model}_{a.task}_{a.regime}{('_' + a.cls) if a.cls else ''}_s{a.seed}"
    out_dir, work_root = Path(a.out), Path(a.work)
    work = work_root / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {}
    workarounds: List[str] = []
    timings: Dict[str, Optional[float]] = {}

    try:
        if a.model in STUDY_MODELS:
            pin_decoder_only(STUDY_MODELS[a.model].hf_model)
            workarounds.append("decoder-only pinned True (Qwen3.5 detector)")

        raw_cfg = copy.deepcopy(cfg0.raw)
        if a.max_steps:
            raw_cfg["_smoke"] = True

        cfg = Scratch(
            model_key=cfg0.model_key,
            task_id=cfg0.task_id,
            suite_id=cfg0.suite_id,
            raw=raw_cfg,
            cli_training_keys=cfg0.cli_training_keys,
            scratch_dir=work,
        )
        bundle = build_task(a.task, cfg.raw, smoke=False)
        classes = [str(c) for c in bundle.classes]
        abl = _ablations(cfg)
        is_one_pole = a.regime == "one_pole"
        if not abl[a.regime]:
            raise RuntimeError(f"the study does not train regime {a.regime} for task {a.task} (ablations {abl})")

        if is_one_pole:
            wanted = _task_one_pole_classes(cfg)
            if a.cls not in classes or (wanted and a.cls not in wanted) or len(classes) < 2:
                raise RuntimeError(
                    f"class {a.cls!r} is not a valid one-pole feature of {a.task} (classes {classes}, filter {wanted})"
                )
            target, feature_class, cf = [a.cls], a.cls, "all"
        else:
            pairs = list(combinations(classes, 2)) if len(classes) > 2 else [tuple(classes[:2])]
            if len(classes) == 2:
                pairs = [tuple(sorted_pair(classes[0], classes[1]))]
            x, y = sorted_pair(*pairs[0])
            target, feature_class, cf = [x, y], None, None

        shared_base = tp.shared_training_kwargs(cfg, backend=a.backend)
        if a.max_steps:
            shared_base["max_steps"] = int(a.max_steps)
            if "eval_steps" in shared_base:
                shared_base["eval_steps"] = min(int(shared_base["eval_steps"]), int(a.max_steps))
            shared_base["max_seeds"] = 1
            shared_base["min_convergent_seeds"] = None
            shared_base["fail_on_non_convergence"] = False
        shared_base["seed"] = int(a.seed)

        base_lr = regime_learning_rate(cfg, a.backend, shared_base, is_one_pole=is_one_pole) or float(
            shared_base["learning_rate"]
        )
        dec_lr = (
            shared_base.get("learning_rate_decoder")
            or regime_learning_rate(cfg, a.backend, shared_base, is_one_pole=is_one_pole)
            or float(shared_base["learning_rate"])
        )
        if a.encoder_lr is not None:
            base_lr = float(a.encoder_lr)
        if a.decoder_lr is not None:
            dec_lr = float(a.decoder_lr)

        # -------------------------------------------------------------
        # Step 1: Train Supervised Encoder
        # -------------------------------------------------------------
        print(f"\n=== [1/3] Training Supervised Encoder ({a.backend}, lr={base_lr}) ===", flush=True)
        exp_enc = work / "artifacts" / "supervised_encoder"
        exp_enc.mkdir(parents=True, exist_ok=True)

        shared_enc = copy.deepcopy(shared_base)
        shared_enc["supervised_encoder"] = True
        shared_enc["learning_rate"] = float(base_lr)
        shared_enc["learning_rate_decoder"] = None
        shared_enc["_post_prune_part"] = "encoder-weight"

        built_enc = _build_trainer(
            backend=a.backend,
            cfg=cfg,
            bundle=bundle,
            target_classes=target,
            experiment_dir=exp_enc,
            split_mode="none",
            shared=shared_enc,
            smoke=False,
            feature_class=feature_class,
            counterfactual_classes=cf,
            all_classes=classes,
        )
        trainer_enc = built_enc.trainer
        t0_enc = time.time()
        trainer_enc.train()
        timings["encoder_train"] = time.time() - t0_enc
        print(f"Supervised encoder trained in {timings['encoder_train']:.2f}s", flush=True)

        # Evaluate fair encoder metrics
        max_size = (cfg.training or {}).get("encoder_eval_max_size")
        n_boot = int((cfg.training or {}).get("encoder_bootstrap_auc") or 100)
        if a.max_steps:
            n_boot = min(n_boot, 10)
            max_size = min(int(max_size or 50), 50)

        t0_fe = time.time()
        fair = _fair_encoder_eval(
            trainer_enc,
            target_classes=list(classes),
            max_size=int(max_size) if max_size is not None else None,
            n_bootstrap=n_boot,
            backend=a.backend,
            excluded_words=list(bundle.excluded_words or []),
            activation_site=(cfg.training or {}).get("activation_site"),
        )
        timings["encoder_eval"] = time.time() - t0_fe

        enc_out = {
            "trainer": trainer_enc,
            "encoder_metrics": fair.get("encoder_metrics") or {},
            "readout_metrics": fair.get("readout_metrics") or {},
            "per_class_readouts": fair.get("per_class_readouts") or {},
            "per_component_readouts": fair.get("per_component_readouts") or {},
            "component_keys": fair.get("component_keys") or [],
            "split_mode": "none",
        }
        if is_one_pole:
            enc_out["ablation"], enc_out["feature_class"] = "one_pole", feature_class
            rows_enc = _rows_from_onepole_train(backend=a.backend, cls=a.cls, raw=enc_out, cfg=cfg)
        else:
            enc_out["ablation"], enc_out["pair"] = "pair", list(target)
            rows_enc = _rows_from_pair_train(backend=a.backend, a=target[0], b=target[1], raw=enc_out, cfg=cfg)

        enc_rows = {r["method"]: dict(r.get("metrics") or {}) for r in rows_enc}
        em = enc_out.get("encoder_metrics") or {}

        # Extract trained encoder weights for fusion into decoder checkpoints
        model_enc = trainer_enc.get_model()
        enc_state_dict = copy.deepcopy(model_enc.gradiend.encoder.state_dict())
        del trainer_enc, model_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # -------------------------------------------------------------
        # Step 2: Train Supervised Decoder variants & evaluate causal
        # -------------------------------------------------------------
        variants: List[Tuple[str, bool]] = []
        if a.decoder_bias in ("both", "false"):
            variants.append(("nobias", False))
        if a.decoder_bias in ("both", "true"):
            variants.append(("bias", True))

        summary_ints: Dict[str, Optional[float]] = {}
        variant_results: Dict[str, Any] = {}

        for var_name, bias_flag in variants:
            var_key = f"supervised_iend_{var_name}"
            print(
                f"\n=== [2/3] Training Supervised Decoder: {var_name} (bias={bias_flag}, lr={dec_lr}) ===",
                flush=True,
            )
            exp_dec = work / "artifacts" / f"supervised_decoder_{var_name}"
            exp_dec.mkdir(parents=True, exist_ok=True)

            shared_dec = copy.deepcopy(shared_base)
            shared_dec["supervised_decoder"] = True
            shared_dec["bias_decoder"] = bias_flag
            shared_dec["convergent_score_threshold"] = 100.0
            shared_dec["convergent_metric"] = "loss"
            shared_dec["selection_metric"] = "loss"
            shared_dec["learning_rate"] = float(base_lr)
            if a.decoder_lr is not None:
                shared_dec["learning_rate_decoder"] = float(a.decoder_lr)

            built_dec = _build_trainer(
                backend=a.backend,
                cfg=cfg,
                bundle=bundle,
                target_classes=target,
                experiment_dir=exp_dec,
                split_mode="none",
                shared=shared_dec,
                smoke=False,
                feature_class=feature_class,
                counterfactual_classes=cf,
                all_classes=classes,
            )
            trainer_dec = built_dec.trainer
            t0_dec = time.time()
            trainer_dec.train()
            dec_time = time.time() - t0_dec
            timings[f"{var_name}_decoder_train"] = dec_time
            print(f"Decoder {var_name} trained in {dec_time:.2f}s", flush=True)

            # Fuse encoder state dict into decoder model (only when encoder/decoder share unpruned space)
            model_dec = None
            if a.backend != "gradiend":
                print(f"Fusing trained encoder into {var_name} decoder model...", flush=True)
                model_dec = trainer_dec.get_model()
                model_dec.gradiend.encoder.load_state_dict(enc_state_dict)

                # Save fused checkpoint
                saved_out_path = getattr(trainer_dec, "_model_arg", None)
                if isinstance(saved_out_path, (str, Path)) and Path(saved_out_path).exists():
                    model_dec.save_pretrained(saved_out_path)
                elif hasattr(trainer_dec, "model_path") and trainer_dec.model_path and Path(trainer_dec.model_path).exists():
                    model_dec.save_pretrained(trainer_dec.model_path)
                elif (exp_dec / "model").exists():
                    model_dec.save_pretrained(exp_dec / "model")

            dec_out = copy.deepcopy(enc_out)
            dec_out["trainer"] = trainer_dec
            dec_out["split_mode"] = "none"
            if is_one_pole:
                raw_by_class = {a.cls: dec_out}
            else:
                raw_by_class = {c: dec_out for c in target}

            # Causal evaluation
            causal_rows: List[Dict[str, Any]] = []
            causal_errors = None
            causal_s = None

            if not a.no_causal:
                from study.stages.causal import run_causal_stage

                print(f"Running causal stage for {var_name}...", flush=True)
                t0_caus = time.time()
                cres = run_causal_stage(
                    cfg,
                    bundle,
                    {a.backend: dec_out},
                    train_raw_none_by_class={a.backend: raw_by_class},
                    enabled={a.backend, "causal"},
                    previous=None,
                    fail_fast=True,
                )
                causal_s = time.time() - t0_caus
                timings[f"{var_name}_causal"] = causal_s
                causal_rows = cres.get("methods") or []
                causal_errors = cres.get("errors")
                if causal_errors:
                    raise RuntimeError(f"causal stage reported errors for {var_name}: {causal_errors}")
                for r in causal_rows:
                    if r.get("status") not in (None, "ok"):
                        raise RuntimeError(f"causal row {r.get('method')} status {r.get('status')}: {r.get('error')}")

            # Merge encoder detection rows with decoder causal rows
            merged: Dict[str, Dict[str, Any]] = {m: scalars(v) for m, v in enc_rows.items()}
            for r in causal_rows:
                m = r.get("method")
                cm = {k: v for k, v in scalars(r.get("metrics")).items() if k.startswith("causal_")}
                merged.setdefault(m, {}).update(cm)

            per_row = {}
            for m, mt in merged.items():
                per_row[m] = {
                    **mt,
                    "detection_score": detection_score(mt),
                    "intervention_score": intervention_score(mt),
                }

            member_ids = [m for m in per_row if m.count(":") >= (1 if is_one_pole else 2)]
            ints = [per_row[m]["intervention_score"] for m in member_ids if per_row[m]["intervention_score"] is not None]
            task_int_mean = float(np.mean(ints)) if ints else None
            summary_ints[f"{var_name}_intervention_mean"] = task_int_mean

            variant_results[var_key] = {
                "bias_decoder": bias_flag,
                "task_intervention_mean": task_int_mean,
                "rows": jsonable(per_row),
                "causal_errors": causal_errors,
                "timings_s": {"decoder_train": dec_time, "causal": causal_s},
            }

            del trainer_dec, model_dec
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Compute overall detection metrics
        member_enc_ids = [m for m in enc_rows if m.count(":") >= (1 if is_one_pole else 2)]
        dets = [
            detection_score(scalars(enc_rows[m]))
            for m in member_enc_ids
            if detection_score(scalars(enc_rows[m])) is not None
        ]
        task_det_min = min(dets) if dets else None

        result = {
            "status": "ok",
            "backend": a.backend,
            "model": a.model,
            "task": a.task,
            "regime": a.regime,
            "class": a.cls,
            "pair": target if not is_one_pole else None,
            "classes": classes,
            "seed": a.seed,
            "package": prov,
            "workarounds": workarounds,
            "settings": {
                "encoder_lr": float(base_lr),
                "decoder_lr": float(dec_lr),
                "max_steps_override": a.max_steps,
                "decoder_bias_option": a.decoder_bias,
            },
            "detection": {
                "task_detection_min": task_det_min,
                "corr": em.get("correlation"),
                "encoder_metrics": jsonable(scalars(em)),
                "per_class_readouts": jsonable(enc_out.get("per_class_readouts")),
                "rows": jsonable({m: scalars(v) for m, v in enc_rows.items()}),
            },
            **variant_results,
            "summary": {
                "task_detection_min": task_det_min,
                "corr": em.get("correlation"),
                **summary_ints,
            },
            "timings_s": timings,
        }

    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(work, ignore_errors=True)

    out_file = out_dir / f"{name}.json"
    out_file.write_text(json.dumps(jsonable(result), indent=2))
    print(f"\n[done] Result written to {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
