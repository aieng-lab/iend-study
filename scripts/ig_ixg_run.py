#!/usr/bin/env python3
"""Run AxBench and Contrastive-Direction IG/IxG baselines for one study cell.

Usage examples:
  python scripts/ig_ixg_run.py --model gpt2-small --task emotion --regime pair --layer best_caa --out runs/_ig_ixg
  python scripts/ig_ixg_run.py --model pythia-70m-deduped --task key_value --regime one_pole --class VALUE --layer best_caa --out runs/_ig_ixg
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from ig_ixg_eval import (
    evaluate_axbench_ig_ixg,
    fit_and_eval_ixg_ig_directions,
    resolve_caa_single_layer,
)
from results_schema import SCHEMA_VERSION
from study.config import StudyConfig, load_study_config
from study.registry import build_task
from study.stages.train import _ablations, _build_trainer, _task_one_pole_classes
from study.tasks import TaskBundle
from study.training_profiles import shared_training_kwargs


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return [_jsonable(x) for x in obj.tolist()]
    if torch.is_tensor(obj):
        return _jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    return str(obj)


def _git_head(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _package_provenance() -> Dict[str, Any]:
    import gradiend

    pkg_dir = Path(gradiend.__file__).resolve().parent
    return {
        "gradiend_version": getattr(gradiend, "__version__", None),
        "gradiend_file": str(gradiend.__file__),
        "gradiend_git": _git_head(pkg_dir.parent),
        "study_git": _git_head(ROOT),
    }


def _resolve_layer_arg(
    layer_arg: str,
    *,
    model: str,
    task: str,
    regime: str,
    cls: Optional[str],
) -> Tuple[int, str]:
    raw = str(layer_arg).strip()
    if raw.lower() == "best_caa":
        return resolve_caa_single_layer(model, task, regime, cls=cls, root=ROOT)
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"--layer must be 'best_caa' or an integer, got {layer_arg!r}") from exc
    if val < 0:
        raise ValueError(f"--layer must be >= 0, got {val}")
    return val, "explicit"


def _resolve_target_classes_for_pair(cfg: StudyConfig, bundle: TaskBundle) -> List[str]:
    pair_cfg = cfg.raw.get("pair") or (cfg.raw.get("task") or {}).get("pair")
    if pair_cfg and len(pair_cfg) >= 2:
        return [str(pair_cfg[0]), str(pair_cfg[1])]
    if len(bundle.classes) < 2:
        raise RuntimeError(f"Task {cfg.task_id!r} needs >= 2 classes for pair regime, got {bundle.classes}")
    return [str(bundle.classes[0]), str(bundle.classes[1])]


def _cells_to_run(
    cfg: StudyConfig,
    bundle: TaskBundle,
    *,
    regime: str,
    cls: Optional[str],
) -> List[Tuple[str, Optional[str]]]:
    if regime == "pair":
        return [("pair", None)]
    if regime == "one_pole":
        if cls:
            if cls not in [str(c) for c in bundle.classes]:
                raise ValueError(f"--class {cls!r} not in task classes {bundle.classes}")
            return [("one_pole", str(cls))]
        one_classes = _task_one_pole_classes(cfg) or [str(c) for c in bundle.classes]
        return [("one_pole", c) for c in one_classes]

    # auto regime: expand enabled ablations from task/study config
    abl = _ablations(cfg, smoke=False)
    cells: List[Tuple[str, Optional[str]]] = []
    if abl.get("pair"):
        cells.append(("pair", None))
    if abl.get("one_pole"):
        one_classes = _task_one_pole_classes(cfg) or [str(c) for c in bundle.classes]
        for c in one_classes:
            cells.append(("one_pole", str(c)))
    if not cells:
        raise RuntimeError(f"No enabled ablations for model={cfg.model_key!r}, task={cfg.task_id!r}")
    return cells


def _out_filename(model: str, task: str, regime: str, cls: Optional[str], seed: int) -> str:
    if regime == "one_pole" and cls:
        return f"{model}_{task}_one_pole_{cls}_s{int(seed)}.json"
    return f"{model}_{task}_{regime}_s{int(seed)}.json"


def _load_backbone_for_axbench(
    *,
    cfg: StudyConfig,
    bundle: TaskBundle,
    work_dir: Path,
    resolved_layer: int,
    regime: str,
    cls: Optional[str],
    seed: int,
) -> Tuple[Any, Any]:
    """Load base LM + tokenizer consistently via ``_build_trainer`` when dir didn't run."""
    from gradiend import SignalScope

    all_classes = [str(c) for c in bundle.classes]
    target_classes = (
        [str(cls)] if (regime == "one_pole" and cls) else _resolve_target_classes_for_pair(cfg, bundle)
    )
    counterfactual = [c for c in all_classes if c != str(cls)] if (regime == "one_pole" and cls) else None
    shared = shared_training_kwargs(cfg, backend="caga")
    shared["seed"] = int(seed)
    shared.setdefault("clm_unalignable_rows", "drop")
    built = _build_trainer(
        backend="caga",
        cfg=cfg,
        bundle=bundle,
        target_classes=target_classes,
        experiment_dir=work_dir / f"axbench_loader_{regime}_{cls or 'pair'}_L{resolved_layer}",
        split_mode="none",
        shared=shared,
        smoke=False,
        feature_class=str(cls) if (regime == "one_pole" and cls) else None,
        counterfactual_classes=counterfactual,
        all_classes=all_classes,
    )
    single_scope = SignalScope.layer(int(resolved_layer))
    built.args.signal_scope = single_scope
    if getattr(built.trainer, "training_args", None) is not None:
        built.trainer.training_args.signal_scope = single_scope
    if getattr(built.trainer, "_training_args", None) is not None:
        built.trainer._training_args.signal_scope = single_scope
    mwg = built.trainer.get_model()
    return mwg.base_model, built.trainer.tokenizer


def run_cell(
    *,
    cfg: StudyConfig,
    bundle: TaskBundle,
    regime: str,
    cls: Optional[str],
    out_dir: Path,
    work_dir: Path,
    seed: int,
    layer_arg: str,
    variant: str,
    ig_steps: int,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
    run_causal: bool,
    force: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / _out_filename(cfg.model_key, cfg.task_id, regime, cls, seed)
    if out_path.exists() and not force:
        print(f"Skipping existing output {out_path}", flush=True)
        return out_path

    resolved_layer, layer_src = _resolve_layer_arg(
        layer_arg,
        model=cfg.model_key,
        task=cfg.task_id,
        regime=regime,
        cls=cls,
    )
    eval_cap = max_eval_samples
    if eval_cap is None:
        raw_cap = (cfg.training or {}).get("eval_max_size")
        eval_cap = int(raw_cap) if raw_cap is not None else None

    target_classes = (
        [str(cls)] if (regime == "one_pole" and cls) else _resolve_target_classes_for_pair(cfg, bundle)
    )
    t0 = time.time()
    all_methods: List[Dict[str, Any]] = []
    directions_payload: Optional[Dict[str, Any]] = None
    resid_module_name: Optional[str] = None
    n_train_pairs: Optional[int] = None

    print(
        f"Running IG/IxG cell: model={cfg.model_key} task={cfg.task_id} regime={regime} "
        f"cls={cls} layer=L{resolved_layer} ({layer_src}) variant={variant} ig_steps={ig_steps}",
        flush=True,
    )

    dir_trainer: Any = None
    if variant in ("all", "dir"):
        dir_out = fit_and_eval_ixg_ig_directions(
            cfg=cfg,
            bundle=bundle,
            work_dir=work_dir,
            resolved_layer=resolved_layer,
            regime=regime,
            feature_class=cls,
            seed=seed,
            ig_steps=ig_steps,
            max_train_samples=max_train_samples,
            max_eval_samples=eval_cap,
            run_causal=run_causal,
        )
        all_methods.extend(dir_out["methods"])
        directions_payload = dir_out["directions"]
        resid_module_name = dir_out["resid_module"]
        n_train_pairs = dir_out["n_train_pairs"]
        dir_trainer = dir_out.pop("trainer", None)

    if variant in ("all", "axbench"):
        if dir_trainer is not None:
            mwg = dir_trainer.get_model()
            base_model = mwg.base_model
            tokenizer = dir_trainer.tokenizer
        else:
            base_model, tokenizer = _load_backbone_for_axbench(
                cfg=cfg,
                bundle=bundle,
                work_dir=work_dir,
                resolved_layer=resolved_layer,
                regime=regime,
                cls=cls,
                seed=seed,
            )
        ax_rows = evaluate_axbench_ig_ixg(
            base_model=base_model,
            tokenizer=tokenizer,
            cfg=cfg,
            bundle=bundle,
            resolved_layer=resolved_layer,
            regime=regime,
            target_classes=target_classes,
            seed=seed,
            ig_steps=ig_steps,
            max_train_samples=max_train_samples,
            max_eval_samples=eval_cap,
        )
        all_methods.extend(ax_rows)
        if not resid_module_name and ax_rows:
            resid_module_name = ax_rows[0]["metrics"].get("resid_module")

    if dir_trainer is not None:
        if hasattr(dir_trainer, "unload_model"):
            dir_trainer.unload_model()
        del dir_trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "runner": "ig_ixg_run",
        "model": cfg.model_key,
        "task": cfg.task_id,
        "regime": regime,
        "class": cls,
        "target_classes": target_classes,
        "layer": int(resolved_layer),
        "layer_source": layer_src,
        "resid_module": resid_module_name,
        "variant": variant,
        "seed": int(seed),
        "ig_steps": int(ig_steps),
        "max_train_samples": max_train_samples,
        "max_eval_samples": eval_cap,
        "run_causal": bool(run_causal),
        "n_train_pairs": n_train_pairs,
        "elapsed_sec": elapsed,
        "provenance": _package_provenance(),
        "methods": all_methods,
    }
    if directions_payload is not None:
        payload["directions_norm"] = {
            k: float(np.linalg.norm(np.asarray(v, dtype=np.float64)))
            for k, v in directions_payload.items()
        }

    out_path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(all_methods)} method rows, {elapsed:.1f}s)", flush=True)
    return out_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Study model key (e.g. gpt2-small)")
    p.add_argument("--task", required=True, help="Study task key (e.g. emotion)")
    p.add_argument(
        "--regime",
        default="auto",
        choices=["auto", "pair", "one_pole"],
        help="Ablation regime ('auto' runs all enabled regimes from task config)",
    )
    p.add_argument(
        "--class",
        dest="cls",
        default=None,
        help="Target class for one_pole regime (optional when running all enabled classes)",
    )
    p.add_argument("--out", required=True, help="Directory for output JSON files")
    p.add_argument("--work", default="runs/_ig_ixg_work", help="Working scratch/checkpoint directory")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument(
        "--layer",
        default="best_caa",
        help="Layer index or 'best_caa' (default: best_caa)",
    )
    p.add_argument(
        "--variant",
        default="all",
        choices=["all", "axbench", "dir"],
        help="Which IG/IxG family to run",
    )
    p.add_argument("--ig-steps", type=int, default=20, help="Number of IG interpolation steps")
    p.add_argument(
        "--max-train-samples",
        type=int,
        default=200,
        help="Maximum training examples per class / contrast pair",
    )
    p.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Optional cap on validation/test evaluation examples",
    )
    p.add_argument("--no-causal", action="store_true", help="Skip causal steering evaluation for dir")
    p.add_argument("--force", action="store_true", help="Overwrite existing output JSON")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_study_config(model=args.model, task=args.task)
    bundle = build_task(cfg.task_id, cfg.raw, smoke=False)
    cells = _cells_to_run(cfg, bundle, regime=args.regime, cls=args.cls)

    out_dir = Path(args.out)
    work_dir = Path(args.work) / f"{cfg.model_key}_{cfg.task_id}_s{int(args.seed)}"
    work_dir.mkdir(parents=True, exist_ok=True)

    for reg, cls in cells:
        run_cell(
            cfg=cfg,
            bundle=bundle,
            regime=reg,
            cls=cls,
            out_dir=out_dir,
            work_dir=work_dir,
            seed=int(args.seed),
            layer_arg=args.layer,
            variant=args.variant,
            ig_steps=int(args.ig_steps),
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            run_causal=not bool(args.no_causal),
            force=bool(args.force),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
