"""ReFT-r1 stage: learned rank-1 direction per layer, encode (Detection) + stored vectors.

Mirrors ``study/stages/caa.py`` (same data frame, layers, pole regimes, neutral
sampling, reuse of stored vectors) and differs only in how the direction is obtained
(``reft_eval.fit_reft_vectors``) and scored (``ReLU(h . w)``).  Causal steering reads
``raw.reft_r1.vectors`` in ``causal_study.py`` -- no retraining.

When ``reft_r1.lr`` is ``"tune"`` (or ``"from_gender_en"``), matches the GRADIEND/ACTIEND
per-model learning-rate protocol:
  1. On ``gender_en``, screens ``DEFAULT_REFT_SCREEN_LRS`` (0.001, 0.003, 0.01, 0.03)
     strictly by ``gender_en`` validation Detection (``lock_by_validation_detection``),
     persists the winning LR to ``_gender_en_lr_screen.json`` in the model's run root,
     and retains the winning run's vectors/readouts.
  2. On every other task for that model, loads the model's locked ``selected_lr`` from
     ``_gender_en_lr_screen.json`` (failing fast if ``gender_en`` has not been screened yet)
     and trains once with that model-specific LR.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from neutral_protocol import texts_for_split
from reft_eval import ReftR1Config, run_reft_study
from study.config import StudyConfig
from study.method_ids import REFT_BACKEND, REFT_R1_PROTOCOL_VERSION, label_tokens_from_config
from study.stages.caa import (
    prior_caa_val_readouts,
    readout_method_rows,
    resolve_caa_layers,
    trainer_for_stage,
)
from study.tasks import TaskBundle, encode_target_classes, labeled_df_for_eval
from study.validation_selection import (
    lock_by_validation_detection,
    validation_detection,
)

DEFAULT_REFT_SCREEN_LRS: Tuple[float, ...] = (0.001, 0.003, 0.01, 0.03)
SMOKE_REFT_SCREEN_LRS: Tuple[float, ...] = (0.003, 0.01)
LR_SCREEN_FILENAME = "_gender_en_lr_screen.json"


def reft_protocol_current(prev_raw: Optional[Mapping[str, Any]]) -> bool:
    """True iff a stored ``raw.reft_r1`` was produced by the current training/readout protocol.

    The ONE check for reusing stored directions or readouts: runs of an older protocol
    (v1 = package fill without the leading space, rival negatives) are never reused.
    """
    return (prev_raw or {}).get("protocol_version") == REFT_R1_PROTOCOL_VERSION


def _config_matches_prior(prev_cfg: Optional[Mapping[str, Any]], rcfg: ReftR1Config, *, expected_lr: Optional[float] = None) -> bool:
    """True iff stored ``raw.reft_r1.config`` matches ``rcfg``'s training hyper-parameters."""
    if not isinstance(prev_cfg, Mapping):
        return False
    for key in ("max_steps", "batch_size", "n_epochs", "max_positives", "max_neutrals", "rival_negatives", "neutral_supervision", "max_rivals", "eval_max_samples", "eval_max_neutrals"):
        if prev_cfg.get(key) != getattr(rcfg, key):
            return False
    prev_lr = prev_cfg.get("lr")
    if not isinstance(prev_lr, (int, float)) or isinstance(prev_lr, bool):
        return False
    if expected_lr is not None:
        return abs(float(prev_lr) - float(expected_lr)) <= 1e-12
    if isinstance(rcfg.lr, (int, float)) and not isinstance(rcfg.lr, bool):
        return abs(float(prev_lr) - float(rcfg.lr)) <= 1e-12
    return True


def _is_tune_lr(lr_val: Any) -> bool:
    return isinstance(lr_val, str) and lr_val.strip().lower() in {
        "tune",
        "from_gender_en",
        "auto",
    }


def score_reft_lr_candidate(
    method_metrics: Mapping[str, Mapping[str, Any]],
    classes: Sequence[str],
    *,
    backend: str = REFT_BACKEND,
) -> Tuple[float, float, Dict[str, str]]:
    """Score one candidate LR by mean validation Detection across ``classes``.

    For each class, locks the best representation among ``{reft_r1:<cls>, reft_r1:<cls>:all,
    reft_r1:<cls>:L*}`` strictly via ``lock_by_validation_detection``. Returns
    ``(mean_val_det, mean_val_auc_neutral, locked_method_by_class)``. Fails fast if any
    class cannot be locked on validation.
    """
    dets: List[float] = []
    aucs: List[float] = []
    locked_ids: Dict[str, str] = {}
    for cls in classes:
        cands: List[Dict[str, Any]] = []
        for mid, m in (method_metrics or {}).items():
            if (
                mid == f"{backend}:{cls}"
                or mid == f"{backend}:{cls}:all"
                or re.fullmatch(rf"{re.escape(backend)}:{re.escape(str(cls))}:L\d+", str(mid))
            ):
                cands.append({"method": str(mid), "metrics": dict(m or {})})
        pick = lock_by_validation_detection(cands)
        if pick is None:
            raise RuntimeError(
                f"ReFT-r1 LR screen: no validation-lockable representation for class {cls!r}"
            )
        det = validation_detection(pick.get("metrics") or {})
        if det is None:
            raise RuntimeError(
                f"ReFT-r1 LR screen: missing validation_detection for {pick['method']}"
            )
        val_r = (pick.get("metrics") or {}).get("val_readout") or {}
        auc_n = val_r.get("roc_auc_neutral")
        if auc_n is None:
            raise RuntimeError(
                f"ReFT-r1 LR screen: missing val_readout.roc_auc_neutral for {pick['method']}"
            )
        dets.append(float(det))
        aucs.append(float(auc_n))
        locked_ids[str(cls)] = str(pick["method"])
    if not dets:
        raise RuntimeError("ReFT-r1 LR screen: empty class list")
    return sum(dets) / len(dets), sum(aucs) / len(aucs), locked_ids


def lr_screen_file_for(output_dir: Path) -> Path:
    """Path to the model-level gender_en LR screen JSON (sibling of task dirs)."""
    return Path(output_dir).parent / LR_SCREEN_FILENAME


def load_locked_gender_en_lr(output_dir: Path, *, model_key: str, task_id: str) -> float:
    """Load the model's locked ReFT-r1 LR from ``_gender_en_lr_screen.json``; fail fast if absent."""
    screen_path = lr_screen_file_for(output_dir)
    if not screen_path.is_file():
        raise RuntimeError(
            f"ReFT-r1 lr='tune' for {model_key}/{task_id} requires the per-model gender_en "
            f"LR screen at {screen_path}; run task 'gender_en' first."
        )
    data = json.loads(screen_path.read_text(encoding="utf-8"))
    if data.get("protocol_version") != REFT_R1_PROTOCOL_VERSION:
        raise RuntimeError(f"Stale ReFT-r1 LR screen at {screen_path}; rerun gender_en under the current protocol")
    sel = data.get("selected_lr")
    if sel is None or not isinstance(sel, (int, float)) or isinstance(sel, bool) or float(sel) <= 0:
        raise RuntimeError(f"Invalid selected_lr={sel!r} in {screen_path}")
    return float(sel)


def run_reft_stage(
    cfg: StudyConfig,
    bundle: TaskBundle,
    train_raw_none: Dict[str, Dict[str, Any]],
    *,
    layers: Optional[Sequence[int]] = None,
    fail_fast: bool = False,
    previous_reft: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    try:
        trainer = trainer_for_stage(cfg, train_raw_none)
    except Exception as exc:
        if fail_fast:
            raise
        return {
            "methods": [],
            "raw": {"error": f"no trainer for ReFT-r1: {exc}"},
            "errors": [f"reft_r1: no trainer: {exc}"],
        }
    model = trainer.get_model().base_model
    tokenizer = trainer.tokenizer

    eval_df = labeled_df_for_eval(bundle, expand_one_pole=True)
    classes = encode_target_classes(bundle, eval_df)
    if len(classes) < 2:
        return {
            "methods": [],
            "raw": {"error": f"ReFT-r1 needs >=2 label_class values; got {classes}"},
            "errors": [f"reft_r1: need >=2 classes after one-pole expand; got {classes}"],
        }
    layers = resolve_caa_layers(cfg, layers)
    model_cfg = cfg.model or {}
    template = model_cfg.get("hf_resid_template") or "transformer.h.{layer}"
    smoke = bool(cfg.raw.get("_smoke"))
    rcfg = ReftR1Config.from_mapping(cfg.raw.get("reft_r1"), smoke=smoke)
    label_tokens = label_tokens_from_config(classes, cfg.raw.get("causal") or {})
    eval_cap = int((cfg.training or {}).get("encoder_eval_max_size") or 200)
    if rcfg.eval_max_samples is not None:
        eval_cap = int(rcfg.eval_max_samples)
    neutral_eval_cap = eval_cap if rcfg.eval_max_neutrals is None else int(rcfg.eval_max_neutrals)
    if rcfg.max_steps is not None:
        steps_est = str(rcfg.max_steps)
    elif rcfg.max_positives is not None and rcfg.max_neutrals is not None:
        riv_est = (
            (rcfg.max_positives if rcfg.max_rivals is None else rcfg.max_rivals)
            if rcfg.rival_negatives
            else 0
        )
        total_est = rcfg.max_positives + riv_est + rcfg.max_neutrals
        steps_est = str(rcfg.n_epochs * -(-total_est // rcfg.batch_size))
    else:
        steps_est = "dynamic"
    print(
        f"reft_r1: layers={list(layers)} one-pole only, lr={rcfg.lr}, steps/run~{steps_est}"
        + (" (smoke)" if smoke else ""),
        flush=True,
    )

    # Test-only migration, like CAA: stored directions + validation readouts of an
    # earlier error-free run of the SAME protocol version (older protocols are never reused).
    prior_vectors = None
    prior_val = None
    if previous_reft:
        prev_raw = previous_reft.get("raw") or {}
        if (
            prev_raw.get("vectors")
            and not prev_raw.get("error")
            and reft_protocol_current(prev_raw)
        ):
            prev_cfg = prev_raw.get("config")
            # If prev_raw records a training config, require it to match the requested
            # hyper-parameters (and locked LR when lr='tune') so an older 72-step /
            # fixed-LR run is never mistaken for a 500-step lr=tune run.
            cfg_ok = True
            if isinstance(prev_cfg, Mapping):
                if _is_tune_lr(rcfg.lr):
                    screen_path_chk = lr_screen_file_for(cfg.output_dir)
                    if not screen_path_chk.is_file():
                        cfg_ok = False
                    else:
                        locked_chk = load_locked_gender_en_lr(
                            cfg.output_dir, model_key=cfg.model_key, task_id=cfg.task_id
                        )
                        cfg_ok = _config_matches_prior(prev_cfg, rcfg, expected_lr=locked_chk)
                else:
                    cfg_ok = _config_matches_prior(prev_cfg, rcfg)
            if cfg_ok:
                prior_vectors = prev_raw["vectors"]
                prev_rows = previous_reft.get("rows") or []
                if any(str(r.get("method") or "").endswith(":all") for r in prev_rows):
                    prior_val = prior_caa_val_readouts(prev_rows) or None

    neutral_train = [] if rcfg.max_neutrals == 0 else texts_for_split(
        bundle.neutrals, "train", max_rows=rcfg.max_neutrals, fallback="none"
    )
    eval_bs = int((cfg.training or {}).get("train_batch_size") or 8)
    n_boot = int((cfg.training or {}).get("encoder_bootstrap_auc") or 100)
    excl_words = list(bundle.excluded_words or [])

    method_rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    try:
        if _is_tune_lr(rcfg.lr):
            screen_path = lr_screen_file_for(cfg.output_dir)
            if prior_vectors is not None:
                prev_lr = ((previous_reft or {}).get("raw") or {}).get("config", {}).get("lr")
                if isinstance(prev_lr, (int, float)) and not isinstance(prev_lr, bool) and float(prev_lr) > 0:
                    resolved_lr = float(prev_lr)
                else:
                    resolved_lr = load_locked_gender_en_lr(
                        cfg.output_dir, model_key=cfg.model_key, task_id=cfg.task_id
                    )
                rcfg = replace(rcfg, lr=resolved_lr)
                raw = run_reft_study(
                    model, tokenizer, eval_df, bundle.neutrals,
                    target_classes=classes, layers=list(layers), hf_resid_template=str(template),
                    label_tokens=label_tokens, cfg=rcfg,
                    neutral_train_texts=neutral_train,
                    max_eval=eval_cap, max_neutral=neutral_eval_cap,
                    batch_size=eval_bs, n_bootstrap=n_boot,
                    excluded_words=excl_words, output_dir=cfg.output_dir,
                    prior_vectors_payload=prior_vectors, prior_val_readouts=prior_val,
                )
            elif cfg.task_id == "gender_en":
                screen_lrs = SMOKE_REFT_SCREEN_LRS if smoke else DEFAULT_REFT_SCREEN_LRS
                print(
                    f"  reft_r1: screening model LR on gender_en over {list(screen_lrs)} ...",
                    flush=True,
                )
                best_key: Optional[Tuple[float, float]] = None
                best_lr: Optional[float] = None
                best_raw: Optional[Dict[str, Any]] = None
                screen_summary: List[Dict[str, Any]] = []
                for cand_lr in screen_lrs:
                    cand_cfg = replace(rcfg, lr=float(cand_lr))
                    cand_out_dir = Path(cfg.output_dir) / f"_lr_screen_{cand_lr}"
                    cand_raw = run_reft_study(
                        model, tokenizer, eval_df, bundle.neutrals,
                        target_classes=classes, layers=list(layers), hf_resid_template=str(template),
                        label_tokens=label_tokens, cfg=cand_cfg,
                        neutral_train_texts=neutral_train,
                        max_eval=eval_cap, max_neutral=neutral_eval_cap,
                        batch_size=eval_bs, n_bootstrap=n_boot,
                        excluded_words=excl_words, output_dir=cand_out_dir,
                        prior_vectors_payload=None, prior_val_readouts=None,
                    )
                    val_det, val_auc, locked_map = score_reft_lr_candidate(
                        cand_raw.get("method_metrics") or {}, classes, backend=REFT_BACKEND
                    )
                    print(
                        f"    [gender_en LR screen] lr={cand_lr}: val_det={val_det:.4f} "
                        f"val_auc_n={val_auc:.4f} locked={locked_map}",
                        flush=True,
                    )
                    screen_summary.append(
                        {
                            "lr": float(cand_lr),
                            "val_detection": float(val_det),
                            "val_roc_auc_neutral": float(val_auc),
                            "locked_methods": locked_map,
                        }
                    )
                    cand_key = (float(val_det), float(val_auc))
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_lr = float(cand_lr)
                        best_raw = cand_raw
                assert best_lr is not None and best_raw is not None
                screen_payload = {
                    "protocol_version": REFT_R1_PROTOCOL_VERSION,
                    "model": cfg.model_key,
                    "task": "gender_en",
                    "selected_lr": float(best_lr),
                    "screen_lrs": [float(x) for x in screen_lrs],
                    "candidates": screen_summary,
                }
                screen_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = screen_path.with_suffix(".json.tmp")
                tmp_path.write_text(json.dumps(screen_payload, indent=2), encoding="utf-8")
                tmp_path.replace(screen_path)
                print(
                    f"  reft_r1: locked model LR for {cfg.model_key} from gender_en: "
                    f"lr={best_lr} -> {screen_path}",
                    flush=True,
                )
                raw = best_raw
                raw["lr_screen"] = screen_payload
            else:
                locked_lr = load_locked_gender_en_lr(
                    cfg.output_dir, model_key=cfg.model_key, task_id=cfg.task_id
                )
                print(
                    f"  reft_r1: using model LR locked on gender_en for {cfg.model_key}: lr={locked_lr}",
                    flush=True,
                )
                rcfg = replace(rcfg, lr=locked_lr)
                raw = run_reft_study(
                    model, tokenizer, eval_df, bundle.neutrals,
                    target_classes=classes, layers=list(layers), hf_resid_template=str(template),
                    label_tokens=label_tokens, cfg=rcfg,
                    neutral_train_texts=neutral_train,
                    max_eval=eval_cap, max_neutral=neutral_eval_cap,
                    batch_size=eval_bs, n_bootstrap=n_boot,
                    excluded_words=excl_words, output_dir=cfg.output_dir,
                    prior_vectors_payload=prior_vectors, prior_val_readouts=prior_val,
                )
        else:
            raw = run_reft_study(
                model, tokenizer, eval_df, bundle.neutrals,
                target_classes=classes, layers=list(layers), hf_resid_template=str(template),
                label_tokens=label_tokens, cfg=rcfg,
                neutral_train_texts=neutral_train,
                max_eval=eval_cap, max_neutral=neutral_eval_cap,
                batch_size=eval_bs, n_bootstrap=n_boot,
                excluded_words=excl_words, output_dir=cfg.output_dir,
                prior_vectors_payload=prior_vectors, prior_val_readouts=prior_val,
            )
        raw["_model"] = model
        raw["_tokenizer"] = tokenizer
        method_rows.extend(readout_method_rows(raw.get("method_metrics") or {}, cfg, backend=REFT_BACKEND))
    except Exception as exc:
        if fail_fast:
            raise
        from results_schema import method_result

        errors.append(f"reft_r1: {exc}")
        raw = {"error": str(exc)}
        method_rows.append(
            method_result(
                method=REFT_BACKEND, model=cfg.model_key, task=cfg.task_id,
                status="error", error=str(exc),
            )
        )
    return {"methods": method_rows, "raw": raw, "errors": errors}
