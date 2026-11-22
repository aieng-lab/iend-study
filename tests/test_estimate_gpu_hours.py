import math

from scripts import estimate_gpu_hours as eg


def _log(path, model, task, methods, start, end, cost="", extra=""):
    path.write_text(
        f"Job started: {start}\nTrain command: X=1 {extra}\n"
        f"Running: python run_study.py --model {model} --task {task} --methods {methods} --suite core\n"
        f"{cost}Wrote /w/runs/{model}/{task}/results.json status=ok methods=3\nJob finished: {end}\n",
        encoding="utf-8",
    )


def test_parse_log_fresh_and_reuse(tmp_path):
    t0, t1 = "Mon Oct 12 10:00:00 AM CEST 2026", "Mon Oct 12 01:00:00 PM CEST 2026"
    _log(tmp_path / "a.out", "m", "t", "gradiend", t0, t1, cost="  [cost] train:gradiend:x: 10.0s peak_cuda=1GB\n")
    _log(tmp_path / "b.out", "m", "t", "gradiend", t0, t1)
    _log(tmp_path / "c.out", "m", "t", "gradiend,actiend", t0, t1)
    a, b, c = (eg.parse_log(tmp_path / n) for n in ("a.out", "b.out", "c.out"))
    assert (a.kind, round(a.wall_h, 2)) == ("fresh", 3.0)
    assert b.kind == "reuse"
    assert c is None  # multi-method jobs are not per-method samples


def test_lr_search_and_smoke_are_classified_apart(tmp_path):
    t0, t1 = "Mon Oct 12 10:00:00 AM CEST 2026", "Mon Oct 12 11:00:00 AM CEST 2026"
    _log(tmp_path / "a.out", "m", "t", "gradiend", t0, t1, extra="TUNE_LR=1")
    assert eg.parse_log(tmp_path / "a.out").kind == "lr_search"


def test_task_weights_are_relative_to_each_models_mean():
    mk = lambda m, t, h: eg.Sample(m, t, "x", h, "fresh", "l")  # noqa: E731
    w = eg.task_weights([mk("a", "t1", 1), mk("a", "t2", 4), mk("b", "t1", 10), mk("b", "t2", 40)])
    assert math.isclose(w["t2"] / w["t1"], 4.0)


def test_scaling_fit_recovers_exponent_and_flags_assumption():
    a, b, how = eg.fit_scaling([(1e8, 1.0), (1e10, 10.0)], 1.0)
    assert math.isclose(b, 0.5, abs_tol=1e-9) and how.startswith("fit")
    _, b1, how1 = eg.fit_scaling([(1e9, 2.0)], 0.8)
    assert b1 == 0.8 and how1.startswith("assumed")


def test_estimate_scales_unmeasured_model_and_counts_gpus():
    mk = lambda m, h: eg.Sample(m, "t", "gradiend", h, "fresh", "l")  # noqa: E731
    est = eg.estimate(
        [mk("small", 1.0), mk("big", 10.0)],
        {("huge", "gradiend"): ["t", "t"]},
        {"small": 1e8, "big": 1e10, "huge": 1e11},
        {("huge", "gradiend"): 4},
    )[0]
    assert est.n_jobs == 2 and est.gpus == 4
    assert math.isclose(est.wall_h, 10 ** 1.5, rel_tol=1e-6)
    assert math.isclose(est.gpu_h, 2 * est.wall_h * 4)


def test_packing_loss_for_three_gpu_jobs():
    e = eg.Estimate("m", "x", 1, 10.0, 3, "")
    assert math.isclose(eg.packed_gpu_hours([e]), 30 * 8 / 6)


def test_jobs_that_fell_back_to_cpu_are_not_samples(tmp_path):
    t0, t1 = "Mon Oct 12 10:00:00 AM CEST 2026", "Mon Oct 12 01:00:00 PM CEST 2026"
    _log(tmp_path / "a.out", "m", "t", "sae", t0, t1, cost="  [cost] sae_select:L0: 10.0s\n")
    assert eg.parse_log(tmp_path / "a.out") is not None
    (tmp_path / "a.err").write_text("UserWarning: CUDA initialization: CUDA unknown error", encoding="utf-8")
    assert eg.parse_log(tmp_path / "a.out") is None
