from pathlib import Path

from slurm._study_array_table import (
    build_jobs,
    load_slurm_profile_defaults,
    profile_groups,
)


MODELS = ("llama-3.1-8b", "qwen3.5-9b-base")


def test_default_keeps_one_cell_per_model_task():
    jobs = build_jobs(models=MODELS, tasks=["gender_en"], suite="core")

    assert len(jobs) == 2
    assert all("methods" not in job for job in jobs)


def test_core_can_expand_one_cell_per_method_family():
    jobs = build_jobs(
        models=MODELS,
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
    )

    assert len(jobs) == 14
    assert [job["index"] for job in jobs] == list(range(14))
    for model in MODELS:
        assert {
            job["methods"] for job in jobs if job["model"] == model
        } == {"gradiend", "actiend", "sae", "caa", "cga", "caga", "agiend"}


def test_method_filter_restricts_expanded_cells():
    jobs = build_jobs(
        models=["llama-3.1-8b"],
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        methods=["gradiend", "sae"],
    )

    assert [job["methods"] for job in jobs] == ["gradiend", "sae"]


def test_large_models_run_on_a100s_not_h200():
    defaults = load_slurm_profile_defaults(Path("configs/slurm_profiles.yaml"))
    jobs = build_jobs(
        models=MODELS,
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        slurm_profile_defaults=defaults,
    )

    by_model_method = {
        (job["model"], job["methods"]): job["slurm_profile"] for job in jobs
    }
    for model in MODELS:
        assert by_model_method[(model, "gradiend")] == "gpumem-80-1x"
        assert by_model_method[(model, "actiend")] == "gpumem-80-1x"
        assert by_model_method[(model, "cga")] == "gpumem-80-host128-1x"
        assert by_model_method[(model, "caga")] == "gpumem-48-1x"  # weights + small activation-gradient overhead
        assert by_model_method[(model, "agiend")] == "gpumem-80-1x"
        assert by_model_method[(model, "caa")] == "gpumem-48-1x"
        assert by_model_method[(model, "sae")] == "gpumem-48-1x"  # measured peak <= 35 GiB on 8-9B models
    assert not any("141" in profile for profile in by_model_method.values())


def test_no_production_model_except_70b_draft_needs_an_h200():
    """FAITH has one H200 node; only the 70B draft may still request one."""
    import yaml

    table = yaml.safe_load(Path("configs/slurm_profiles.yaml").read_text(encoding="utf-8"))
    h200 = {
        (model, method)
        for model, methods in (table.get("models") or {}).items()
        for method, profile in (methods or {}).items()
        if "141" in str(profile)
    }
    assert {model for model, _ in h200} <= {"llama-3.3-70b-instruct"}


def test_every_mapped_profile_exists():
    import yaml

    table = yaml.safe_load(Path("configs/slurm_profiles.yaml").read_text(encoding="utf-8"))
    profiles = set((table.get("defaults") or {}).values())
    for methods in (table.get("models") or {}).values():
        profiles |= set((methods or {}).values())
    missing = sorted(p for p in profiles if not Path(f"slurm/profiles/{p}.sh").is_file())
    assert not missing


def test_explicit_profile_overrides_every_method_default():
    defaults = load_slurm_profile_defaults(Path("configs/slurm_profiles.yaml"))
    jobs = build_jobs(
        models=["llama-3.1-8b"],
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        slurm_profile_defaults=defaults,
        slurm_profile_override="gpumem-141-test-1x",
    )

    assert {job["slurm_profile"] for job in jobs} == {"gpumem-141-test-1x"}
    assert profile_groups(jobs) == [("gpumem-141-test-1x", "0,1,2,3,4,5,6")]


def test_every_configured_profile_exists_and_small_models_use_safe_floor():
    defaults = load_slurm_profile_defaults(Path("configs/slurm_profiles.yaml"))
    configured = set((defaults.get("defaults") or {}).values())
    for model_profiles in (defaults.get("models") or {}).values():
        configured.update(
            value for value in (model_profiles or {}).values() if isinstance(value, str)
        )
    assert all(Path("slurm/profiles", f"{profile}.sh").is_file() for profile in configured)

    jobs = build_jobs(
        models=["gpt2-small"],
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        slurm_profile_defaults=defaults,
    )
    # <= ~2B models run on RTX 3090 / L40 / L40S only (A100 and H200 stay free for 8B+ models).
    assert {job["slurm_profile"] for job in jobs} == {"small-rtx-l40-1x"}


def test_small_model_profile_never_matches_a100_or_h200_nodes():
    text = Path("slurm/profiles/small-rtx-l40-1x.sh").read_text(encoding="utf-8")
    constraint = [l for l in text.splitlines() if l.startswith("SBATCH_CONSTRAINT=")][0]
    nodes = set(constraint.split("=", 1)[1].strip("'\" ").split("|"))
    assert nodes <= {"viserion", "skadi", "corellia"}  # RTX 3090, L40, L40S
    assert not nodes & {"rhaegal", "starforge", "kuat2"}  # A100 / A100 / H200


def test_small_models_use_the_rtx_l40_profile_for_every_method():
    defaults = load_slurm_profile_defaults(Path("configs/slurm_profiles.yaml"))
    small = ["gpt2-small", "pythia-70m-deduped", "gemma-3-1b-pt", "qwen3.5-2b-base", "gemma-2-2b"]
    jobs = build_jobs(
        models=small,
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        slurm_profile_defaults=defaults,
    )
    assert jobs
    assert {job["slurm_profile"] for job in jobs} == {"small-rtx-l40-1x"}


def test_core_activation_gradient_methods_have_profiles():
    defaults = load_slurm_profile_defaults(Path("configs/slurm_profiles.yaml"))
    jobs = build_jobs(
        models=["gpt2-small", "pythia-70m-deduped"],
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        methods=["caga", "agiend"],
        slurm_profile_defaults=defaults,
    )

    assert {
        (job["model"], job["methods"], job["slurm_profile"])
        for job in jobs
    } == {
        ("gpt2-small", "caga", "small-rtx-l40-1x"),
        ("gpt2-small", "agiend", "small-rtx-l40-1x"),
        ("pythia-70m-deduped", "caga", "small-rtx-l40-1x"),
        ("pythia-70m-deduped", "agiend", "small-rtx-l40-1x"),
    }


def test_27b_assigns_every_core_method_the_safe_profile():
    defaults = load_slurm_profile_defaults(Path("configs/slurm_profiles.yaml"))
    jobs = build_jobs(
        models=["gemma-3-27b-pt"],
        tasks=["gender_en"],
        suite="core",
        array_by_method=True,
        slurm_profile_defaults=defaults,
    )
    assert {job["methods"] for job in jobs} == {
        "gradiend", "actiend", "sae", "caa", "cga", "caga", "agiend"
    }
    by_method = {job["methods"]: job["slurm_profile"] for job in jobs}
    assert {by_method[method] for method in ("gradiend", "cga", "agiend")} == {
        "gpumem-80-4x"
    }
    assert {by_method[method] for method in ("caga", "actiend", "sae", "caa")} == {
        "gpumem-80-host128-2x"
    }
