from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    return (ROOT / "slurm" / name).read_text(encoding="utf-8")


def test_viserion_is_excluded_by_default_and_can_be_cleared():
    env = _read("gradiend_sae.env.sh")
    assert ': "${SLURM_EXCLUDE_NODES=viserion,skadi}"' in env  # "-" (not ":-"): an explicit empty value disables it
    assert "SLURM_EXCLUDE_NODES" in env.split("export SLURM_LOG_DIR", 1)[1].splitlines()[0]


def test_every_gpu_submitter_passes_exclude():
    for name in ("study_array.sh", "submit_train.sh"):
        text = _read(name)
        assert '--exclude="${SLURM_EXCLUDE_NODES}"' in text, name
        assert '"${exclude_args[@]}"' in text or '"${EXCLUDE_ARGS[@]}"' in text, name


def test_sourcing_the_env_file_really_sets_the_default():
    """`${VAR-default}` only substitutes; the default must be ASSIGNED or --exclude is never passed (it was not)."""
    import os
    import shutil
    import subprocess

    import pytest

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    script = f'source "{(ROOT / "slurm" / "gradiend_sae.env.sh").as_posix()}" >/dev/null 2>&1; printf "[%s]" "$SLURM_EXCLUDE_NODES"'
    run = lambda env: subprocess.run([bash, "-c", script], capture_output=True, text=True, env=env).stdout
    base = {k: v for k, v in os.environ.items() if k != "SLURM_EXCLUDE_NODES"}
    assert run(base) == "[viserion,skadi]"
    assert run({**base, "SLURM_EXCLUDE_NODES": ""}) == "[]"
