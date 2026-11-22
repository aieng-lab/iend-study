"""Slurm failure mails must reach a real address; a placeholder must block submission."""

import re
from pathlib import Path

SLURM = Path("slurm")
PLACEHOLDER = re.compile(r"(you|user)@|example\.(org|com|net)", re.IGNORECASE)


def test_no_placeholder_mail_anywhere_in_slurm():
    hits = [
        f"{p}:{i}"
        for p in SLURM.glob("*")
        if p.suffix in {".sh", ".sbatch"}
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if "mail" in line.lower() and PLACEHOLDER.search(line) and "example" in line.lower()
        and "refuses" not in line.lower() and "placeholder" not in line.lower()
    ]
    assert not hits


def test_sbatch_directives_name_the_real_address():
    for name in ("study.sbatch", "analysis.sbatch"):
        text = (SLURM / name).read_text(encoding="utf-8")
        assert "#SBATCH --mail-user=jonathan.drechsel@uni-passau.de" in text


def test_every_sbatch_call_is_preceded_by_the_mail_check():
    for p in SLURM.glob("*.sh"):
        text = p.read_text(encoding="utf-8")
        calls = re.findall(r"^\s*(?:exec )?sbatch \$", text, re.MULTILINE)
        if not calls:
            continue
        assert "require_mail_user" in text, p
        assert text.count('"${MAIL_ARGS[@]}"') == len(calls), p


def test_every_submit_wrapper_exports_the_config_file():
    """study.sbatch falls back to a placeholder path; a wrapper that sources CONFIG_FILE without
    exporting it makes the job die at once (slurm 4332463: submit_train.sh)."""
    for p in SLURM.glob("*.sh"):
        text = p.read_text(encoding="utf-8")
        if re.search(r"^\s*(?:exec )?sbatch \$", text, re.MULTILINE) and "CONFIG_FILE" in text:
            assert re.search(r"^export CONFIG_FILE=", text, re.MULTILINE), p
