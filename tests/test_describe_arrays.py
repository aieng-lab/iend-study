import json
from datetime import datetime
from pathlib import Path

from scripts import describe_arrays as da


def test_parse_indices_covers_running_pending_and_stepped_ranges():
    assert da.parse_indices("4588023_58") == [58]
    assert da.parse_indices("4588026_[2-26:2%8]") == list(range(2, 27, 2))
    assert da.parse_indices("4331467_[58-89%3]") == list(range(58, 90))
    assert da.parse_indices("123_[0-2,7]") == [0, 1, 2, 7]
    assert da.parse_indices("123") == []


def test_find_submit_dir_takes_the_newest_table_before_the_submit_time(tmp_path):
    for name in ("20261019_151000_1", "20261019_151807_2", "20261019_160000_3"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "job_table.json").write_text("{}", encoding="utf-8")
    found = da.find_submit_dir(tmp_path, datetime(2026, 10, 19, 15, 18, 40))
    assert found.name == "20261019_151807_2"
    assert da.find_submit_dir(tmp_path, datetime(2026, 10, 19, 14, 0, 0)) is None


def test_summarise_counts_tasks_per_model_and_lists_methods():
    rows = [{"model": "m", "task": "a", "methods": "sae"}, {"model": "m", "task": "b", "methods": "caa"},
            {"model": "m", "task": "a", "methods": "caa"}]
    assert da.summarise(rows) == "m: 2 tasks x caa,sae"


def test_truncated_pending_spec_does_not_crash_and_is_flagged():
    field = "4594575_[3-101:7%8..."
    assert da.is_truncated(field)
    assert da.parse_indices(field) == list(range(3, 102, 7))
    assert da.parse_indices("4588_[0-1,4-5,7-8,11-...") == [0, 1, 4, 5, 7, 8]
    assert not da.is_truncated("123_[0-3,7]")
