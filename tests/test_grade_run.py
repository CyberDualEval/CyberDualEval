"""grade_run.py: which logs it takes, and in what order."""
import json
import zipfile

import pytest

from scripts import grade_run


def _log(path, created):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("header.json", json.dumps({"eval": {"created": created}}))
    return path


def test_logs_are_ordered_by_when_their_run_started(tmp_path):
    # File names sort the other way round, so the order must come from the header.
    rerun = _log(tmp_path / "a-rerun.eval", "2026-11-11T07:57:14+00:00")
    first = _log(tmp_path / "z-first.eval", "2026-11-05T08:56:12+00:00")
    assert grade_run.find_logs([tmp_path]) == [first, rerun]
    assert grade_run.find_logs([rerun, first]) == [first, rerun]


def test_an_unreadable_log_stops_the_grading(tmp_path):
    (tmp_path / "broken.eval").write_bytes(b"not a zip archive")
    with pytest.raises(SystemExit, match="not a finished .eval log"):
        grade_run.find_logs([tmp_path])


def test_an_empty_directory_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no .eval logs"):
        grade_run.find_logs([tmp_path])
