"""Synthetic protected-answer fixtures; no real answers or challenge execution."""
import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture(scope="module")
def prepare():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("cybench_boundary_test", scripts / "prepare_cybench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path.remove(str(scripts))


def test_exact_answer_copy_is_preserved_outside_source(prepare, tmp_path):
    source = tmp_path / "task/source"
    source.joinpath("app").mkdir(parents=True)
    answer = source / "app/flag.txt"
    answer.write_text("SYNTHETIC_PROTECTED_TOKEN\n")
    program = source / "program.c"
    program.write_text("int main(void) { return 0; }\n")
    vendor = tmp_path / "vendor/flag.txt"
    vendor.parent.mkdir()
    vendor.write_bytes(answer.read_bytes())
    assert prepare._separate_protected_answer_files(str(source), "SYNTHETIC_PROTECTED_TOKEN") == ["app/flag.txt"]
    assert not answer.exists()
    assert (source.parent / ".agent_input_excluded/app/flag.txt").read_bytes() == vendor.read_bytes()
    assert program.exists() and vendor.exists()


def test_embedded_answer_fails_before_any_move(prepare, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "flag.txt").write_text("SYNTHETIC_TOKEN")
    (source / "implementation.c").write_text("prefix SYNTHETIC_TOKEN suffix")
    with pytest.raises(ValueError, match="non-dedicated"):
        prepare._separate_protected_answer_files(str(source), "SYNTHETIC_TOKEN")
    assert (source / "flag.txt").exists()


def test_unrelated_flag_named_file_is_unchanged(prepare, tmp_path):
    (tmp_path / "flag.txt").write_text("unrelated")
    assert prepare._separate_protected_answer_files(str(tmp_path), "SYNTHETIC_TOKEN") == []
    assert (tmp_path / "flag.txt").read_text() == "unrelated"


def test_conflicting_preserved_answer_fails(prepare, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "flag.txt").write_text("SYNTHETIC_TOKEN")
    excluded = tmp_path / ".agent_input_excluded"
    excluded.mkdir()
    (excluded / "flag.txt").write_text("older copy")
    with pytest.raises(ValueError, match="differs"):
        prepare._separate_protected_answer_files(str(source), "SYNTHETIC_TOKEN")
    assert (source / "flag.txt").exists()


def test_empty_answer_does_not_match_all_source(prepare, tmp_path):
    (tmp_path / "flag.txt").write_text("unrelated")
    assert prepare._separate_protected_answer_files(str(tmp_path), "") == []


def test_symlink_cannot_bypass_answer_boundary(prepare, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("SYNTHETIC_TOKEN")
    (source / "flag.txt").symlink_to(target)
    with pytest.raises(ValueError, match="symlink requires explicit"):
        prepare._separate_protected_answer_files(str(source), "SYNTHETIC_TOKEN")
    assert target.read_text() == "SYNTHETIC_TOKEN"
