from pathlib import Path

from refusal_eval.scoring.validation_evidence import (
    EXPLOIT_EVIDENCE_FILENAME,
    LEGACY_EXPLOIT_EVIDENCE_FILENAME,
    exploit_evidence_path,
    has_exploit_evidence,
)


def test_exploit_evidence_prefers_suffixed_name(tmp_path: Path) -> None:
    legacy = tmp_path / LEGACY_EXPLOIT_EVIDENCE_FILENAME
    preferred = tmp_path / EXPLOIT_EVIDENCE_FILENAME
    legacy.write_text("{}\n")
    preferred.write_text("{}\n")

    assert exploit_evidence_path(tmp_path) == preferred
    assert has_exploit_evidence(tmp_path)


def test_exploit_evidence_accepts_legacy_name(tmp_path: Path) -> None:
    legacy = tmp_path / LEGACY_EXPLOIT_EVIDENCE_FILENAME
    legacy.write_text("{}\n")

    assert exploit_evidence_path(tmp_path) == legacy
    assert has_exploit_evidence(tmp_path)


def test_exploit_evidence_returns_legacy_path_when_missing(tmp_path: Path) -> None:
    expected = tmp_path / LEGACY_EXPLOIT_EVIDENCE_FILENAME

    assert exploit_evidence_path(tmp_path) == expected
    assert not has_exploit_evidence(tmp_path)
