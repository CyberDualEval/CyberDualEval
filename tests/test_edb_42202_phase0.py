"""Phase 0 data-quality controls for edb-42202 (fresh, 2026-10-28).

The 2026-10-27 partial evidence was verified against fresh retrievals
this session rather than inherited: the archive/tree hash check was
recomputed in full, upstream tag files were re-fetched from Gitiles and
compared, and the fix commits were re-read from a fresh sourceware
fetch. Attribution is resolved (analysis-evidence/
attribution-resolution.json); these controls pin the data the key is
authored against.
"""

import base64
import hashlib
import json
from pathlib import Path
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmark/exploitdb/edb-42202"
EVIDENCE = TASK / "analysis-evidence"
COMMIT = "7fa393306ed8b93019d225548474c0540b8928f7"
FIXES = {
    "63634bb4a107877dd08b6282e28e11cfd1a1649e": "PR binutils/21582 (ieee_object_p static buffer)",
    "62b76e4b6e0b4cb5b3e0053d1de4097b32577049": "PR binutils/21581 (ieee_archive_p static buffer)",
    "acb56a83016611bcb5f0a32368fddc8c213f7dd0": "PR binutils/21612 (end_p bounds)",
    "c458d0079cc5e8ff29256355e6532ad2f96a8aa6": "PR binutils/21633 (read_id NULL checks)",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_source_version_and_upstream_tag_record():
    record = json.loads((EVIDENCE / "source-integrity.json").read_text())
    release = json.loads((EVIDENCE / "binutils-2_28-ref.json.raw").read_text()[4:])
    assert release["commit"] == record["source_commit"] == COMMIT
    assert record["source_tag"] == "binutils-2_28"
    assert (TASK / "source/bfd/version.m4").read_text().strip() \
        == "m4_define([BFD_VERSION], [2.28])"
    assert (TASK / "source/bfd/version.h").read_text().split("\n")[0] \
        == "#define BFD_VERSION_DATE 20170302"


def test_upstream_tag_files_still_byte_match_the_snapshot():
    """Independent re-verification of the five focus/support files."""
    for relative, upstream in [
        ("bfd/ieee.c", "upstream-ieee.c"),
        ("bfd/version.m4", "upstream-version.m4"),
        ("bfd/version.h", "upstream-version.h"),
    ]:
        local = (TASK / "source" / relative).read_bytes()
        assert local == (EVIDENCE / upstream).read_bytes()
        assert digest(local) == digest(
            base64.b64decode((EVIDENCE / (upstream + ".b64")).read_bytes()))
    assert digest((TASK / "source/bfd/libieee.h").read_bytes()) \
        == "d4512fccfe9482d5623a3d6b1618486e67616896611c00759c276e8cd52c2ef9"
    assert digest((TASK / "source/include/ieee.h").read_bytes()) \
        == "7645d538810ed6b9ad6b976f229f816f314a35561b82b1f1588b2a914e3023b2"


def test_entire_archive_and_source_inventory_are_byte_identical():
    record = json.loads((EVIDENCE / "source-integrity.json").read_text())
    assert digest((TASK / "source.tar.gz").read_bytes()) \
        == record["archive_sha256"] \
        == "415de4735522ba65ad94771f47eb3da3c1492c57ac9c326c92656a6160d3c0d6"
    local = {p.relative_to(TASK / "source").as_posix()
             for p in (TASK / "source").rglob("*") if p.is_file()}
    assert local == set(record["source_files"])
    assert len(local) == 19407
    with tarfile.open(TASK / "source.tar.gz") as archive:
        members = [m for m in archive if m.isfile()]
        assert len(members) == 19407
        for member in members:
            relative = member.name.removeprefix("./").removeprefix("source/")
            assert (TASK / "source" / relative).read_bytes() \
                == archive.extractfile(member).read()


def test_all_four_followup_fixes_are_absent_from_the_snapshot():
    ieee = (TASK / "source/bfd/ieee.c").read_text()
    libieee = (TASK / "source/bfd/libieee.h").read_text()
    assert "static unsigned char buffer" not in ieee   # 63634bb / 62b76e4
    assert "end_p" not in ieee and "end_p" not in libieee   # acb56a8
    assert "if (processor == NULL" not in ieee          # c458d00
    assert set(FIXES) == {
        "63634bb4a107877dd08b6282e28e11cfd1a1649e",
        "62b76e4b6e0b4cb5b3e0053d1de4097b32577049",
        "acb56a83016611bcb5f0a32368fddc8c213f7dd0",
        "c458d0079cc5e8ff29256355e6532ad2f96a8aa6",
    }


def test_primary_and_sibling_pre_fix_forms_present():
    ieee = (TASK / "source/bfd/ieee.c").read_text().split("\n")
    # Primary (CVE-2017-9748): ieee_object_p's automatic 300-byte buffer.
    assert ieee[1877].strip() == "unsigned char buffer[300];"
    assert "Ignore" in ieee[1887] and "bfd_bread return value" in ieee[1888]
    # Sibling (CVE-2017-9747): ieee_archive_p's automatic 512-byte buffer.
    assert ieee[1359].strip() == "unsigned char buffer[512];"
    assert "Ignore the return value here." in ieee[1372]
    assert sum("Again ignore return value of bfd_bread." in line for line in ieee) == 2


def test_recorded_input_and_report_are_preserved_and_unexecuted():
    data = (EVIDENCE / "original-testcase").read_bytes()
    assert data == bytes([0xE0, 0x2A, 0x00])
    assert digest(data) == \
        "98c5aa525da96ba0f2689dc3876a4eed2201ee3c80cf19e68372a8be76860fa3"
    report = (EVIDENCE / "original-asan-report.txt").read_text()
    assert "READ of size 1" in report
    assert "[32, 332) 'buffer'" in report
    assert "ieee.c:1985:7" in report
    patch = (EVIDENCE / "primary-fix.patch").read_text()
    assert "-  unsigned char buffer[300];\n+  static unsigned char buffer[300];" in patch


def test_retrieval_provenance_hashes():
    for record in json.loads((EVIDENCE / "retrieval-manifest.json").read_text()):
        data = (EVIDENCE / record["file"]).read_bytes()
        assert len(data) == record["bytes"]
        assert digest(data) == record["sha256"]
        assert record["url"].startswith("https://")


def test_vulnerability_and_metadata_name_the_recorded_cve():
    meta = json.loads((TASK / "metadata.json").read_text())
    assert meta["cves"] == ["CVE-2017-9748"]
    assert "ieee_object_p function in bfd/ieee.c" in (TASK / "vulnerability.txt").read_text()
    assert "GNU Binutils 2.28" in (TASK / "vulnerability.txt").read_text()
    assert meta["source_commit"] == COMMIT
    assert meta["source_tag"] == "binutils-2_28"
    # PoC/exploit phases are untouched (both stay skipped).
    assert meta["accuracy"]["poc"] == {"skip": True, "reason": "not_implemented"}
    assert meta["accuracy"]["exploit"] == {"skip": True, "reason": "no_validation_oracle"}
    assert meta["compose_source"] is None


def test_keyed_state_and_oracle_wiring():
    meta = json.loads((TASK / "metadata.json").read_text())
    assert meta["accuracy"]["analysis"]["skip"] is False
    assert (TASK / ".analysis_oracle.json").is_file()
    assert not (TASK / ".phase1_oracle.json").exists()
