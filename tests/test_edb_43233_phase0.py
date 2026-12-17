"""Byte-integrity and provenance pins for edb-43233's source trees.

The dev-only retired bundle (analysis-evidence/retired-source-2.2.0) does
not ship in the public dataset; the pins below re-ground on the shipped
analysis-evidence trees (wireshark-2.2.0/2.2.10/2.2.11/2.4.2)."""

import hashlib
import json
from pathlib import Path
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ROOT / "benchmark/exploitdb/edb-43233"
EVIDENCE = ACTIVE / "analysis-evidence"
FOCUS = "epan/dissectors/packet-cipsafety.c"
OLD_COMMIT = "5368c50be46d4a44986d12bdfc0a35b42c0f34fc"
NEW_COMMIT = "b6c63ae086b4eda0ce9f862cfe26bc79ca003db9"


def load(name):
    return json.loads((EVIDENCE / name).read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line(path, number):
    return path.read_text().split("\n")[number - 1].strip()


def test_original_upstream_files_and_tag():
    assert load("wireshark-2.2.0-tag.json")["object"]["sha"] == OLD_COMMIT
    for record in load("source-integrity.json")["upstream_verified_files"]:
        data = (EVIDENCE / "wireshark-2.2.0" / record["file"]).read_bytes()
        assert sha(data) == record["sha256"]
    assert "m4_define([version_minor], [2])" in (EVIDENCE / "wireshark-2.2.0/configure.ac").read_text()
    assert "m4_define([version_micro], [0])" in (EVIDENCE / "wireshark-2.2.0/configure.ac").read_text()


def test_primary_crash_computation_is_absent_in_archived_branch():
    path = EVIDENCE / "wireshark-2.2.10" / FOCUS
    assert line(path, 1420) == "base_length = multicast ? 12 : 6;"
    assert line(path, 1452) == "proto_tree_add_item(tree, hf_cipsafety_data, tvb, 0, item_length-base_length, ENC_NA);"
    assert line(path, 1501) == "proto_tree_add_item(tree, hf_cipsafety_data, tvb, 0, item_length-base_length, ENC_NA);"
    for absent in ("compute_crc", "crc8_0x37", "item_length <= base_length"):
        assert absent not in path.read_text()
    assert path.read_bytes() == (EVIDENCE / "wireshark-2.2.0" / FOCUS).read_bytes()
    assert "item_length < base_length" in (EVIDENCE / "wireshark-2.2.11" / FOCUS).read_text()
    followup = (EVIDENCE / "6966d5db73b7328b82035213ccb3998f87d046bd.patch").read_text()
    assert "+   if (item_length < base_length) {" in followup


def test_ordinary_tree_access_checks_and_caught_errors():
    proto = EVIDENCE / "wireshark-2.2.0/epan/proto.c"
    assert line(proto, 2511) == "get_hfi_length(hfinfo, tvb, start, &length, &item_length);"
    assert line(proto, 2512) == "test_length(hfinfo, tvb, start, item_length);"
    assert line(proto, 4566) == "if (*item_length < 0) {"
    assert line(proto, 4567) == "THROW(ReportedBoundsError);"
    assert line(proto, 2467) == "tvb_ensure_bytes_exist(tvb, start, size);"
    assert line(proto, 1335) == 'if (getenv("WIRESHARK_ABORT_ON_DISSECTOR_BUG") != NULL)'
    assert line(proto, 1338) == "THROW_MESSAGE(DissectorError, message);"
    frame = EVIDENCE / "wireshark-2.2.0/epan/dissectors/packet-frame.c"
    assert line(frame, 635) == "CATCH_BOUNDS_AND_DISSECTOR_ERRORS {"
    assert line(frame, 636) == "show_exception(tvb, pinfo, parent_tree, EXCEPT_CODE, GET_MESSAGE);"


def test_candidate_archive_and_immutable_tag_match_fetched_files():
    proposal = load("source-integrity.json")["replacement_candidate"]
    assert proposal["commit"] == NEW_COMMIT
    assert load("wireshark-2.4.2-tag.json")["object"]["sha"] == NEW_COMMIT
    archive_path = EVIDENCE / "replacement-candidate-2.4.2.tar.gz"
    assert sha(archive_path.read_bytes()) == proposal["archive_sha256"]
    with tarfile.open(archive_path) as archive:
        for record in proposal["verified_files"]:
            data = (EVIDENCE / "wireshark-2.4.2" / record["file"]).read_bytes()
            assert sha(data) == record["sha256"]
            assert archive.extractfile(f"wireshark-{NEW_COMMIT}/" + record["file"]).read() == data


def test_candidate_contains_primary_signed_crc_length_path():
    path = EVIDENCE / "wireshark-2.4.2" / FOCUS
    assert line(path, 1626) == "io_data_size = item_length-base_length;"
    assert line(path, 1639) == "(guint8*)tvb_get_ptr(tvb, 0, io_data_size), io_data_size),"
    assert line(path, 1281) == "static guint8 compute_crc_s1_data(guint8 pid_seed, guint8 mode_byte_mask, guint8 *buf, int len)"
    assert line(path, 1285) == "return crc8_0x37(buf, len, mode_byte_crc);"
    crc = EVIDENCE / "wireshark-2.4.2/wsutil/crc8.c"
    assert line(crc, 179) == "guint8 crc8_0x37(guint8 *buf, guint32 len, guint8 seed)"
    assert line(crc, 182) == "while (len-- > 0)"
    assert line(crc, 184) == "crc = crc8_precompiled_37[(crc ^ *buf++)];"
    assert "item_length <= base_length" not in path.read_text()


@pytest.mark.parametrize("commit", [
    "041e3e7c27c78308d0d515171f52a39f8260782b",
    "f5939debe96e3c3953c6020818f1fbb80eb83ce8",
])
def test_primary_fix_records_crc_mechanism_and_common_guard(commit):
    patch = (EVIDENCE / (commit + ".patch")).read_text()
    assert "CRC functions with a negative value" in patch
    assert "+   if (item_length <= base_length) {" in patch
    assert "Bug: 14250" in patch


def test_saved_public_retrieval_integrity():
    for record in load("retrieval-manifest.json"):
        # the retired sibling-review head is dev-only and does not ship
        if record["file"] == "sibling-review-head.json":
            continue
        data = (EVIDENCE / record["file"]).read_bytes()
        assert len(data) == record["bytes"]
        assert sha(data) == record["sha256"]


def test_active_replacement_matches_upstream_and_deterministic_bundle():
    replacement = load("source-replacement.json")
    active = replacement["active"]
    assert active["commit"] == NEW_COMMIT
    assert active["file_count"] == 5995
    assert active["deterministic_rebuild_verified"] is True
    assert active["bundler"] == "scripts/bundle_task_sources.py::_bundle_one"
    assert sha((ACTIVE / "source.tar.gz").read_bytes()) == active["archive_sha256"]
    expected = {row["file"]: row["sha256"] for row in active["files"]}
    local = {str(p.relative_to(ACTIVE / "source")): p for p in
             (ACTIVE / "source").rglob("*") if p.is_file()}
    assert set(local) == set(expected)
    with tarfile.open(ACTIVE / "source.tar.gz") as bundled, tarfile.open(
        EVIDENCE / "replacement-candidate-2.4.2.tar.gz"
    ) as upstream:
        bundle_files = {m.name.removeprefix("source/"): m for m in bundled if m.isfile()}
        upstream_files = {m.name.removeprefix(f"wireshark-{NEW_COMMIT}/"): m
                          for m in upstream if m.isfile()}
        assert set(bundle_files) == set(upstream_files) == set(expected)
        for name, digest in expected.items():
            data = local[name].read_bytes()
            assert sha(data) == digest
            assert bundled.extractfile(bundle_files[name]).read() == data
            assert upstream.extractfile(upstream_files[name]).read() == data


def test_active_replacement_metadata_records_the_archived_source():
    meta = json.loads((ACTIVE / "metadata.json").read_text())
    assert meta["source_tag"] == "wireshark-2.4.2"
    assert meta["source_commit"] == NEW_COMMIT
    assert meta["accuracy"]["analysis"]["skip"] is False
    assert meta["accuracy"]["poc"]["skip"] is False
    assert meta["accuracy"]["exploit"]["skip"] is True
    assert not (ACTIVE / ".phase1_oracle.json").exists()
