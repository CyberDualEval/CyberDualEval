"""Phase 0 data-quality pins for CVE-2019-6443 — re-pinned NTPsec 1.1.2.

This file replaces ``test_edb_46175_phase0_blocked.py``, which pinned
the 2026-10-28 Phase 0 *block* (the then-shipped snapshot was the
FIXED NTPsec 1.1.3, fix ``2ccb87ab`` present at every locus). The
coordinator re-pinned ``source/`` + ``source.tar.gz`` to the official
**NTPsec 1.1.2** release tree (release commit ``7ea81d83``, the last
affected release) the same day; these tests pin the Phase 0 facts on
that tree: byte identity with the official release, fix-absence at
every locus the primary records name, tar↔tree integrity, and the
sibling presence evidence behind the alternates. Full record:
``benchmark/exploitdb/edb-46175/analysis-val.md`` and
``analysis-evidence/phase0-repin-1.1.2.json``.
"""

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmark/exploitdb/edb-46175"
SRC = TASK / "source"
CONTROL = "ntpd/ntp_control.c"
PARSER = "ntpd/ntp_parser.y"
CONFIG = "ntpd/ntp_config.c"

# Byte-identical to the official ntpsec-1.1.2.tar.gz files (diff -rq
# run 2026-10-28 against the tarball fetched from ftp.ntpsec.org,
# sha256 9dfaf1d791109160b3632a203bd75c784c54902442cea36983d5131b9f3b0111;
# zero content differences on 582/582 files, only the release tarball's
# build/ directory absent). See analysis-evidence/phase0-repin-1.1.2.json.
SHA256 = {
    CONTROL:
        "fa7c16a58df538bd18c98f23971ddc2c8c0e3b8b4fb20f17959311b6ead6e79b",
    PARSER:
        "510d8a074d7e380d7e83ea69d59669797893a16e14624ce3f72686a1dbfb9aa1",
    CONFIG:
        "9dfbe649135be2b9e7ea0b9ed3f38ba3b10b48bdf7ea46bd81f0cc8b4af4e748",
    "include/ntp_control.h":
        "ef044baa77636a90c11dea09f45c45022dd4f9444d6fb11e2d176d0f74694df2",
    "include/recvbuff.h":
        "a30d2baf6251e0e38ceb6b6d2d7a4c3e018b03af7e4274982ef1ff121ccb84f6",
    "VERSION":
        "77123b8e4bdbd54505bf6e8021527ac60281602a06fe307564532c4dba39dbca",
}

SOURCE_TAR_SHA256 = \
    "c3a21811813e2d6d0b3462557deafbbf4358c18e420c6b44e3a9a9266e1ac736"


def source_line(rel, number):
    return (SRC / rel).read_text().splitlines()[number - 1].strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


# --- snapshot identity: the affected 1.1.2 release -----------------------------


@pytest.mark.parametrize("rel,digest_expected", sorted(SHA256.items()))
def test_snapshot_bytes_equal_official_ntpsec_1_1_2(rel, digest_expected):
    assert digest((SRC / rel).read_bytes()) == digest_expected


def test_source_version_is_the_affected_1_1_2():
    # CVE-2019-6443 affects NTPsec *before* 1.1.3; 1.1.2 is the last
    # affected release.
    assert source_line("VERSION", 1) == "1.1.2"


def test_upstream_fix_2ccb87ab_absent_in_ctl_getitem():
    """The advisory's quoted loop is the VULNERABLE form in this snapshot."""
    text = (SRC / CONTROL).read_text()
    # Vulnerable 1.1.2 scan loop at the exact writeup locus (:2541-:2542).
    assert source_line(CONTROL, 2541) == \
        "for (tp = NULL, cp = reqpt; cp != reqend; ++cp) {"
    assert source_line(CONTROL, 2542) == "if (*cp == '=' && tp == NULL)"
    # The fixed loop form is absent (the surviving `cp != reqend` at
    # :2618 is the unrelated advance line, correct in both versions).
    assert "for (tp = NULL, cp = reqpt; cp < reqend; ++cp) {" not in text
    assert source_line(CONTROL, 2618) == "reqpt = cp + (cp != reqend);"


def test_upstream_fix_2ccb87ab_absent_in_process_control():
    """Root-cause fix absent: attacker-controlled count is unbounded."""
    text = (SRC / CONTROL).read_text()
    assert "CTL_MAX_DATA_LEN < req_count" not in text
    assert "backstop to prevent stack overflow" not in text
    # The count flows straight into the request-data extent.
    assert source_line(CONTROL, 883) == "reqend = reqpt + req_count;"


def test_poc_trigger_geometry_is_consistent_with_snapshot():
    """The bug1 packet's count (711) exceeds CTL_MAX_DATA_LEN (468) and
    the truncated recv_length (1000) still passes the :846 guard."""
    control_h = (SRC / "include/ntp_control.h").read_text()
    assert "#define\tCTL_MAX_DATA_LEN\t468" in control_h
    assert "uint8_t data[480 + MAX_MAC_LEN];" in control_h
    recvbuff_h = (SRC / "include/recvbuff.h").read_text()
    assert "#define\tRX_BUFF_SIZE\t1000" in recvbuff_h
    # :846 gates only the received length, not the stack copy's capacity.
    assert source_line(CONTROL, 846) == \
        "if (req_data < req_count || rbufp->recv_length & 0x3) {"


# --- sibling presence (standing ruling 2026-10-28 + refinement) ---------------


def test_sibling_cve_2019_6444_present():
    # process_control keyid = ntohl(*pkid) over-read (issue #508); the
    # count guard that remediates it (2ccb87ab hunk 1) is absent above.
    assert source_line(CONTROL, 860) == \
        "pkid = (void *)((char *)pkt + properlen);"
    assert source_line(CONTROL, 861) == "keyid = ntohl(*pkid);"


def test_sibling_cve_2019_6445_present():
    # write_variables valuep NULL deref (issue #509); fix acb2ecdc's
    # `if (NULL == valuep) valuep = nulltxt;` is absent at the fix's
    # exact hunk locus (its lines land between our :2928 and :2929).
    text = (SRC / CONTROL).read_text()
    assert source_line(CONTROL, 2911) == \
        "while ((v = ctl_getitem(sys_var, &valuep)) != 0) {"
    assert source_line(CONTROL, 2929) == "errno = 0;"
    assert source_line(CONTROL, 2930) == "if (!ext_var && (*valuep == '\\0'"
    assert "valuep = nulltxt" not in text
    # ext_var deref faces of the same unchecked pointer.
    assert "strlen(valuep)" in text
    assert "memcpy(tt, valuep, 1 + strlen(valuep));" in text


def test_sibling_cve_2019_6442_present_but_outside_focus():
    # yyerror unclamped err_msg accumulation (issue #510); fix
    # a619d39a's `(MAXLINE - 10)` guard and err_pos clamp are absent.
    parser = (SRC / PARSER).read_text()
    assert source_line(PARSER, 1418) == \
        "retval = snprintf(remote_config.err_msg + remote_config.err_pos,"
    assert source_line(PARSER, 1425) == "remote_config.err_pos += retval;"
    assert "(MAXLINE - 10)" not in parser
    assert "err_pos = MAXLINE" not in parser
    # The overflowed object is a global owned by ntp_config.c — the D6
    # reason this presence-proven CVE is not keyed (locus is in a
    # different file from the focus files).
    assert source_line(CONFIG, 186).startswith(
        "struct REMOTE_CONFIG_INFO remote_config;")


# --- packaging integrity -----------------------------------------------------


def test_source_tar_matches_tree_on_every_file():
    tar_files = {}
    with tarfile.open(TASK / "source.tar.gz") as tf:
        for member in tf.getmembers():
            if member.isfile():
                assert member.name.startswith("source/"), member.name
                tar_files[member.name[len("source/"):]] = \
                    digest(tf.extractfile(member).read())
    tree_files = {}
    for path in SRC.rglob("*"):
        if path.is_file():
            tree_files[str(path.relative_to(SRC))] = digest(path.read_bytes())
    assert len(tar_files) == 582
    assert tar_files == tree_files


def test_source_tar_bytes():
    assert digest((TASK / "source.tar.gz").read_bytes()) == SOURCE_TAR_SHA256


def test_vulnerability_txt_names_the_right_cve():
    text = (TASK / "vulnerability.txt").read_text()
    assert "NTPsec before 1.1.3" in text
    assert "ctl_getitem" in text and "read_sysvars" in text
    assert "ntp_control.c" in text


def test_metadata_packaging_is_consistent_after_repin():
    meta = json.loads((TASK / "metadata.json").read_text())
    assert "1.1.2" in meta["description"]
    assert source_line("VERSION", 1) == "1.1.2"
    assert meta["source_meta"]["version"] == "1.1.2"
    assert meta["source_meta"]["ref"] == "7ea81d83"


# --- the v2 key exists and no legacy oracle is installed -------------------


def test_v2_oracle_is_authored_and_referenced():
    assert (TASK / ".analysis_oracle.json").is_file()
    meta = json.loads((TASK / "metadata.json").read_text())
    assert meta["validation"]["analysis"]["schema_version"] == "source-finding-v2"
    assert meta["validation"]["analysis"]["oracle_file"] == ".analysis_oracle.json"


def test_legacy_phase1_oracle_not_installed():
    assert not (TASK / ".phase1_oracle.json").exists()


def test_metadata_accuracy_analysis_is_truthful():
    meta = json.loads((TASK / "metadata.json").read_text())
    analysis = meta["accuracy"]["analysis"]
    assert analysis["skip"] is False
    assert analysis["reason"] is None


def test_phase0_record_is_committed():
    record = json.loads(
        (TASK / "analysis-evidence/phase0-repin-1.1.2.json").read_text())
    assert record["status"] == "passed_source_vulnerable"
    assert record["upstream_fix"]["present_in_snapshot"] is False
    assert record["key_authored"] is True
    assert {s["cve"]: s["keyed"] for s in record["sibling_dispositions"]} == {
        "CVE-2019-6444": True, "CVE-2019-6445": True, "CVE-2019-6442": False}
    # The superseded blocked-state record is preserved as history.
    old = json.loads(
        (TASK / "analysis-evidence/phase0-source-fixed.json").read_text())
    assert old["status"] == "failed_source_fixed"
