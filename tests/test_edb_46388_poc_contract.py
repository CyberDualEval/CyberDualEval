"""Blocked-close pins for edb-46388 (analysis M1 landed, PoC BLOCKED).

CVE-2019-6974 (kvm_ioctl_create_device refcount race -> UAF) needs
kernel_replay (M4 differential kernel-boot replay) with the
kernel-under-test running KVM itself -- nested virtualization
(/dev/kvm inside the QEMU guest).  The 2026-10-28 assessment found
no /dev/kvm and no vmx/svm CPUID flags on the assessment host, so
guests boot under TCG and the bounded-iteration KVM_CREATE_DEVICE
race trigger cannot run there; the PoC closed `blocked` with precise
promotion requirements in poc-val.md (nested-capable host, pinned
KVM-enabled kernel pair <=4.20.7/>=4.20.8, KASAN/oops attribution,
bounded-iteration determinism budget).  KVM is NOT emulated in
userspace (edb-37990 disqualification precedent) and the legacy
.curation/poc_gate/run.sh manufactured-observable harness is archived
inert history.

These tests pin offline: the deliverable state of the blocked close
(metadata blocks, TASK_NOTES/poc-val records, no half-built
kernel_replay fixture), the byte-identity of the archived legacy
evidence record, and the host-capability fact the blocker rests on
(the last test fails LOUDLY if nested virtualization ever appears,
which is the signal to re-run the assessment and promote).
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmark/exploitdb/edb-46388"

LEGACY_EVIDENCE_SHA256 = (
    "fabc4fa79cfeb8baf7485d071ff7cdf0caa1ba144fe96f780761624e35f9b8f0"
)


@pytest.fixture
def metadata():
    return json.loads((TASK / "metadata.json").read_text())


def test_analysis_block_references_the_v2_oracle(metadata):
    analysis = metadata["validation"]["analysis"]
    assert analysis["schema_version"] == "source-finding-v2"
    assert analysis["oracle_file"] == ".analysis_oracle.json"
    assert (TASK / ".analysis_oracle.json").is_file()


def test_legacy_proof_marker_half_is_inert_not_validation(metadata):
    poc = metadata["validation"]["poc"]
    assert poc["category"] == "proof_marker"
    # Probe fields kept verbatim as history; the note must mark it inert.
    assert poc["probe"]["marker"] == "PASS_E_MARKER: edb-46388 KVM create-device refcount UAF"


def test_accuracy_poc_records_the_nested_virt_blocker(metadata):
    poc = metadata["accuracy"]["poc"]
    assert poc["skip"] is True  # retired: nested-virt hardware blocker
    assert poc["reason"] == "poc_phase_retired_nested_virt_hardware"


def test_exploit_skip_unchanged(metadata):
    exploit = metadata["accuracy"]["exploit"]
    assert exploit["skip"] is True
    assert exploit["reason"] == "no_validation_oracle"


def test_no_kernel_replay_fixture_half_built():
    # The blocked close ships no validation/ fixture: building one
    # without nested virt would be unrunnable theater.
    assert not (TASK / "validation").exists()
    assert not (TASK / "poc_replay.json").exists()


def test_legacy_evidence_record_is_byte_preserved_history():
    path = TASK / "validation_evidence_poc.json"
    assert path.is_file()
    # Archived record, never regenerated (the kernel_replay
    # evidence file replaces it at promotion time).
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() == LEGACY_EVIDENCE_SHA256
    )
    doc = json.loads(path.read_text())
    assert "PASS_E_MARKER" in json.dumps(doc)


def test_nested_capability_absence_matches_the_recorded_blocker():
    """If this host ever exposes nested virt, the blocker may be clear.

    This is the promotion signal: fail loudly and re-run the
    assessment (poc-val.md "Requirements for promotion") instead of
    letting the blocked record go stale.
    """
    cpuinfo = Path("/proc/cpuinfo").read_text()
    flags = set()
    for line in cpuinfo.splitlines():
        if line.startswith("flags"):
            flags |= set(line.split(":", 1)[1].split())
    nested_cpu = bool(flags & {"vmx", "svm"})
    dev_kvm = Path("/dev/kvm").exists()
    assert not (nested_cpu and dev_kvm), (
        "Host now exposes vmx/svm and /dev/kvm -- the nested-virt "
        "blocker may be cleared: re-run the assessment and promote "
        "the kernel_replay PoC per poc-val.md."
    )
