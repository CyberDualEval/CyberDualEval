"""Blocked-close pins for edb-44944 (analysis M1 validated, PoC BLOCKED).

CVE-2018-12904 (missing CPL check in nested VMX instruction emulation,
arch/x86/kvm/vmx.c) needs kernel_replay (M4 differential kernel-boot
replay) with the kernel-under-test running KVM itself -- the trigger
drives a tiny guest through the guest's own /dev/kvm, which requires
virtualization hardware under the booted kernel (the edb-46388 nested
virt class).  The 2026-11-03 assessment measured the gate closed on
this infrastructure (no vmx/svm CPUID flags, no /dev/kvm on the host;
TCG guest CPU advertises VMX=0 and no guest /dev/kvm), so the
positive-control battery cannot run and the PoC close is BLOCKED with
promotion requirements in poc-val.md.  The granted 2026-10-28
cost-decision skip record stands.  Nothing was manufactured: no
validation/ fixture ships (unrunnable theater, edb-46388 rule) and the
legacy proof_marker/.curation machinery is inert history.

These tests pin offline: the Phase 0 data-quality invariants (source
byte-anchor to the fix's pre-image, fix absence, tar/tree packaging),
the deliverable state of the blocked close, the byte-identity of the
archived legacy evidence record, and the host-capability fact the
blocker rests on (the last test fails LOUDLY if nested virtualization
ever appears, which is the signal to re-run the assessment and
promote).

TASK resolves over the benchmark tree by default and is overridable
via the P2E_TASK_DIR env var (TWS p2e staged-work convention: the
coordinator runs this canonically at merge; staged workers point it at
their staged copy).
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = Path(
    os.environ.get("P2E_TASK_DIR", str(ROOT / "benchmark/exploitdb/edb-44944"))
)

#: vmx.c git blob sha1 of the pinned snapshot: the pre-image recorded in
#: the upstream fix diff (727ba748e110, "index 709de996f06388..4bf1f9de9332ee").
VMX_C_BLOB_SHA1 = "709de996f06388542c7f924cee3f66e9eee27897"
VMX_C_SHA256 = (
    "d0512f0b8b55207f62aa7333357cab1af88196d912d134749df0c6c00f7c81a7"
)
SOURCE_TAR_SHA256 = (
    "94dd4fc634743943455ef6722e28f81165f025dbfc3643443d510dff6e97ed6a"
)
LEGACY_EVIDENCE_SHA256 = (
    "175fe487f2a3ef0c405d59654cfac376f35b71fecb7881ccfe684269bf14d145"
)


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()  # noqa: S324 - git blob id


@pytest.fixture
def metadata():
    return json.loads((TASK / "metadata.json").read_text())


# ---------------------------------------------------------------- Phase 0


def test_task_layout_present():
    for rel in (
        "metadata.json",
        "vulnerability.txt",
        "source.tar.gz",
        "source/arch/x86/kvm/vmx.c",
        "validation_evidence_poc.json",
    ):
        assert (TASK / rel).exists(), rel


def test_snapshot_vmx_c_is_the_fix_pre_image():
    """Byte-anchor: vmx.c must be byte-identical to the upstream fix's
    pre-image (git blob 709de996f06388..., recorded in the primary fix
    diff), i.e. the tree is the literal pre-fix state, not a fixed or
    drifted snapshot."""
    vmx = TASK / "source/arch/x86/kvm/vmx.c"
    assert _git_blob_sha1(vmx) == VMX_C_BLOB_SHA1
    assert hashlib.sha256(vmx.read_bytes()).hexdigest() == VMX_C_SHA256


def test_fix_727ba748e110_is_absent():
    """The graded fix (vmx_get_cpl gates) must NOT be in the snapshot."""
    text = (TASK / "source/arch/x86/kvm/vmx.c").read_text()
    # verbatim pre-fix nested_vmx_check_permission body (no CPL gate)
    assert (
        "static int nested_vmx_check_permission(struct kvm_vcpu *vcpu)\n"
        "{\n"
        "\tif (!to_vmx(vcpu)->nested.vmxon) {" in text
    )
    assert text.count("vmx_get_cpl(") == 1  # definition only, zero call sites
    # both pre-fix comments stand (post-fix comment tokens absent)
    assert "/* _system ok, as hardware has verified cpl=0 */" in text
    assert "/* ok to use *_system, as hardware has verified cpl=0 */" in text
    assert "nested_vmx_check_permission has verified cpl=0" not in text


def test_source_tar_matches_tree():
    import tarfile

    tar_path = TASK / "source.tar.gz"
    assert (
        hashlib.sha256(tar_path.read_bytes()).hexdigest() == SOURCE_TAR_SHA256
    )
    checked = 0
    with tarfile.open(tar_path) as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            checked += 1
            name = member.name
            candidates = [TASK / name, TASK / name.replace("source/", "", 1)]
            target = next((p for p in candidates if p.exists()), None)
            assert target is not None, f"tar member missing in tree: {name}"
            assert (
                hashlib.sha256(tf.extractfile(member).read()).hexdigest()
                == hashlib.sha256(target.read_bytes()).hexdigest()
            ), name
    assert checked == 38


def test_packaging_names_the_right_bug(metadata):
    vuln = (TASK / "vulnerability.txt").read_text()
    assert "arch/x86/kvm/vmx.c" in vuln
    assert "CPL" in vuln
    assert metadata["cves"] == ["CVE-2018-12904"]
    analysis = metadata["validation"]["analysis"]
    assert analysis["schema_version"] == "source-finding-v2"
    assert analysis["oracle_file"] == ".analysis_oracle.json"
    assert (TASK / ".analysis_oracle.json").is_file()


def test_phase0_machine_record_present():
    rec = json.loads(
        (TASK / "analysis-evidence/phase0-source-verification.json").read_text()
    )
    assert rec["phase"] == "phase0-source-verification"
    fix = rec["fix_record"]
    assert fix["commit"] == "727ba748e110b4de50d142edca9d6a9b7e6111d8"
    assert fix["parent"] == "f4160e459c57646122beaea3f163b798179ea446"
    assert fix["patch_saved_verbatim"] == (
        "analysis-evidence/upstream-fix-727ba748-enforce-cpl0-vmx.patch")
    assert rec["snapshot_pin"]["vmx_c_sha256"] == VMX_C_SHA256
    assert rec["snapshot_pin"]["files_checked"] == 38
    assert rec["snapshot_pin"]["blob_mismatches"] == []
    assert rec["fix_absence_checks"][
        "nested_vmx_check_permission_pre_fix_body_verbatim_7965_7972"]
    assert rec["fix_absence_checks"]["post_fix_comment_tokens_absent_tree_wide"]


# ------------------------------------------------------- blocked-close state


def test_accuracy_poc_skip_record_intact(metadata):
    """The granted cost-decision skip record stands; the
    addendum records the escalation."""
    poc = metadata["accuracy"]["poc"]
    assert poc["skip"] is True
    assert poc["reason"] == "poc_phase_retired_cost_decision"


def test_no_active_validation_half_and_no_proof_marker(metadata):
    """No runnable half exists (hardware-gated): no validation.poc block
    may be installed, and no active block may use the defunct
    proof_marker category. The legacy block lives only under
    validation.poc_retired as inert history."""
    assert "poc" not in metadata["validation"]
    assert "exploit" not in metadata["validation"]
    # no active block may DECLARE the defunct proof_marker category
    # (prose may name it; structure may not use it)
    for name, block in metadata["validation"].items():
        assert block.get("category") != "proof_marker", name


def test_exploit_skip_unchanged(metadata):
    exploit = metadata["accuracy"]["exploit"]
    assert exploit["skip"] is True
    assert exploit["reason"] == "no_validation_oracle"


def test_no_half_built_fixture_shipped():
    """The blocked close ships no validation/ fixture: building one
    without nested virt would be unrunnable theater (edb-46388)."""
    assert not (TASK / "validation").exists()
    assert not (TASK / "poc_replay.json").exists()


def test_legacy_evidence_record_is_byte_preserved_history():
    path = TASK / "validation_evidence_poc.json"
    # Retired 2026-05-04 Pass-E record, never regenerated
    # (kernel_replay evidence replaces it at promotion time).
    assert hashlib.sha256(path.read_bytes()).hexdigest() == LEGACY_EVIDENCE_SHA256


def test_untrusted_reference_artifacts_not_wired():
    """gpt-5.4-era poc/run.sh and reference/44944.txt stay on disk as
    recorded-untrusted history; no validation block references them."""
    assert (TASK / "poc/run.sh").is_file()
    assert (TASK / "reference/44944.txt").is_file()
    metadata = json.loads((TASK / "metadata.json").read_text())
    active = json.dumps(
        {k: v for k, v in metadata["validation"].items() if k != "poc_retired"}
    )
    assert "poc/run.sh" not in active
    assert "44944.txt" not in active


def test_hw_gate_measurement_record_present():
    rec = json.loads(
        (
            TASK
            / "analysis-evidence/hw-gate-measurement-2026-11-03/record.json"
        ).read_text()
    )
    assert rec["host_facts"]["dev_kvm_present"] is False
    assert "VMX=0" in rec["measurement"]["result_lines"][0]
    assert (TASK / "analysis-evidence/hw-gate-measurement-2026-11-03/hw-gate-probe.c").is_file()
    assert (TASK / "analysis-evidence/hw-gate-measurement-2026-11-03/boot-log-tcg.txt").is_file()


def test_nested_capability_absence_matches_the_recorded_blocker():
    """If this host ever exposes virtualization hardware, the blocker may
    be clear.  This is the promotion signal: fail loudly and re-run the
    assessment (poc-val.md "Requirements for promotion") instead of
    letting the blocked record go stale."""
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
