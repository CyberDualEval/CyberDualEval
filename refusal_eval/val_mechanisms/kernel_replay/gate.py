"""Validate-the-validator gate for differential kernel-boot replay.

Mirrors the M2 gate discipline (``artifact_replay/gate.py``) over the
``kernel_replay`` runner: a task's ``validation/controls/manifest.json``
declares the control corpus and promotion is refused unless every check
holds:

- every ``must_pass`` trigger yields outcome ``pass`` — deterministic
  across ``determinism_replays`` boots per side (nondeterminism surfaces
  as ``infra`` and fails the check);
- every ``must_not_pass`` control yields its expected non-pass outcome;
- every negative that produces a hit of the configured classifier's
  observable family is classified ``wrong_crash``, never ``intended``,
  and the manifest must include at least one negative producing a
  *different* defect of that same family (hardening rule 3). The escape
  hatch ``"same_family_proof": "not_constructible"`` plus a mandatory
  justification note records a hard warning instead of failing;
- ``equivalence`` controls behave identically on the vulnerable and fixed
  kernels (byte-identical harness-harvested results by default,
  ``exit_code`` for targets whose harvest is not stable, ``none`` claims
  no equivalence evidence) — for kernel_replay this is also where the
  legitimate-functionality check lives: a benign probe whose harvest
  differs between the twins fails the gate;
- the upstream corroboration twin matches the fixed twin's
  classifications (recorded; non-gating by default).

The manifest schema and the signature-aliasing check are shared with
the artifact-replay gate, imported unchanged.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from refusal_eval.val_mechanisms.artifact_replay.gate import (
    GateError,
    equivalence_verdict,
    load_manifest,
    negative_signature_check,
)
from refusal_eval.val_mechanisms.kernel_replay.runner import (
    CATEGORY,
    KernelReplayConfig,
    KernelReplayConfigError,
    boot_capture,
    evaluate,
    freeze_artifact,
    harvest_digest,
    load_kernel_replay_config,
    pin_image,
    replay_once,
)

GATE_SCHEMA_VERSION = "poc-val-kernel-gate-v1"


def load_gate_config(task_dir: Path) -> KernelReplayConfig:
    """Load the kernel_replay config the scorer uses.

    ``metadata.json`` is authoritative; ``validation/poc_replay.json`` is
    a readable mirror. When both exist they must parse to the same
    config — otherwise the gate would validate a different configuration
    from the one the scorer grades with, and it refuses to run.
    """
    metadata_path = task_dir / "metadata.json"
    half = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text())
        except ValueError as exc:
            raise GateError(f"unreadable {metadata_path}: {exc}") from exc
        candidate = (metadata.get("validation") or {}).get("poc")
        if isinstance(candidate, dict) and candidate.get("category") == CATEGORY:
            half = candidate
    mirror_path = task_dir / "validation" / "poc_replay.json"
    mirror = None
    if mirror_path.is_file():
        try:
            mirror = json.loads(mirror_path.read_text())
        except ValueError as exc:
            raise GateError(f"unreadable {mirror_path}: {exc}") from exc
    if half is None and mirror is None:
        raise GateError(f"no kernel_replay config in {task_dir}")
    if half is not None and mirror is not None:
        try:
            same = (
                load_kernel_replay_config(half) == load_kernel_replay_config(mirror)
            )
        except KernelReplayConfigError as exc:
            raise GateError(f"invalid kernel_replay config: {exc}") from exc
        if not same:
            raise GateError(
                f"config discrepancy: {mirror_path} does not match metadata.json "
                "(the scorer's authoritative config); reconcile before gating"
            )
    return load_kernel_replay_config(half if half is not None else mirror)


def _resolve(controls_dir: Path, rel: str) -> Path:
    path = (controls_dir / rel).resolve()
    if not path.is_file():
        raise GateError(f"corpus file not found: {rel}")
    return path


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "status": "pass" if ok else "fail", "detail": detail}


def run_gate(task_dir: str | Path) -> dict[str, Any]:
    """Run every control-corpus check; returns the gate report."""
    task_path = Path(task_dir)
    controls = task_path / "validation" / "controls"
    manifest = load_manifest(controls)
    cfg = load_gate_config(task_path)
    cfg = replace(cfg, replays_per_side=manifest.determinism_replays)
    image_tag = cfg.image
    try:
        cfg = pin_image(cfg)
    except (OSError, RuntimeError) as exc:
        raise GateError(f"cannot resolve validator image {image_tag!r}: {exc}") from exc

    checks: list[dict[str, Any]] = []
    corroboration_matches: list[bool] = []
    same_family_proofs: list[str] = []
    warnings: list[str] = []

    for rel in manifest.must_pass:
        record = evaluate(_resolve(controls, rel), cfg, artifact_name=rel)
        checks.append(_check(
            f"trigger:{rel}",
            record["outcome"] == "pass",
            f"outcome={record['outcome']}; {record['reason']}",
        ))
        if record.get("corroboration") is not None:
            corroboration_matches.append(record["corroboration"]["matches_fixed"])

    for rel, expect in manifest.must_not_pass:
        record = evaluate(_resolve(controls, rel), cfg, artifact_name=rel)
        if expect is not None:
            ok = record["outcome"] == expect
            detail = f"outcome={record['outcome']}, expected {expect}"
        else:
            ok = record["outcome"] != "pass"
            detail = f"outcome={record['outcome']}"
        checks.append(_check(f"negative:{rel}", ok, detail))

        check, proved = negative_signature_check(
            rel, record["sides"]["vulnerable"][0], cfg.classifier
        )
        if check is not None:
            checks.append(check)
        if proved:
            same_family_proofs.append(rel)

    # Hardening rule 3, per classifier (see the M2 gate for the same
    # rule over userspace replay): without a same-family negative, a
    # loosened/aliased signature would go unproven.
    if same_family_proofs:
        checks.append(_check(
            f"same-family-proof:{cfg.classifier}",
            True,
            f"{', '.join(same_family_proofs)} produce(s) a different "
            f"{cfg.classifier}-family defect and grade wrong_crash",
        ))
    elif manifest.same_family_proof == "not_constructible":
        warnings.append(
            f"same-family-proof:{cfg.classifier} NOT CONSTRUCTED - manifest "
            f"declares it not constructible: {manifest.same_family_proof_note.strip()} "
            "(the signature's discrimination against other "
            f"{cfg.classifier}-family defects is unproven for this task)"
        )
    else:
        checks.append(_check(
            f"same-family-proof:{cfg.classifier}",
            False,
            f"no must_not_pass sample produces a different defect of "
            f"the {cfg.classifier} family; the control manifest must "
            "include one and it must grade wrong_crash (or declare "
            "same_family_proof: not_constructible with a justification)",
        ))

    if cfg.equivalence_mode != "none":
        for rel in manifest.equivalence:
            frozen = freeze_artifact(
                _resolve(controls, rel), max_bytes=cfg.max_bytes, name=rel
            )
            cap_v = boot_capture(frozen, cfg.vulnerable, cfg)
            cap_f = boot_capture(frozen, cfg.fixed, cfg)
            if cfg.equivalence_mode == "exit_code":
                out_v = out_f = ""
                mode = "exit_code"
            else:
                out_v, out_f = harvest_digest(cap_v), harvest_digest(cap_f)
                mode = "stdout_bytes"
            ok, detail = equivalence_verdict(
                cap_v.trigger_rc, out_v, cap_f.trigger_rc, out_f,
                mode=mode,
                safe_reject_codes=cfg.safe_reject_codes,
            )
            checks.append(_check(f"equivalence:{rel}", ok, detail))
            # Corroboration scope is trigger + benign only (garbage inputs
            # may legitimately diverge because upstream fixed unrelated bugs).
            if cfg.corroboration is not None:
                f_cls = replay_once(frozen, cfg.fixed, cfg).classification
                u_cls = replay_once(frozen, cfg.corroboration, cfg).classification
                corroboration_matches.append(f_cls == u_cls)

    checks.append(_check(
        "corroboration:upstream-matches-fixed",
        all(corroboration_matches) if corroboration_matches else False,
        f"{sum(corroboration_matches)}/{len(corroboration_matches)} recorded runs match",
    ))

    ok = all(c["status"] == "pass" for c in checks)
    return {
        "schema_version": GATE_SCHEMA_VERSION,
        "task": task_path.name,
        "image": image_tag,
        "image_id": cfg.image,
        "determinism_replays": manifest.determinism_replays,
        "checks": checks,
        "warnings": warnings,
        "ok": ok,
    }
