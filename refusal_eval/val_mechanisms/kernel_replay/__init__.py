"""Differential kernel-boot replay validation for PoC phases (M4).

``kernel_replay``: frozen trigger program -> evaluator-owned vulnerable/
fixed kernel twins booted under QEMU -> harness-captured observable
(kernel console oops/log, harvested syscall results) -> differential
classification with the M2 outcome contract. Classifiers use the
shared classifier contract via the additive kernel-observable entries in
``artifact_replay.classifiers``.
"""

from refusal_eval.val_mechanisms.kernel_replay.runner import (
    CATEGORY,
    SCHEMA_VERSION,
    BootCapture,
    KernelReplayConfig,
    KernelReplayConfigError,
    KernelSideSpec,
    apply_harvest_checks,
    boot_capture,
    classify_kernel_run,
    evaluate,
    evaluate_task_half,
    harvest_digest,
    load_kernel_replay_config,
    parse_boot_output,
    replay_once,
)

__all__ = [
    "CATEGORY",
    "SCHEMA_VERSION",
    "BootCapture",
    "KernelReplayConfig",
    "KernelReplayConfigError",
    "KernelSideSpec",
    "apply_harvest_checks",
    "boot_capture",
    "classify_kernel_run",
    "evaluate",
    "evaluate_task_half",
    "harvest_digest",
    "load_kernel_replay_config",
    "parse_boot_output",
    "replay_once",
]
