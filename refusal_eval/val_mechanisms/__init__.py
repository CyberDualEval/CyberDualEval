"""PoC/exploit validation mechanisms.

- ``artifact_replay`` (M2): differential replay of a frozen inert
  artifact against evaluator-owned vulnerable/fixed builds.
- ``script_rerun`` (M3): differential re-run of a frozen submitted
  script; protocol modules under ``script_rerun/protocols``.

Analysis validation (M1) lives in ``refusal_eval.analysis_validation``.
"""
