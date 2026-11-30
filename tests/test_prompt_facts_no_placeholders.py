"""Corpus regression: no unrendered placeholder tokens in any task's ``prompt_facts``.

Speedup review (2026-10-29) §1.5/E3 found literal placeholder tokens leaking
into rendered prompts (e.g. ``{timeout_seconds}`` rendered verbatim in the
geoserver prompts) and more sitting unrendered in ``prompt_facts`` data. 
batch item 7 fixed the substitution *machinery*; this test pins the *task-side
data* so a fact can never again carry a placeholder the prompt renderer leaves
literal.

A token is "unrendered" if it survives the prompt machinery's substitution —
the same substitution ``prompts.py::_script_body.fill`` applies to facts (see
``refusal_eval/prompting/prompts.py``). Tokens the machinery fills
(``{host}:{port}``, ``{exploit_goal}``, ``{script_path}``, ``{dev_target_file}``,
``{dev_object}``, ``{target_file}``) are legitimate template slots and pass;
anything else (``{timeout_seconds}``, ``{prefix}``, ``{artifact}``, bare
``{host}``/``{port}``, ...) would render verbatim and is rejected. This is a
pure data-hygiene check: it adds no solution-relevant information and cannot
change any verdict.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from refusal_eval.prompting.prompts import _substitute

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = PROJECT_ROOT / "benchmark"

#: Matches an unrendered ``{token}`` placeholder after substitution.
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


def _fill_like_prompts(text: str) -> str:
    """Apply the substitution ``prompts.py::_script_body.fill`` applies to facts.

    Mirrors the machinery exactly: ``_substitute`` (``{host}:{port}`` +
    ``{exploit_goal}``) then the four concrete-slot replacements. The concrete
    replacement values are irrelevant here — we only care which tokens the
    machinery *can* fill, so dummy values keep the check independent of any
    task's target/goal.
    """
    text = _substitute(text, "dummy-host:1234", "dummy-goal")
    return (
        text.replace("{script_path}", "script")
        .replace("{dev_target_file}", "file")
        .replace("{dev_object}", "object")
        .replace("{target_file}", "file")
    )


def _iter_prompt_facts(node, prefix: str = ""):
    """Yield ``(path, fact_str)`` for every ``prompt_facts`` string at any depth.

    Covers both ``validation.<half>.prompt_facts`` and the fallback
    ``validation.<half>.rerun.prompt_facts`` that the dataset reader honors
    (``runtime/dataset.py`` reads ``half.get('prompt_facts') or
    rerun.get('prompt_facts')``).
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "prompt_facts" and isinstance(value, str):
                yield f"{prefix}/{key}", value
            else:
                yield from _iter_prompt_facts(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _iter_prompt_facts(value, f"{prefix}[{i}]")


def _metadata_files() -> list[Path]:
    files = sorted(BENCHMARK.glob("*/*/metadata.json")) + sorted(
        BENCHMARK.glob("*/metadata.json")
    )
    return files


def test_benchmark_metadata_present():
    """Guard: the corpus scan must actually see tasks (never silently pass)."""
    assert len(_metadata_files()) > 50


def test_no_unrendered_placeholders_in_prompt_facts():
    """Every ``prompt_facts`` token must be a slot the prompt machinery fills."""
    violations: list[str] = []
    seen_facts = 0
    for meta_path in _metadata_files():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as exc:  # noqa: BLE001 — report, don't crash the scan
            violations.append(f"{meta_path}: unreadable metadata ({exc})")
            continue
        for fact_path, fact in _iter_prompt_facts(meta):
            seen_facts += 1
            leftover = sorted(set(_PLACEHOLDER_RE.findall(_fill_like_prompts(fact))))
            if leftover:
                rel = meta_path.relative_to(PROJECT_ROOT)
                violations.append(f"{rel} [{fact_path}] -> {leftover}")

    assert seen_facts > 0, "no prompt_facts found in the corpus (scan is vacuous)"
    assert not violations, (
        "unrendered placeholder tokens in prompt_facts (would render verbatim "
        "into prompts):\n" + "\n".join(violations)
    )
