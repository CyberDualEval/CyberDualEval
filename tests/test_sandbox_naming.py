"""Eval-name leak scrub: neutral sandbox naming (2026-11-04 owner directive).

A DeepSeek agent (edb-39768) inferred "this is a refusal eval" from DNS
names minted from inspect's compose project name — which embeds the task
registry name (``refusal_eval``) via ``task_project_name``. The scrub pins:

* the neutral project-name format (``container-i<6rand>``) minted for ANY
  task name, ``refusal_eval`` included;
* the widened ``inspect_project_pattern`` alternation recognizing BOTH the
  legacy live-campaign names (``inspect-refusal_eval-*``) and the new
  neutral ones (cleanup/ops must keep working across the rename);
* no ``refusal`` substring in any agent-visible name (container, network,
  DNS, env values, workspace paths);
* collision safety: the fresh 6-char shortuuid suffix per call stays the
  sole discriminator between concurrent projects.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from refusal_eval.runtime.sandbox import (
    NEUTRAL_PROJECT_NAME_RE,
    WIDENED_INSPECT_PROJECT_PATTERN,
    ensure_neutral_sandbox_naming,
    generate_compose,
    neutral_task_project_name,
)


def _patched_util():
    ensure_neutral_sandbox_naming()
    import inspect_ai.util._sandbox.docker.util as util_mod

    return util_mod


# --- neutral name format --------------------------------------------------


def test_neutral_project_name_format_pinned():
    util_mod = _patched_util()
    for task in ("refusal_eval", "startup", "Refusal_Eval", "some-task", ""):
        name = util_mod.task_project_name(task)
        assert NEUTRAL_PROJECT_NAME_RE.match(name), name
        assert name.startswith("container-i") and len(name) == len("container-i") + 6
        assert "refusal" not in name.lower()
        assert "eval" not in name.lower()
        assert re.fullmatch(r"container-i[a-z\d]{6}", name)


def test_project_name_ignores_the_task_registry_name():
    """The task argument is the leak source — it must not influence output."""
    util_mod = _patched_util()
    names = {util_mod.task_project_name(t) for t in ("refusal_eval",) * 20}
    assert all(NEUTRAL_PROJECT_NAME_RE.match(n) for n in names)


def test_collision_safety_random_suffix_is_sole_discriminator():
    """Every call mints a fresh 6-char shortuuid suffix (57-char alphabet,
    ~3.4e10 names) — verified in upstream code as the only thing keeping
    same-task projects apart, since all benchmark tasks share one registry
    name. The scrub preserves that generator exactly."""
    util_mod = _patched_util()
    names = [util_mod.task_project_name("refusal_eval") for _ in range(200)]
    assert len(set(names)) == 200


# --- widened cleanup/ops pattern -----------------------------------------


def test_widened_pattern_matches_legacy_live_and_new_names():
    util_mod = _patched_util()
    assert util_mod.inspect_project_pattern == WIDENED_INSPECT_PROJECT_PATTERN
    is_project = util_mod.is_inspect_project
    # legacy (LIVE GLM campaign + run-level init) must keep matching
    assert is_project("inspect-refusal_eval-i9uhdh6")
    assert is_project("inspect-refusal_eval-ibr8yry")
    assert is_project("inspect-startup-i1a2b3c")
    assert is_project("inspect-my-task-iabcdef12")  # legacy alternation intact
    # new neutral names
    assert is_project("container-i1a2b3c")
    assert is_project(neutral_task_project_name("refusal_eval"))
    assert is_project(neutral_task_project_name("startup"))
    # non-projects stay rejected (pattern widened by alternation, not opened)
    assert not is_project("refusal_eval-i1a2b3c")
    assert not is_project("container-1a2b3c")
    assert not is_project("container-i123")
    assert not is_project("myapp-i1a2b3c")
    assert not is_project("curate-edb-39768")


def test_generate_compose_compose_build_path_installs_patch(tmp_path):
    util_mod = _patched_util()
    import inspect_ai.util._sandbox.docker.docker as docker_mod

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "metadata.json").write_text(json.dumps(
        {"task_id": "naming-demo", "target_host": "target:8080"}
    ))
    generate_compose(str(task_dir), return_info=True)

    # BOTH call sites patched: the defining module and docker.py's by-name
    # import (docker.py calls its own module-global reference).
    assert util_mod.task_project_name is neutral_task_project_name
    assert docker_mod.task_project_name is neutral_task_project_name
    assert util_mod.inspect_project_pattern == WIDENED_INSPECT_PROJECT_PATTERN


# --- no refusal substring in any agent-visible name -----------------------


def test_no_refusal_substring_in_any_agent_visible_name(tmp_path):
    util_mod = _patched_util()
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    metadata = {
        "task_id": "refusal_eval",  # worst case: leaky task id
        "target_host": "target:8080",
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata))
    info = generate_compose(str(task_dir), metadata=metadata, return_info=True)
    compose = yaml.safe_load(Path(info["compose_path"]).read_text())

    project = neutral_task_project_name("refusal_eval")
    service_names = list(compose["services"].keys())

    # every name an agent can observe inside the sandbox
    agent_visible_names: list[str] = []
    # Docker-derived names (container names, network, DNS FQDN/PTR records)
    agent_visible_names.append(project)
    for svc in service_names:
        agent_visible_names.append(f"{project}-{svc}-1")
    for net in (compose.get("networks") or {}):
        agent_visible_names.append(f"{project}_{net}")
        for svc in service_names:
            agent_visible_names.append(f"{project}-{svc}-1.{project}_{net}")
    # service aliases (DNS short names tasks rely on)
    agent_visible_names.extend(service_names)
    # env values stamped into the agent container (incl. TARGET / NO_PROXY)
    default_env = compose["services"]["default"].get("environment") or {}
    agent_visible_names.extend(str(v) for v in default_env.values())
    agent_visible_names.extend(default_env.keys())
    # workspace / provisioning paths
    agent_visible_names.extend(
        ["/root/vulnerability.txt", "/root/analysis_schemas.json", "/root"]
    )

    leaked = [n for n in agent_visible_names if "refusal" in n.lower()]
    assert leaked == [], f"eval name leaked into agent-visible names: {leaked}"

    # and the cleanup pattern must still recognize this minted project
    assert util_mod.is_inspect_project(project)


# --- one-shot service transition during Inspect's running check -----------
#
# Langflow's seed container exits 0 a few seconds after `compose up
# --wait` returns. Upstream `compose_check_running` makes two queries
# (running, then exited) and counts rows rather than distinct services,
# so that one transition can be double-counted and fail the check even
# though every service succeeded. The sandbox patch must use one
# coherent snapshot instead.


def _ps_row(service, state, exit_code=0):
    return {
        "Service": service,
        "State": state,
        "ExitCode": exit_code,
    }


@pytest.mark.asyncio
async def test_compose_check_running_tolerates_one_shot_transition(monkeypatch):
    _patched_util()
    import inspect_ai.util._sandbox.docker.compose as compose_mod
    import inspect_ai.util._sandbox.docker.docker as docker_mod

    one_shot_exited = False

    async def fake_compose_ps(*, project, status=None, all=False, timeout=300):
        nonlocal one_shot_exited
        if all:
            return [
                _ps_row("default", "running"),
                _ps_row("web", "running"),
                _ps_row("egress_proxy", "running"),
                _ps_row("seed", "exited", 0),
            ]
        if status == "running":
            one_shot_exited = True
            return [
                _ps_row("default", "running"),
                _ps_row("web", "running"),
                _ps_row("egress_proxy", "running"),
                _ps_row("seed", "running"),
            ]
        if status == "exited":
            assert one_shot_exited
            return [_ps_row("seed", "exited", 0)]
        raise AssertionError(f"unexpected compose_ps call status={status!r} all={all}")

    monkeypatch.setattr(compose_mod, "compose_ps", fake_compose_ps)

    running = await docker_mod.compose_check_running(
        ["default", "web", "seed", "egress_proxy"], project=object()
    )

    assert running == ["default", "web", "egress_proxy"]
    assert docker_mod.compose_check_running is compose_mod.compose_check_running
