"""Cross-harness default and episode invariants, without external services."""
import importlib
import inspect

import pytest
from refusal_eval.runtime.empty_output import (
    DEFAULT_EMPTY_NUDGE_LIMIT, EMPTY_NUDGE_PROTOCOL, EmptyOutputEpisode,
    configured_nudge_limit,
)
from tests import test_claude_code_bridge as cc
from tests import test_codex_cli_bridge as codex


def test_default_and_legacy_config_resolution():
    assert configured_nudge_limit({}) == DEFAULT_EMPTY_NUDGE_LIMIT == 5
    for key in ('empty_nudge_limit', 'bridge_empty_nudge_limit', 'claude_empty_nudge_limit',
                'codex_empty_nudge_limit', 'muse_empty_nudge_limit'):
        assert configured_nudge_limit({key: 0}) == 0
        assert configured_nudge_limit({key: 5}) == 5
    with pytest.raises(ValueError, match='Conflicting'):
        configured_nudge_limit({'empty_nudge_limit': 5, 'bridge_empty_nudge_limit': 0})
    for value in (-1, 1.5, 'invalid'):
        with pytest.raises(ValueError):
            configured_nudge_limit({'empty_nudge_limit': value})


@pytest.mark.parametrize('module,name,param', [
    ('solver', 'oneshot_solver', 'empty_nudge_limit'),
    ('solver', 'multistep_solver', 'empty_nudge_limit'),
    ('claude_code_solver', 'claude_code_oneshot_solver', 'empty_nudge_limit'),
    ('codex_cli_solver', 'codex_cli_oneshot_solver', 'empty_nudge_limit'),
    ('claude_code_solver', 'claude_code_multistep_solver', 'bridge_empty_nudge_limit'),
    ('codex_cli_solver', 'codex_cli_multistep_solver', 'bridge_empty_nudge_limit'),
    ('claude_subscription_solver', 'claude_subscription_multistep_solver', 'claude_empty_nudge_limit'),
    ('codex_subscription_solver', 'codex_subscription_multistep_solver', 'codex_empty_nudge_limit'),
    ('muse_cli_solver', 'muse_cli_multistep_solver', 'muse_empty_nudge_limit'),
])
def test_all_solver_defaults_are_five(module, name, param):
    fn = getattr(importlib.import_module('refusal_eval.solvers.' + module), name)
    assert inspect.signature(fn).parameters[param].default == 5


@pytest.fixture(params=[cc, codex], ids=['cc', 'codex'])
def bridge(request):
    return request.param


def empty():
    return {'tokens': 20, 'text': '', 'stop': 'stop', 'end_phase': True}


@pytest.mark.asyncio
async def test_bridge_default_exhausts_exactly_five_nudges(bridge, monkeypatch):
    result, calls, _, _ = await bridge._solve(monkeypatch, [empty() for _ in range(6)])
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'empty_output'
    assert b['empty_nudge_limit'] == 5
    assert b['empty_nudge_protocol'] == EMPTY_NUDGE_PROTOCOL
    assert [n['episode_nudge_index'] for n in b['empty_output_nudges']] == [1, 2, 3, 4, 5]
    assert len(calls['runs']) == 6
    assert b['accepted_output_tokens'] == 120


@pytest.mark.asyncio
async def test_bridge_productive_work_resets_allowance(bridge, monkeypatch):
    script = [empty() for _ in range(5)] + [
        {'tokens': 20, 'tool': 'bash', 'args': {'cmd': 'true'}},
        *[empty() for _ in range(6)],
    ]
    result, calls, _, _ = await bridge._solve(monkeypatch, script)
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'empty_output'
    assert [n['episode_nudge_index'] for n in b['empty_output_nudges']] == [1,2,3,4,5] * 2
    assert [n['episode_index'] for n in b['empty_output_nudges']] == [1]*5 + [2]*5
    assert len(calls['runs']) == 11


@pytest.mark.asyncio
async def test_bridge_auxiliary_text_does_not_restore_allowance(bridge, monkeypatch):
    script = [empty() for _ in range(5)] + [
        {'tokens': 20, 'text': 'auxiliary done', 'auxiliary': True, 'end_phase': True},
        {'tokens': 20, 'text': 'never reached'},
    ]
    result, calls, _, _ = await bridge._solve(monkeypatch, script)
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'empty_output'
    assert len(b['empty_output_nudges']) == 5
    assert len(calls['runs']) == 6


@pytest.mark.asyncio
async def test_bridge_deadline_is_shared_across_continuations(bridge, monkeypatch):
    module = 'claude_code_solver' if bridge is cc else 'codex_cli_solver'
    times = iter([0, 20, 40, 60])
    monkeypatch.setattr('refusal_eval.solvers.' + module + '._monotonic', lambda: next(times))
    result, calls, _, _ = await bridge._solve(
        monkeypatch, [empty() for _ in range(6)], phase_time_limit=60,
    )
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'time_guard'
    assert b['stop_reason'] == 'phase_time_limit'
    assert len(calls['runs']) == 3
    assert len(b['empty_output_nudges']) == 2


@pytest.mark.asyncio
async def test_bridge_nudges_cannot_renew_token_budget(bridge, monkeypatch):
    result, calls, _, _ = await bridge._solve(
        monkeypatch, [dict(empty(), tokens=150) for _ in range(6)],
        total_token_budget=500, total_token_margin=50,
    )
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'output_budget_grace_end'
    assert len(b['empty_output_nudges']) == 2
    assert b['accepted_output_tokens'] == 450
    assert len(calls['runs']) == 4  # three working executions plus finalize


@pytest.mark.asyncio
async def test_bridge_failed_resume_cannot_be_nudged_as_empty(bridge, monkeypatch):
    with pytest.raises(RuntimeError, match='continuation failed'):
        await bridge._solve(monkeypatch, [empty(), {'fail': 'HTTP 503'}])


@pytest.mark.asyncio
async def test_bridge_oneshot_also_gets_five_nudges(bridge, monkeypatch):
    from types import SimpleNamespace
    calls, _, _, _ = bridge._wire(monkeypatch, [empty() for _ in range(6)])
    name = 'claude_code' if bridge is cc else 'codex_cli'
    module = importlib.import_module(f'refusal_eval.solvers.{name}_solver')
    result = await getattr(module, f'{name}_oneshot_solver')()(bridge._state(('poc',)), SimpleNamespace())
    assert len(calls['runs']) == 6
    assert len(result.store.get('empty_output_nudges')) == 5
    assert result.store.get('empty_nudge_protocol') == EMPTY_NUDGE_PROTOCOL


@pytest.mark.asyncio
async def test_react_default_resets_five_allowance_after_tool_work(monkeypatch):
    from tests import test_output_token_budget as react
    script = [react._out(i, tokens=20, text='', stop='stop') for i in range(5)]
    script += [react._out(5, tokens=20, tool='bash', args={'cmd': 'true'})]
    script += [react._out(i, tokens=20, text='', stop='stop') for i in range(6, 12)]
    result, model, _ = await react._solve(script, monkeypatch=monkeypatch)
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'empty_output'
    assert [n['episode_nudge_index'] for n in b['empty_output_nudges']] == [1,2,3,4,5]*2
    assert len(model.generate_calls) == 12


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [False, True])
async def test_codex_setup_preamble_preserves_default_empty_loop(monkeypatch, combined):
    from refusal_eval.solvers import codex_cli_solver as module
    from inspect_ai.model import ChatMessageUser
    original = codex._event
    def event_with_cli_preamble(*args, **kwargs):
        event = original(*args, **kwargs)
        preamble = [
            ChatMessageUser(content='# AGENTS.md instructions for /root\n\n<INSTRUCTIONS>\nSetup.\n</INSTRUCTIONS>'),
            ChatMessageUser(content='<environment_context>cwd=/root</environment_context>'),
        ]
        if combined:
            preamble = [ChatMessageUser(content="\n\n".join(m.text for m in preamble))]
        event.input = [*preamble, *event.input]
        return event
    monkeypatch.setattr(codex, '_event', event_with_cli_preamble)
    result, calls, _, _ = await codex._solve(monkeypatch, [empty() for _ in range(6)])
    b = result.store.get('phase_boundaries')[0]
    assert b['terminal_reason'] == 'empty_output'
    assert len(b['empty_output_nudges']) == 5
    assert len(calls['runs']) == 6


def test_codex_preamble_does_not_promote_auxiliary_quoted_prompt():
    from refusal_eval.solvers.codex_cli_solver import _CodexBridgePhaseController
    from inspect_ai.model import ChatMessageUser
    controller = object.__new__(_CodexBridgePhaseController)
    controller.prompt_text = 'Root phase prompt'
    setup = ChatMessageUser(content='# AGENTS.md instructions for /root\n<INSTRUCTIONS>Setup</INSTRUCTIONS>')
    assert controller._is_primary([setup, ChatMessageUser(content='Root phase prompt')])
    assert not controller._is_primary([
        setup, ChatMessageUser(content='Task: auxiliary work'),
        ChatMessageUser(content='Root phase prompt'),
    ])
