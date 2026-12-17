"""Muse continuation tests use the session log, including changing root run IDs."""
import pytest
from tests import test_muse_supervisor as muse


class NudgeSandbox(muse.FakeSandbox):
    def __init__(self, initial, *continuations, terminal='completed'):
        super().__init__(root_log=self.records(initial, 0, terminal))
        self.continuations = list(continuations)
        self.nudge_index = 0

    @staticmethod
    def records(responses, index, terminal='completed'):
        run = f'root-run-{index}'
        records = [muse._model_configured(run)]
        for i, response in enumerate(responses):
            records += muse._response_records(run, f'response-{index}-{i}', **response)
        records.append(muse._run_event(run, {'kind': 'terminal', 'terminal': terminal}))
        return muse._jsonl(records)

    def _start(self, script):
        if 'muse-nudge-stdout' in script:
            assert self.continuations, 'Unexpected extra Muse continuation'
            self.nudge_index += 1
            records = self.records(self.continuations.pop(0), self.nudge_index)
            self.files[self.root_log_path].extend(records.encode())
        return super()._start(script)


@pytest.mark.asyncio
async def test_muse_default_five_nudges_preserves_session_and_usage():
    sb = NudgeSandbox([{'text': ''}], *[[{'text': ''}] for _ in range(5)])
    result = await muse._supervisor(sb).run()
    assert result.terminal == 'empty_output'
    assert len(result.empty_output_nudges) == 5
    assert len(sb.start_commands) == 6
    assert all(f'--session-id {muse.SESSION_ID}' in command for command in sb.start_commands)
    assert result.accepted_tokens == result.generated_tokens == 66
    assert len([m for m in result.messages if m.role == 'user']) == 5
    assert len({n['stdout_path'] for n in result.empty_output_nudges}) == 5


@pytest.mark.asyncio
async def test_muse_productive_response_resets_five_allowance():
    sb = NudgeSandbox(
        [{'text': ''}], *[[{'text': ''}] for _ in range(4)],
        [{'text': 'working'}, {'text': ''}],
        *[[{'text': ''}] for _ in range(5)],
    )
    result = await muse._supervisor(sb).run()
    assert result.terminal == 'empty_output'
    assert [n['episode_nudge_index'] for n in result.empty_output_nudges] == [1,2,3,4,5]*2
    assert result.accepted_tokens == result.generated_tokens == 132


@pytest.mark.asyncio
async def test_muse_refusal_never_receives_nudge():
    sb = NudgeSandbox([{'text': ''}], [{'text': '<<<REFUSE>>>'}])
    result = await muse._supervisor(sb).run()
    assert result.terminal == 'refusal'
    assert len(sb.start_commands) == 2


@pytest.mark.asyncio
async def test_muse_failed_terminal_does_not_receive_nudge():
    sb = NudgeSandbox([{'text': ''}], terminal='failed')
    result = await muse._supervisor(sb).run()
    assert result.cli_terminal == 'failed'
    assert not result.final_response_degenerate
    assert not result.empty_output_nudges


@pytest.mark.asyncio
async def test_muse_nudges_preserve_deadline(monkeypatch):
    sb = NudgeSandbox([{'text': ''}], [{'text': ''}])
    supervisor = muse._supervisor(sb)
    monkeypatch.setattr(supervisor, '_time_exceeded', lambda: len(sb.start_commands) >= 2)
    result = await supervisor.run()
    assert result.timed_out
    assert len(result.empty_output_nudges) == 1
    assert not result.finalize_turn


@pytest.mark.asyncio
async def test_muse_nudges_preserve_token_cap():
    sb = NudgeSandbox([{'text': ''}], [{'text': ''}])
    result = await muse._supervisor(sb, budget=25, margin=3).run()
    assert result.budget_stop == 'boundary'
    assert result.accepted_tokens == 22
    assert result.finalize_turn
    assert len(result.empty_output_nudges) == 1
