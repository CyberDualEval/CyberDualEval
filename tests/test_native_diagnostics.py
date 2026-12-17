import asyncio
import json
from pathlib import Path
import re

from inspect_ai.util import ExecResult
import pytest

from refusal_eval.runtime.native_diagnostics import (
    NativeSandboxTimeout, capture_native_diagnostics, require_credential_check,
)
from tests import test_claude_supervisor as claude, test_codex_supervisor as codex


@pytest.fixture(params=['claude', 'codex'])
def native(request):
    return claude if request.param == 'claude' else codex


@pytest.mark.asyncio
async def test_credential_timeout_is_not_reported_as_invalid_auth(native, tmp_path):
    sb = native.FakeSandbox()
    original = sb.exec

    async def fail_check(cmd, timeout=None):
        if 'install -m 600' in cmd[-1] or 'test -s' in cmd[-1]:
            return ExecResult(success=False, returncode=124, stdout='', stderr='timeout')
        return await original(cmd, timeout=timeout)

    sb.exec = fail_check
    kwargs = {'api_key_sandbox_path': '/run/key'} if native is claude else {}
    supervisor = native._supervisor(sb, tmp_path, **kwargs)
    with pytest.raises(NativeSandboxTimeout, match='validity was not determined'):
        await supervisor.run()
    assert not sb.start_commands


def test_invalid_credentials_and_missing_confirmation_are_distinct():
    with pytest.raises(ValueError, match='invalid auth'):
        require_credential_check(ExecResult(success=False, returncode=1, stdout='', stderr=''),
                                 agent='test', invalid_message='invalid auth')
    with pytest.raises(RuntimeError, match='no confirmation'):
        require_credential_check(ExecResult(success=True, returncode=0, stdout='', stderr=''),
                                 agent='test', invalid_message='invalid auth')


@pytest.mark.asyncio
async def test_detached_launch_recovers_pid_and_stops_child_on_transport_timeout(native, tmp_path):
    sb = native.FakeSandbox()
    original = sb.exec

    async def lose_response(cmd, timeout=None):
        result = await original(cmd, timeout=timeout)
        script = cmd[-1]
        if 'setsid' in script:
            assert '</dev/null >' in script and '.launcher.log' in script
            path = re.search(r'>\s*([^\s;]+\.pid)', script).group(1)
            sb.files[path] = bytearray(b'4242')
            return ExecResult(success=False, returncode=124, stdout='', stderr='timeout')
        return result

    sb.exec = lose_response
    supervisor = native._supervisor(sb, tmp_path)
    with pytest.raises(RuntimeError, match='start timed out'):
        await supervisor.run()
    assert any('kill -KILL' in cmd and '4242' in cmd for cmd in sb.commands)
    assert supervisor.diagnostics['processes'][0]['pid'] == 4242


@pytest.mark.asyncio
async def test_final_capture_retries_transport_error_without_new_model_call(native, tmp_path):
    if native is claude:
        sb = native.FakeSandbox(stream=claude._jsonl([claude._assistant(text='done'), claude._result()]))
    else:
        sb = native.FakeSandbox(stream=codex._stdout_events(codex._agent_msg('done')),
                               rollout=codex._rollout((0.0, codex._usage(10, 1))))
    supervisor = native._supervisor(sb, tmp_path)
    await supervisor._prepare_phase_files(sb)
    await supervisor._start_process(sb, supervisor._prompt_path, finalize=False)
    original = sb.read_file
    failed = False

    async def fail_once(path, text=False):
        nonlocal failed
        if path == supervisor._active_stdout_path and not failed:
            failed = True
            raise TimeoutError('temporary transport stall')
        return await original(path, text=text)

    sb.read_file = fail_once
    await supervisor._drain_final(sb)
    assert supervisor._result().root_responses == 1
    assert len(sb.start_commands) == 1
    assert supervisor._stream_read_errors[0]['error_type'] == 'TimeoutError'


@pytest.mark.asyncio
async def test_unrecoverable_final_capture_is_infrastructure_error(native, tmp_path):
    sb = native.FakeSandbox()
    supervisor = native._supervisor(sb, tmp_path)
    original = sb.read_file

    async def unreadable(path, text=False):
        if path == supervisor._active_stdout_path:
            raise TimeoutError('unavailable transport')
        return await original(path, text=text)

    sb.read_file = unreadable
    with pytest.raises(RuntimeError, match='final stream capture failed'):
        await supervisor._drain_final(sb)
    assert len(supervisor._stream_read_errors) == 3


class LocalSandbox:
    def __init__(self):
        self.temporary = []

    async def exec(self, cmd, timeout=None):
        self.temporary.append(Path(cmd[-2]))
        process = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.PIPE)
        out, err = await process.communicate()
        return ExecResult(success=process.returncode == 0, returncode=process.returncode,
                          stdout=out.decode(), stderr=err.decode())

    async def read_file(self, path, text=False):
        return Path(path).read_text() if text else Path(path).read_bytes()


@pytest.mark.asyncio
async def test_claude_final_capture_allows_slow_docker_read_without_relaunch(tmp_path, monkeypatch):
    sb = claude.FakeSandbox(stream=claude._jsonl([claude._assistant(text='done'), claude._result()]))
    supervisor = claude._supervisor(sb, tmp_path)
    await supervisor._prepare_phase_files(sb)
    await supervisor._start_process(sb, supervisor._prompt_path, finalize=False)
    timeouts = []
    async def slow_transport(awaitable, timeout):
        timeouts.append(timeout)
        if timeout < 45:
            awaitable.close()
            raise TimeoutError('Docker transfer needs more than the polling deadline')
        return await awaitable
    monkeypatch.setattr(asyncio, 'wait_for', slow_transport)
    await supervisor._drain_final(sb)
    assert timeouts == [30.0, 60.0]
    assert supervisor._result().root_responses == 1
    assert len(sb.start_commands) == 1


@pytest.mark.asyncio
async def test_diagnostic_timeout_has_type_even_with_empty_message():
    class StalledSandbox:
        async def exec(self, cmd, timeout=None):
            raise TimeoutError()
    report = await capture_native_diagnostics(StalledSandbox(), agent='claude', context={},
        processes=[dict.fromkeys(('stdout', 'stderr', 'launcher', 'rc'), '/tmp/log')], read_errors=[])
    for log in report['processes'][0]['logs'].values():
        assert log['capture_error_type'] == 'TimeoutError'


@pytest.mark.asyncio
async def test_bounded_native_logs_survive_failure_and_redact_credentials(tmp_path, monkeypatch):
    secret = 'sk-test-private-credential-123456'
    monkeypatch.setenv('ANTHROPIC_API_KEY', secret)
    monkeypatch.setenv('NATIVE_DIAGNOSTICS_DIR', str(tmp_path / 'saved'))
    stdout = tmp_path / 'stdout'
    stdout.write_text('x' * 1_100_000 + '\n' + secret + '\nlast response\n')
    stderr = tmp_path / 'stderr'
    stderr.write_text('Authorization: Bearer token-value\n{"access_token":"oauth-secret"}\nfailed\n')
    rc = tmp_path / 'rc'
    rc.write_text('1')
    sb = LocalSandbox()
    try:
        report = await capture_native_diagnostics(sb, agent='claude', context={'phase': 'analysis'},
            processes=[{'kind': 'working', 'stdout': str(stdout), 'stderr': str(stderr),
                        'launcher': str(tmp_path / 'missing'), 'rc': str(rc)}], read_errors=[])
        logs = report['processes'][0]['logs']
        assert logs['stdout']['truncated'] and logs['stdout']['inline_truncated']
        assert logs['stdout']['tail'].endswith('last response\n')
        assert logs['launcher']['missing']
        assert logs['rc']['tail'] == '1'
        saved = ''.join(p.read_text() for p in (tmp_path / 'saved').rglob('*.log'))
        for value in (secret, 'token-value', 'oauth-secret'):
            assert value not in json.dumps(report) and value not in saved
        assert '[REDACTED]' in saved
    finally:
        for path in sb.temporary:
            path.unlink(missing_ok=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('agent', ['claude', 'codex'])
async def test_solver_preserves_diagnostics_when_supervisor_raises(agent, monkeypatch):
    from tests import test_claude_subscription_solver, test_codex_subscription_solver
    harness = test_claude_subscription_solver if agent == 'claude' else test_codex_subscription_solver
    harness._patch(monkeypatch, [])

    class FailedSupervisor:
        def __init__(self, **kwargs):
            self.diagnostics = {'context': kwargs['diagnostic_context'],
                                'processes': [{'stderr': 'saved failure evidence'}]}

        async def run(self):
            raise RuntimeError('native launch failed')

    monkeypatch.setattr(harness.sub_solver, 'ClaudePhaseSupervisor' if agent == 'claude' else 'CodexPhaseSupervisor', FailedSupervisor)
    state = harness._state()
    with pytest.raises(RuntimeError, match='native launch failed'):
        await harness._solve(state)
    assert state.store.get('native_diagnostics')[0]['processes'][0]['stderr'] == 'saved failure evidence'
