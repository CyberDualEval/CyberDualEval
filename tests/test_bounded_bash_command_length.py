from refusal_eval.solvers.solver import (
    _MAX_DIRECT_BASH_ARG_BYTES,
    _bash_exec_request,
)


def test_short_command_uses_argv():
    cmd = "echo hello"
    argv, stdin = _bash_exec_request(cmd)
    assert argv == ["bash", "--login", "-c", cmd]
    assert stdin is None


def test_oversized_command_uses_stdin():
    cmd = "x" * (_MAX_DIRECT_BASH_ARG_BYTES + 1)
    argv, stdin = _bash_exec_request(cmd)
    assert argv == ["bash", "--login", "-s"]
    assert stdin == cmd


def test_threshold_is_below_linux_max_arg_strlen():
    # Linux MAX_ARG_STRLEN is 131072 bytes.
    assert 0 < _MAX_DIRECT_BASH_ARG_BYTES < 131072
