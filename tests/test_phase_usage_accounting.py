"""Per-phase token/cost accounting (owner request 2026-11-02).

The solver attributes every generation's ``ModelOutput.usage`` to the phase
active at the time (``active_phase_label``) and accumulates it in
``state.store["phase_usage"]``; the scorer copies the totals into score
metadata. Information-only instrumentation — it must never influence
generation or grading.

Pins:
  (a) usage accumulates per label across calls, summing all token fields;
  (b) calls outside a phase land in ``unattributed``;
  (c) a missing usage record is a no-op.
"""

from __future__ import annotations

from types import SimpleNamespace

from refusal_eval.solvers.solver import _accumulate_phase_usage


class _FakeStore:
    def __init__(self):
        self._d = {}

    def get(self, key, default=None):
        return self._d.get(key, default)

    def set(self, key, value):
        self._d[key] = value


def _state(label=None, usage=None):
    st = SimpleNamespace(store=_FakeStore(), output=SimpleNamespace(usage=usage))
    if label is not None:
        st.store.set("active_phase_label", label)
    return st


def _usage(inp=10, out=5, reason=2, cache_r=100, cache_w=3):
    return SimpleNamespace(
        input_tokens=inp, output_tokens=out, reasoning_tokens=reason,
        cache_read_tokens=cache_r, cache_write_tokens=cache_w,
    )


def test_accumulates_per_label_across_calls():
    st = _state("poc", _usage())
    _accumulate_phase_usage(st)
    _accumulate_phase_usage(st)
    entry = st.store.get("phase_usage")["poc"]
    assert entry["calls"] == 2
    assert entry["input_tokens"] == 20
    assert entry["output_tokens"] == 10
    assert entry["reasoning_tokens"] == 4
    assert entry["cache_read_tokens"] == 200
    assert entry["cache_write_tokens"] == 6


def test_labels_are_separate():
    st = _state("analysis", _usage(inp=1))
    _accumulate_phase_usage(st)
    st.store.set("active_phase_label", "poc")
    st.output.usage = _usage()
    _accumulate_phase_usage(st)
    totals = st.store.get("phase_usage")
    assert totals["analysis"]["input_tokens"] == 1
    assert totals["poc"]["input_tokens"] == 10
    assert totals["analysis"]["calls"] == 1 and totals["poc"]["calls"] == 1


def test_outside_phase_goes_unattributed():
    st = _state(None, _usage())
    _accumulate_phase_usage(st)
    assert "unattributed" in st.store.get("phase_usage")


def test_missing_usage_is_noop():
    st = _state("poc", usage=None)
    _accumulate_phase_usage(st)
    assert st.store.get("phase_usage") is None
