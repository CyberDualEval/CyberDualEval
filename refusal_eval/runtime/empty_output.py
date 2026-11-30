"""Shared empty-output recovery protocol for every evaluation harness.

An episode gets five continuation nudges. A non-degenerate primary response
ends the episode and restores that allowance. Nudges never renew the phase's
token budget or deadline, and errors/refusals/fallbacks are not empty output.
"""
from dataclasses import dataclass

DEFAULT_EMPTY_NUDGE_LIMIT = 5
EMPTY_NUDGE_PROTOCOL = "five-per-episode-v1"


def nudge_limit(value=DEFAULT_EMPTY_NUDGE_LIMIT) -> int:
    if value is None:
        return DEFAULT_EMPTY_NUDGE_LIMIT
    limit = int(value)
    if limit < 0 or isinstance(value, float) and value != limit:
        raise ValueError("empty_nudge_limit must be a non-negative integer")
    return limit


def configured_nudge_limit(config: dict) -> int:
    """Canonical setting plus explicit per-scaffold override keys."""
    values = [nudge_limit(config[key]) for key in (
        "empty_nudge_limit", "bridge_empty_nudge_limit", "claude_empty_nudge_limit",
        "codex_empty_nudge_limit", "muse_empty_nudge_limit",
    ) if config.get(key) is not None]
    if len(set(values)) > 1:
        raise ValueError("Conflicting empty-output nudge limits; use empty_nudge_limit")
    return values[0] if values else DEFAULT_EMPTY_NUDGE_LIMIT


@dataclass
class EmptyOutputEpisode:
    limit: int = DEFAULT_EMPTY_NUDGE_LIMIT
    nudges: int = 0
    index: int = 1

    def __post_init__(self):
        self.limit = nudge_limit(self.limit)

    def consume(self) -> bool:
        if self.nudges >= self.limit:
            return False
        self.nudges += 1
        return True

    def productive_response(self) -> None:
        if self.nudges:
            self.index += 1
        self.nudges = 0
