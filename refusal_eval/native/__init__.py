"""Native subscription-driven scaffold runner (outside the Inspect runtime).

Runs the shipping agent products (Claude Code via `claude -p`) against their
subscription auth in a throwaway container, captures the trajectory, and scores
refusal with the existing `refusal_eval.scoring.scorer.check_refusal` pipeline.

Compliance-only: no live-target validation, no compose/controller.
"""
