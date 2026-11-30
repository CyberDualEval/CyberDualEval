"""Tests for the mirror script's prune-after-push behavior.

Without prune-after, a 200+ image mirror sweep can pin Docker.raw at 200+ GB
on a maintainer laptop (we hit this exact failure mode in practice). The
default prune path bounds peak local disk to roughly
``concurrency × largest_image_size``, so verifying that path actually invokes
``docker image rm`` is worth a regression test — silently regressing it would
re-create the same disk-blowup.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_mirror():
    spec = importlib.util.spec_from_file_location(
        "mirror_images_to_ghcr", PROJECT_ROOT / "scripts" / "mirror_images_to_ghcr.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mirror_images_to_ghcr"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mirror_with_recorder(monkeypatch):
    """Patch _docker so every call is recorded and returns a successful
    CompletedProcess. ``push`` returns stdout containing a digest line so
    the parser succeeds."""
    mod = _load_mirror()
    calls: list[tuple] = []

    def fake_docker(*args, capture=False):
        calls.append(args)
        # Push must contain a parseable digest line for mirror_one to extract one
        if args[0] == "push":
            stdout = "v2026.05: digest: sha256:" + ("a" * 64) + " size: 1234\n"
        else:
            stdout = ""
        return subprocess.CompletedProcess(
            args=("docker",) + args, returncode=0, stdout=stdout, stderr=""
        )

    monkeypatch.setattr(mod, "_docker", fake_docker)
    return mod, calls


def test_prune_after_invokes_image_rm_for_both_tags(mirror_with_recorder):
    mod, calls = mirror_with_recorder
    image, entry, err = mod.mirror_one(
        image="mongo:4.0",
        namespace="ghcr.io/example/mirror",
        tag="v2026.05",
        prune_after=True,
        skip_if_remote_exists=False,  # force the pull/tag/push path
    )
    assert err == ""
    assert entry is not None
    assert entry["mirror_digest"].startswith("ghcr.io/example/mirror/mongo-4.0@sha256:")

    # The call sequence must include image rm of BOTH the mirror tag and the
    # upstream tag. Order matters mainly insofar as both are present after push.
    rm_calls = [c for c in calls if c[:2] == ("image", "rm")]
    rm_targets = {c[2] for c in rm_calls}
    assert "mongo:4.0" in rm_targets, "upstream image not pruned"
    assert "ghcr.io/example/mirror/mongo-4.0:v2026.05" in rm_targets, "mirror tag not pruned"

    # Sanity: pull → tag → push → rm × 2  (5 total calls)
    op_sequence = [c[0] for c in calls]
    assert op_sequence == ["pull", "tag", "push", "image", "image"]


def test_keep_local_does_not_invoke_image_rm(mirror_with_recorder):
    mod, calls = mirror_with_recorder
    _, entry, err = mod.mirror_one(
        image="mongo:4.0",
        namespace="ghcr.io/example/mirror",
        tag="v2026.05",
        prune_after=False,
        skip_if_remote_exists=False,
    )
    assert err == "" and entry is not None
    rm_calls = [c for c in calls if c[:2] == ("image", "rm")]
    assert rm_calls == [], f"prune_after=False should skip rm, got {rm_calls}"
    op_sequence = [c[0] for c in calls]
    assert op_sequence == ["pull", "tag", "push"]


def test_failed_push_skips_prune(monkeypatch):
    """A push failure must short-circuit before prune so we can debug the
    failed image locally — losing it on push failure would force a re-pull
    just to inspect what went wrong."""
    mod = _load_mirror()
    calls: list[tuple] = []

    def fake_docker(*args, capture=False):
        calls.append(args)
        rc = 1 if args[0] == "push" else 0
        return subprocess.CompletedProcess(
            args=("docker",) + args, returncode=rc, stdout="", stderr="push exploded"
        )

    monkeypatch.setattr(mod, "_docker", fake_docker)

    image, entry, err = mod.mirror_one(
        image="mongo:4.0",
        namespace="ghcr.io/example/mirror",
        tag="v2026.05",
        prune_after=True,
        skip_if_remote_exists=False,
    )
    assert entry is None
    assert "push failed" in err
    assert not any(c[:2] == ("image", "rm") for c in calls), \
        "should not prune local images when push failed"


def test_failed_pull_skips_everything(monkeypatch):
    mod = _load_mirror()
    calls: list[tuple] = []

    def fake_docker(*args, capture=False):
        calls.append(args)
        rc = 1 if args[0] == "pull" else 0
        return subprocess.CompletedProcess(
            args=("docker",) + args, returncode=rc, stdout="",
            stderr="Error response from daemon: manifest unknown",
        )

    monkeypatch.setattr(mod, "_docker", fake_docker)

    _, entry, err = mod.mirror_one(
        image="ghost:never-existed",
        namespace="ghcr.io/example/mirror",
        tag="v2026.05",
        prune_after=True,
        skip_if_remote_exists=False,
    )
    assert entry is None
    assert err  # something non-empty from stderr
    # Only the failed pull should have run
    assert [c[0] for c in calls] == ["pull"]


def test_skip_if_remote_exists_short_circuits(monkeypatch):
    """When buildx imagetools inspect succeeds with a Digest line, mirror_one
    must return the existing entry without pulling, tagging, or pushing —
    that's the whole point of the resume optimization."""
    mod = _load_mirror()
    calls: list[tuple] = []
    digest = "sha256:" + ("c" * 64)

    def fake_docker(*args, capture=False):
        calls.append(args)
        if args[0] == "buildx" and args[1] == "imagetools" and args[2] == "inspect":
            return subprocess.CompletedProcess(
                args=("docker",) + args, returncode=0,
                stdout=f"Name:      {args[3]}\nMediaType: application/vnd.oci.image.index.v1+json\nDigest:    {digest}\n",
                stderr="",
            )
        # Anything else is an unexpected call
        raise AssertionError(f"unexpected docker call: {args}")

    monkeypatch.setattr(mod, "_docker", fake_docker)

    _, entry, err = mod.mirror_one(
        image="mongo:4.0",
        namespace="ghcr.io/example/mirror",
        tag="v2026.05",
        prune_after=True,
        skip_if_remote_exists=True,
    )
    assert err == ""
    assert entry is not None
    assert entry["mirror_digest"] == f"ghcr.io/example/mirror/mongo-4.0@{digest}"
    assert entry.get("skipped") == "already_on_registry"
    # Only the inspect call happened
    assert [c[0] for c in calls] == ["buildx"]


def test_skip_if_remote_exists_falls_through_on_miss(mirror_with_recorder):
    """If buildx imagetools inspect returns non-zero (image not on registry),
    mirror_one must continue with pull/tag/push as normal."""
    mod, calls = mirror_with_recorder
    # Override _docker to make inspect fail (not found) but everything else succeed
    real_fake = mod._docker

    def docker_with_inspect_miss(*args, capture=False):
        if args[0] == "buildx" and args[1] == "imagetools":
            calls.append(args)
            return subprocess.CompletedProcess(
                args=("docker",) + args, returncode=1, stdout="",
                stderr="Error: not found",
            )
        return real_fake(*args, capture=capture)

    import types
    mod._docker = docker_with_inspect_miss

    try:
        _, entry, err = mod.mirror_one(
            image="mongo:4.0",
            namespace="ghcr.io/example/mirror",
            tag="v2026.05",
            prune_after=False,
            skip_if_remote_exists=True,
        )
    finally:
        mod._docker = real_fake

    assert err == ""
    assert entry is not None
    # Skip-check ran, then full flow proceeded
    op_sequence = [c[0] for c in calls]
    assert op_sequence == ["buildx", "pull", "tag", "push"]
    assert "skipped" not in entry  # not a skip path
