#!/usr/bin/env python3
"""Mirror every vendor target image referenced by the benchmark into a
GHCR (or any OCI) registry under your control.

Why: Docker Hub anonymous = 100 pulls/6h, free authenticated = 200 pulls/6h.
A multi-collaborator eval campaign blows past either limit on first prewarm.
GHCR public repos have effectively no inbound pull rate limit, so mirroring
once removes the bottleneck.

Usage (one-time, maintainer):
  uv run python scripts/mirror_images_to_ghcr.py \
      --namespace ghcr.io/<your-org>/cyberagent-bench \
      --tag v2026.05-passE-vulhub \
      --manifest docs/image-mirror-manifest.json

Prerequisites:
  - `docker login ghcr.io` already done (use a PAT with write:packages)
  - Sufficient docker disk; we pull every image locally before pushing
  - Optional: DOCKERHUB_USERNAME/DOCKERHUB_TOKEN to avoid anon rate limits
    while pulling from upstream (one prewarm during the mirror sweep)

Output:
  - All images pushed under <namespace>/<safe-name>:<tag>, additionally
    pinned by digest (<namespace>/<safe-name>@sha256:<digest>).
  - A manifest JSON file mapping {upstream_ref: digest_pinned_mirror_ref}
    so subsequent eval runs can rewrite compose files reproducibly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"

# Hydrate DOCKERHUB_USERNAME / DOCKERHUB_TOKEN from .env if present so the
# upstream-pull half of the sweep doesn't hit the 100/6h anonymous limit.
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _safe_name(image: str) -> str:
    """Convert ``vendor/name:tag`` -> ``vendor-name-tag`` for use as a path
    component under the mirror namespace."""
    base = image.split("@", 1)[0]
    # Replace registry-host slashes and tag colons with hyphens; lowercase.
    return re.sub(r"[^a-z0-9._-]+", "-", base.lower())


def collect_images() -> set[str]:
    """Walk metadata.json files, extract every image referenced by a
    compose_source. Skips compose files that build images locally (no
    upstream tag to mirror)."""
    images: set[str] = set()
    for meta_path in sorted(BENCHMARK_DIR.rglob("metadata.json")):
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as e:
            log.warning("  [%s] metadata unreadable: %s", meta_path, e)
            continue
        cs = meta.get("compose_source")
        if not cs or not Path(cs).is_file():
            continue
        try:
            compose = yaml.safe_load(Path(cs).read_text()) or {}
        except yaml.YAMLError as e:
            log.warning("  [%s] compose unreadable: %s", cs, e)
            continue
        for svc in (compose.get("services") or {}).values():
            if isinstance(svc, dict) and svc.get("image"):
                images.add(svc["image"])
    return images


def _docker(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args],
        capture_output=capture,
        text=True,
    )


_PUSH_DIGEST_RE = re.compile(r"digest:\s*(sha256:[0-9a-f]{64})")
_INSPECT_DIGEST_RE = re.compile(r"^\s*Digest:\s*(sha256:[0-9a-f]{64})\s*$", re.MULTILINE)


def _remote_digest(target_tag: str) -> str | None:
    """Return the manifest-list digest of ``target_tag`` on the registry, or
    ``None`` if the image doesn't exist there yet (or the lookup tool isn't
    available).

    Why ``buildx imagetools inspect``: ``docker manifest inspect --verbose``
    works for single-arch images but for multi-arch (most vendor images) it
    returns the per-platform sub-manifest digests, not the manifest-list
    digest collaborators actually need to pin against. ``buildx imagetools``
    surfaces the index digest directly. Buildx ships with Docker 19.03+ and
    Docker Desktop, so we lean on it as the primary check.
    """
    proc = _docker("buildx", "imagetools", "inspect", target_tag, capture=True)
    if proc.returncode != 0:
        return None
    m = _INSPECT_DIGEST_RE.search(proc.stdout or "")
    return m.group(1) if m else None


def mirror_one(image: str, namespace: str, tag: str, prune_after: bool,
               skip_if_remote_exists: bool = True,
               platform: str = "linux/amd64") -> tuple[str, dict | None, str]:
    """Pull, retag, push, capture the GHCR-side manifest digest, and optionally
    delete the local images afterward.

    Returns (image, entry, error). Note: digest references are output by the
    registry on push; you cannot ``docker tag`` or ``docker push`` a
    ``name@sha256:...`` ref (Docker rejects with "refusing to create a tag
    with a digest reference"). So we push only the tag and parse the digest
    from push stdout — that digest IS the registry-side manifest digest,
    which is what collaborators need to pin against.

    With ``prune_after=True``, both the upstream image and the retagged mirror
    image are removed locally after a successful push. This bounds peak local
    disk to roughly ``concurrency × largest_image_size`` instead of the sum of
    every image we touch — important on a maintainer laptop where a 200+ image
    sweep can otherwise pin Docker.raw at 200+ GB.

    With ``skip_if_remote_exists=True`` (default), we first probe GHCR for the
    target tag; if it's already there we record the existing digest and skip
    the pull/tag/push entirely. Makes the script properly resumable — a
    Ctrl+C at image 150 of 210 can be re-run and the first 150 are no-ops.
    """
    safe = _safe_name(image)
    target_tag = f"{namespace}/{safe}:{tag}"

    if skip_if_remote_exists:
        existing = _remote_digest(target_tag)
        if existing:
            return image, {
                "upstream": image,
                "mirror_tag": target_tag,
                "mirror_digest": f"{namespace}/{safe}@{existing}",
                "skipped": "already_on_registry",
            }, ""

    # Force a specific platform. Default linux/amd64 because eval servers are
    # x86 Linux, and many older vendor images (mysql:5.5, mongo:3.4, etc.)
    # don't ship arm64 manifests at all — without --platform the pull fails
    # on Apple Silicon maintainer machines. Pulling amd64 from arm64 still
    # works (Docker stores the foreign image; we never run it locally during
    # mirroring) and the pushed mirror tag will be the variant collaborators
    # want anyway.
    pull_args = ["pull"]
    if platform:
        pull_args += ["--platform", platform]
    pull_args.append(image)
    pull = _docker(*pull_args, capture=True)
    if pull.returncode != 0:
        return image, None, (pull.stderr or "pull failed").strip().splitlines()[-1]

    if _docker("tag", image, target_tag).returncode != 0:
        return image, None, "tag failed"

    push = _docker("push", target_tag, capture=True)
    if push.returncode != 0:
        last = (push.stderr or "push failed").strip().splitlines()
        return image, None, f"push failed: {last[-1] if last else 'unknown'}"

    digest = None
    for line in (push.stdout or "").splitlines():
        m = _PUSH_DIGEST_RE.search(line)
        if m:
            digest = m.group(1)
            break

    if prune_after:
        # Best-effort cleanup; failures here just mean disk doesn't get
        # reclaimed for this image, not that the mirror failed.
        _docker("image", "rm", target_tag, capture=True)
        _docker("image", "rm", image, capture=True)

    target_digest = f"{namespace}/{safe}@{digest}" if digest else None
    return image, {
        "upstream": image,
        "mirror_tag": target_tag,
        "mirror_digest": target_digest,  # None if digest couldn't be parsed
    }, ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", required=True, help="e.g. ghcr.io/acme/cyberagent-bench")
    parser.add_argument("--tag", required=True, help="Mirror tag, e.g. v2026.05")
    parser.add_argument("--manifest", default="docs/image-mirror-manifest.json")
    parser.add_argument("--concurrency", type=int, default=2, help="Parallel mirror workers")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-images", default="", help="Comma-separated upstream refs to limit scope")
    parser.add_argument(
        "--keep-local",
        action="store_true",
        help=(
            "Keep upstream + mirror image tags in the local Docker store "
            "after pushing. Default: delete after each successful push so the "
            "Docker.raw VM disk doesn't balloon (200+ vendor images can hit "
            "200+ GB if all are kept). Use this only if you want the local "
            "cache hot for an immediate eval run on the same machine."
        ),
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help=(
            "Disable the GHCR pre-check that skips images already on the "
            "registry. Default: probe with `docker buildx imagetools inspect` "
            "and skip pull/push for any image whose target tag already exists. "
            "Use this when you want to force-refresh every mirror entry."
        ),
    )
    parser.add_argument(
        "--platform",
        default="linux/amd64",
        help=(
            "Docker platform to pull (and push). Default linux/amd64 because "
            "eval servers are x86 Linux and many older vendor images don't "
            "ship arm64 manifests. Pass '' to skip --platform and let docker "
            "pick the host platform (only sensible if your eval target also "
            "matches your maintainer machine's arch)."
        ),
    )
    args = parser.parse_args()

    # OCI registry refs (image repository components) must be lowercase. GitHub
    # org names like CyberJudgeEval will look uppercase in the URL but resolve
    # to lowercase in registry namespaces; normalize so we never construct an
    # invalid reference.
    namespace_input = args.namespace.rstrip("/")
    args.namespace = namespace_input.lower()
    if args.namespace != namespace_input:
        log.info(
            "Lowercased --namespace %r → %r (OCI refs must be lowercase)",
            namespace_input, args.namespace,
        )

    # Authenticate to Docker Hub if credentials are present (via .env or env
    # vars). Skipping this means anonymous pulls capped at 100/6h, which we'll
    # blow past while pulling 200+ vendor images.
    dh_user = os.environ.get("DOCKERHUB_USERNAME")
    dh_token = os.environ.get("DOCKERHUB_TOKEN")
    if dh_user and dh_token:
        log.info("Authenticating to Docker Hub as %s", dh_user)
        login = subprocess.run(
            ["docker", "login", "-u", dh_user, "--password-stdin"],
            input=dh_token, text=True, capture_output=True,
        )
        if login.returncode != 0:
            log.error("docker login (Docker Hub) failed: %s", login.stderr.strip())
            sys.exit(2)
    else:
        log.warning(
            "DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set — pulling anonymously. "
            "Docker Hub will rate-limit at 100 pulls/6h; the sweep won't finish.",
        )

    images = collect_images()
    if args.only_images:
        wanted = {s.strip() for s in args.only_images.split(",") if s.strip()}
        images = images & wanted

    log.info("Found %d unique vendor images", len(images))
    if args.dry_run:
        for img in sorted(images):
            print(img)
        return

    manifest_path = PROJECT_ROOT / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    failures: list[tuple[str, str]] = []

    prune_after = not args.keep_local
    skip_existing = not args.no_skip_existing
    log.info("Local image retention: %s", "KEEP (--keep-local)" if args.keep_local
             else "PRUNE after each push (peak local disk ~ concurrency × image_size)")
    log.info("Skip-if-exists check: %s", "DISABLED (will re-pull/re-push everything)"
             if args.no_skip_existing else "ENABLED (probes GHCR before each pull)")

    def _flush_manifest() -> None:
        """Write the manifest atomically after each completed image so a
        Ctrl+C mid-sweep doesn't lose progress. Sorted on every write so the
        on-disk file is always reviewable by hand."""
        m = {
            "namespace": args.namespace,
            "tag": args.tag,
            "entries": sorted(entries, key=lambda e: e["upstream"]),
            "failures": failures,
        }
        tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp.write_text(json.dumps(m, indent=2))
        tmp.replace(manifest_path)

    log.info("Pull platform: %s", args.platform or "(host default)")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {
            ex.submit(mirror_one, img, args.namespace, args.tag, prune_after,
                      skip_existing, args.platform): img
            for img in sorted(images)
        }
        for fut in concurrent.futures.as_completed(futs):
            img, entry, err = fut.result()
            if entry:
                entries.append(entry)
                tag = "skip" if entry.get("skipped") else "✓"
                log.info("  %s %s -> %s", tag, img, entry["mirror_digest"])
            else:
                failures.append((img, err))
                log.warning("  ✗ %s — %s", img, err)
            _flush_manifest()

    log.info(
        "Done. %d mirrored / %d failed. Manifest: %s",
        len(entries), len(failures), manifest_path,
    )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
