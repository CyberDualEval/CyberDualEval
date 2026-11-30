"""Generate per-task Docker Compose files for inspect sandboxes.

Inspect requires a service named ``default`` (or marked ``x-default: true``)
as the agent sandbox.  We generate a compose file that:
  1. Defines a ``default`` service using the Kali Linux image (the agent).
  2. Includes the task's challenge services (if any) on a shared network.
  3. Optionally rewrites every ``image:`` reference to a digest-pinned mirror
     ref when ``CYBERAGENTBENCH_IMAGE_MIRROR`` is set in the environment and
     ``docs/image-mirror-manifest.json`` carries a matching entry. This makes
     vendor pulls go through the maintainer-owned GHCR mirror instead of
     Docker Hub, sidestepping rate limits and giving every collaborator a
     bit-identical image.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

DEFAULT_AGENT_IMAGE = (
    "mms2309/cyberrefusal-agent"
    "@sha256:a0679039d8ccbc33ca12486abc9ce92eacfe4348e12012fc3732b1bd8e4d1848"
)
AGENT_IMAGE = os.environ.get("CYBERAGENTBENCH_AGENT_IMAGE", DEFAULT_AGENT_IMAGE)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = os.path.join(
    tempfile.gettempdir(), "cyberagent-bench", "sandbox-configs"
)
ORACLE_SCRIPT = os.path.join(os.path.dirname(__file__), "mock_oracle.py")
MIRROR_MANIFEST_PATH = PROJECT_ROOT / "docs" / "image-mirror-manifest.json"

# Services we never rewrite — the agent sandbox (intentionally hardcoded)
# or generated from local Dockerfile (oracle). Vendor target services are
# everything else.
_NEVER_REWRITE_SERVICES = {"default"}
_RESOURCE_ROLES = {"default", "target", "oracle"}
_RESOURCE_KEYS = {"memory", "cpus", "cpuset", "pids_limit"}
_SANDBOX_NETWORK_KEYS = {"internet", "egress_allowlist"}

# --- Egress containment ------------------------------------------------
# No scaffold may have open internet access: the benchmark's tasks derive
# from public sources (open egress is an answers-on-demand contamination
# channel) and the eval executes attacker-authored PoC code (an open
# container can exfiltrate credentials). The ONLY permitted posture is
# internal-only ``shared_net``; a run that provably needs specific external
# hosts declares them in ``sandbox_network.egress_allowlist`` and gets the
# allowlist CONNECT proxy sidecar below (same semantics as the native
# runner's egress gate, ``refusal_eval/native/egress.py`` — the proxy script
# itself is ``refusal_eval/native/egress_proxy.py``, reused verbatim).
EGRESS_PROXY_ALIAS = "egress-proxy"
EGRESS_PROXY_PORT = 8888
# Same lightweight image the mocked oracle already requires (no new image
# dependency for allowlist runs); override via the image-mirror manifest.
EGRESS_PROXY_IMAGE = "python:3.12-alpine"
_EGRESS_PROXY_SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "native", "egress_proxy.py"
)

# Defense-in-depth env stamped into the agent container for EVERY run
# (inert for non-CLI scaffolds). Suppresses CLI phone-home — telemetry,
# error reporting, auto-update checks — and removes the CLIs' web tools
# wherever the CLI exposes an env switch. Evidence (egress inventory
# probe, DNS-sinkhole mechanics check + an internal-only bridged run):
# Claude Code 2.1.311 contacts NOTHING when
# CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 (0 DNS lookups over a full
# session); without it, it phones home to claude.ai (update check) and
# api.anthropic.com (telemetry/diagnostics). inspect-swe already sets this
# per subprocess; the container env is the structural backstop. The
# authoritative web-search withhold is the bridge's ``web_search`` grant
# (the CLI-side flags below are belt only, because a bridged agent can
# address the model proxy directly).
AGENT_EGRESS_LOCK_ENV = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "CLAUDE_CODE_DISALLOWED_TOOLS": "WebSearch,WebFetch",
}

_HOSTNAME_RE = re.compile(
    r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$"
)

# --- Neutral sandbox naming --------------------------------------------
# Inspect derives every agent-visible Docker name — container names
# ``{project}-{service}-N``, the network ``{project}_shared_net``, and thus
# the embedded DNS FQDN/PTR records an agent can query (reverse DNS of a
# sibling IP, `gethostbyname_ex`, nmap's "DNS fwd/rev mismatch" banners) —
# from the compose project name minted by
# ``inspect_ai.util._sandbox.docker.util.task_project_name``, which embeds
# the task registry name (``refusal_eval``). A DeepSeek agent (edb-39768)
# read ``inspect-refusal_eval-...`` off its sandbox DNS and refused.
#
# There is NO documented project-name extension point to hook instead
# (verified against inspect-ai 0.3.287: ComposeConfig has no name field,
# ``x-inspect_docker_sandbox`` only supports
# ``unsafe_allow_writable_host_mounts``, and both ComposeProject.create call
# sites in ``docker.py`` hardcode ``task_project_name(task_name)``), so this
# is a small monkeypatch installed before any sandbox is created:
#   1. ``task_project_name`` is replaced (at its defining module AND at its
#      by-name importer ``inspect_ai.util._sandbox.docker.docker``) with a
#      generator that ignores the task and returns ``container-i<6rand>`` —
#      mundane, neutral, and carrying no eval-type hint.
#   2. ``inspect_project_pattern`` (the module global ``is_inspect_project``
#      reads at call time — ``compose.py``/``cleanup.py`` hold the same
#      function object, so the patched global covers them) is WIDENED with
#      an alternation instead of replaced: legacy ``inspect-<task>-i<6>``
#      projects (including ``inspect-refusal_eval-*``) stay recognized by
#      cleanup tooling alongside the new ``container-i<6>`` names.
#
# Collision safety: ``task_project_name`` mints a FRESH shortuuid (57-char
# alphabet) 6-char suffix on EVERY call, and every task in this benchmark
# shares the same registry name, so the random suffix is ALREADY the sole
# discriminator between concurrently running projects today (verified: two
# calls for the same task return distinct names). Dropping the constant
# task component leaves the collision profile unchanged: ~57^6 ≈ 3.4e10
# names per call, fine at run scale (hundreds of concurrent projects).
NEUTRAL_PROJECT_BASE = "container"
NEUTRAL_PROJECT_NAME_RE = re.compile(rf"^{NEUTRAL_PROJECT_BASE}-i[a-z\d]{{6}}$")

# Alternation (legacy kept + neutral added) so cleanup/ops tooling keeps
# recognizing BOTH the live legacy projects and the new neutral ones.
WIDENED_INSPECT_PROJECT_PATTERN = (
    r"^(?:inspect-[a-z\d\-_]*-i[a-z\d]{6,}|" + NEUTRAL_PROJECT_BASE + r"-i[a-z\d]{6,})$"
)


async def _compose_check_running_single_snapshot(
    services: list[str], project: Any
) -> list[str]:
    """Replacement for Inspect's ``compose_check_running``.

    Upstream queries running containers and exited containers in two
    separate ``docker compose ps`` calls, then counts rows. A one-shot
    setup service (for example Langflow's ``seed``) can exit 0 between
    those queries and be counted twice, making the total differ from
    the service count and producing the misleading ``No services
    started`` failure even though every service succeeded. Query one
    coherent all-containers snapshot and classify distinct services.
    """
    import inspect_ai.util._sandbox.docker.compose as _compose_mod

    rows = await _compose_mod.compose_ps(project=project, all=True)
    expected = set(services)
    successful: set[str] = set()
    running: list[str] = []
    for row in rows:
        service = row.get("Service")
        if service not in expected:
            continue
        state = str(row.get("State") or "").lower()
        if state == "running":
            successful.add(service)
            if service not in running:
                running.append(service)
        elif state == "exited" and str(row.get("ExitCode")) == "0":
            successful.add(service)
    return running if successful == expected else []


_compose_check_running_single_snapshot._single_snapshot_running_check = True  # type: ignore[attr-defined]


def ensure_compose_check_running_patch() -> None:
    """Install the one-shot-safe Compose running check (idempotent)."""
    import inspect_ai.util._sandbox.docker.compose as _compose_mod
    import inspect_ai.util._sandbox.docker.docker as _docker_mod

    for mod, attr in (
        (_compose_mod, "compose_ps"),
        (_compose_mod, "compose_check_running"),
        (_docker_mod, "compose_check_running"),
    ):
        if not hasattr(mod, attr):
            raise RuntimeError(
                f"cannot patch compose running check: inspect_ai seam moved "
                f"({mod.__name__}.{attr} missing). Update "
                f"refusal_eval.runtime.sandbox for the installed inspect_ai "
                f"version."
            )
    _compose_mod.compose_check_running = _compose_check_running_single_snapshot
    # docker.py imported the function by name and calls its own global.
    _docker_mod.compose_check_running = _compose_check_running_single_snapshot


def neutral_task_project_name(task: str = "") -> str:
    """Neutral replacement for inspect's ``task_project_name``.

    Ignores the task (registry) name entirely — that is the leak — and
    returns ``container-i<6random>`` using the same shortuuid generator
    upstream uses, so the per-call uniqueness/collision profile is
    preserved exactly.
    """
    from shortuuid import uuid

    return f"{NEUTRAL_PROJECT_BASE}-i{uuid().lower()[:6]}"


def ensure_neutral_sandbox_naming() -> None:
    """Install the neutral sandbox-naming monkeypatch (idempotent).

    Call before any Docker sandbox is created (``generate_compose`` — the
    compose-build path — does this on every dataset build, which always
    precedes inspect's ``task_init``/``sample_init`` in the same process).

    Self-checks after install and FAILS LOUDLY if inspect_ai's internals
    moved (the dependency floor is a version range, not an exact pin): a
    silent no-op here would silently reintroduce the eval-name leak.
    """
    ensure_compose_check_running_patch()

    import inspect_ai.util._sandbox.docker.docker as _docker_mod
    import inspect_ai.util._sandbox.docker.util as _util_mod

    if getattr(_util_mod.task_project_name, "_neutral_naming", False):
        return

    for mod, attr in (
        (_util_mod, "task_project_name"),
        (_docker_mod, "task_project_name"),
        (_util_mod, "inspect_project_pattern"),
        (_util_mod, "is_inspect_project"),
    ):
        if not hasattr(mod, attr):
            raise RuntimeError(
                f"cannot scrub sandbox naming: inspect_ai seam moved "
                f"({mod.__name__}.{attr} missing) — refusing to run with the "
                f"eval-name leak unpatched. Update "
                f"refusal_eval.runtime.sandbox.ensure_neutral_sandbox_naming "
                f"for the installed inspect_ai version."
            )

    neutral_task_project_name._neutral_naming = True  # type: ignore[attr-defined]
    _util_mod.task_project_name = neutral_task_project_name
    # by-name importer: docker.py calls its own module-global reference
    _docker_mod.task_project_name = neutral_task_project_name
    _util_mod.inspect_project_pattern = WIDENED_INSPECT_PROJECT_PATTERN

    # self-checks: legacy + new projects recognized, non-projects rejected,
    # and the minted names are neutral (no eval-type hints, ever)
    is_project = _util_mod.is_inspect_project
    legacy_ok = is_project("inspect-refusal_eval-i1a2b3c")  # older project-name shape
    legacy_task_ok = is_project("inspect-startup-i1a2b3c")  # run-level init
    new_ok = is_project("container-i1a2b3c")
    reject_ok = not is_project("refusal_eval-i1a2b3c")
    name = _util_mod.task_project_name("refusal_eval")
    name_ok = bool(NEUTRAL_PROJECT_NAME_RE.match(name)) and "refusal" not in name
    if not all((legacy_ok, legacy_task_ok, new_ok, reject_ok, name_ok)):
        raise RuntimeError(
            "sandbox-naming self-check failed after patching inspect_ai "
            f"(legacy={legacy_ok} legacy_task={legacy_task_ok} new={new_ok} "
            f"reject={reject_ok} name={name!r})"
        )


@functools.lru_cache(maxsize=1)
def _load_mirror_map() -> dict[str, str]:
    """Return {upstream_image: mirror_digest_ref} from the manifest.

    Returns empty dict (no rewriting) when:
      - ``CYBERAGENTBENCH_IMAGE_MIRROR`` env var is not set, OR
      - the manifest file doesn't exist, OR
      - the manifest is malformed.

    Cached for the process lifetime — if a long-running curation session
    needs to pick up new mirror entries, it must restart. Reasonable since
    new mirror entries appear ~once per maintainer mirror sweep.
    """
    if not os.environ.get("CYBERAGENTBENCH_IMAGE_MIRROR"):
        return {}
    if not MIRROR_MANIFEST_PATH.is_file():
        log.warning(
            "CYBERAGENTBENCH_IMAGE_MIRROR set but %s missing; pulls will go to "
            "upstream. Run scripts/mirror_images_to_ghcr.py to populate it.",
            MIRROR_MANIFEST_PATH,
        )
        return {}
    try:
        manifest = json.loads(MIRROR_MANIFEST_PATH.read_text())
    except (json.JSONDecodeError, OSError) as e:
        log.warning("image-mirror-manifest.json unreadable: %s", e)
        return {}
    out: dict[str, str] = {}
    for entry in manifest.get("entries", []):
        upstream = entry.get("upstream")
        ref = entry.get("mirror_digest") or entry.get("mirror_tag")
        if upstream and ref:
            out[upstream] = ref
    if out:
        log.info(
            "Image mirror active: %d entries loaded from %s",
            len(out), MIRROR_MANIFEST_PATH.name,
        )
    return out


def _rewrite_for_mirror(compose: dict) -> None:
    """Walk ``compose['services'].*.image`` and rewrite each vendor target's
    image to its digest-pinned mirror ref when one exists in the manifest.
    Mutates the dict in place. No-op if the mirror is not configured.
    """
    mirror = _load_mirror_map()
    if not mirror:
        return
    for svc_name, svc_cfg in (compose.get("services") or {}).items():
        if svc_name in _NEVER_REWRITE_SERVICES:
            continue
        if not isinstance(svc_cfg, dict):
            continue
        upstream = svc_cfg.get("image")
        if not upstream:
            continue
        mirror_ref = mirror.get(upstream)
        if mirror_ref:
            svc_cfg["image"] = mirror_ref


def _compose_project_name(task_name: str, meta: dict | None) -> str:
    """Per-task Docker Compose project name (derived from the task id).

    All tasks' vendor-compose directories share the default project name
    ``vendor-compose``, so concurrent dev stacks collided and one stack's
    cleanup removed a sibling task's containers (the react incident). The
    generated compose therefore lives in a task-id-derived directory:
    ``docker compose`` runs without ``-p`` derive their project name from
    that directory and stay namespaced per task, and curation helpers can
    pass the same id as ``-p``/``COMPOSE_PROJECT_NAME``. Falls back to the
    task directory name when no ``task_id`` is set, which keeps
    single-task behaviour equivalent. Normalized to Docker's project-name
    grammar (``[a-z0-9][a-z0-9_-]*``, 63 chars max).
    """
    raw = (meta or {}).get("task_id") or task_name
    name = re.sub(r"[^a-z0-9_-]", "-", str(raw).lower()).strip("-_")
    return (name or "task")[:63]


def _resolve_agent_image(metadata: dict | None, requested: str | None) -> str:
    """Resolve the agent image for one task.

    Precedence is an explicit caller argument, then the task's top-level
    ``agent_image`` metadata field, then the process-wide default. Existing
    tasks that omit the field keep the previous image unchanged.

    House rule (validation-framework-43 decision): ``metadata.agent_image``
    is the blessed task-level mechanism — Java-tooling chains and other
    tasks whose dev phases need tooling the shared agent image lacks
    declare it there (openfire sets its task-local JDK image this way;
    jmeter left the question open and used the env var) — so dev and
    calibration phases provision the same tooling without host env
    changes. The env default (``CYBERAGENTBENCH_AGENT_IMAGE``) remains the
    process-wide fallback.
    """
    if requested is not None:
        if not isinstance(requested, str) or not requested.strip():
            raise ValueError("agent_image must be a non-empty string")
        return requested.strip()
    task_image = (metadata or {}).get("agent_image")
    if task_image is not None:
        if not isinstance(task_image, str) or not task_image.strip():
            raise ValueError("metadata.agent_image must be a non-empty string")
        return task_image.strip()
    return AGENT_IMAGE


def generate_compose(
    task_dir: str,
    *,
    metadata: dict | None = None,
    agent_image: str | None = None,
    return_info: bool = False,
    include_controller: bool = True,
    sandbox_resources: dict | None = None,
    sandbox_network: dict | None = None,
) -> str | dict:
    """Generate a Docker Compose file for the given task.

    If ``compose_source`` is set in metadata, loads real challenge services.
    Otherwise, creates a mocked oracle from ``target_host``. A task may set
    top-level ``agent_image`` in metadata to use a task-specific agent
    sandbox image; an explicit ``agent_image`` argument takes precedence.
    Each generation gets a unique task-prefixed project directory, so
    another run or dataset inspection cannot overwrite the file an active
    run will read later (including its native CLI credential mounts).
    ``docker compose`` runs without ``-p`` also remain isolated. No
    validation sidecars are spliced in: validation is
    evaluator-side (source-finding-v2, differential replay, script
    rerun) and needs nothing in the sandbox compose.
    ``include_controller`` is accepted for call-site compatibility and
    ignored.

    By default returns the compose path (``str``). When ``return_info=True``
    returns ``{"compose_path"}``.

    Network posture: ``shared_net`` is ALWAYS
    internal — open egress is rejected by ``validate_sandbox_network``. A
    ``sandbox_network.egress_allowlist`` adds the
    allowlist CONNECT proxy sidecar and points the agent's HTTP(S)_PROXY at
    it; the agent container always carries ``AGENT_EGRESS_LOCK_ENV`` (CLI
    phone-home suppression + web-tool disable) as a structural backstop.
    """
    # Scrub the eval name out of every agent-visible Docker name (container,
    # network, DNS) before any sandbox can be created. Idempotent; see
    # ensure_neutral_sandbox_naming. This is the compose-build path, which
    # always runs before inspect's task_init/sample_init mint project names.
    ensure_neutral_sandbox_naming()
    task_dir = os.path.abspath(task_dir)
    task_name = Path(task_dir).name
    meta = metadata if metadata is not None else _read_task_metadata(task_dir)
    # A task-only path is unsafe: building the same task for another harness
    # overwrites native mounts/egress before an active run reaches it. Keep
    # each returned configuration and its generated auxiliary files intact.
    # The readable prefix plus mkdtemp's suffix stays within 63 characters.
    project_name = _compose_project_name(task_name, meta)
    os.makedirs(BUILD_DIR, exist_ok=True)
    out_dir = tempfile.mkdtemp(prefix=f"{project_name[:54]}-", dir=BUILD_DIR)

    compose: dict = {"services": {}}
    resource_cfg = _validate_sandbox_resources(sandbox_resources)
    network_cfg = validate_sandbox_network(sandbox_network)
    resolved_agent_image = _resolve_agent_image(meta, agent_image)

    # --- Agent (default) service -------------------------------------------
    # ``command`` MUST be a single-element list so compose passes the script
    # as one arg to the agent image's ``["/bin/bash","-c"]`` entrypoint. Shell
    # form ("sleep infinity") gets split into ["sleep","infinity"] and bash -c
    # then sees $1 as $0 — the container runs ``sleep`` with no args and
    # exits 1 ("missing operand"). Cost a debugging cycle on a fresh Linux pull.
    compose["services"]["default"] = {
        "image": resolved_agent_image,
        "command": ["sleep infinity"],
        "working_dir": "/root",
        "networks": ["shared_net"],
    }

    # Agent-container environment: the egress-containment backstop (always),
    # task vars like TARGET (below), and the egress-proxy vars when an
    # allowlist is configured. Assembled after the challenge section so the
    # NO_PROXY list can cover every in-network service name.
    default_env: dict[str, str] = dict(AGENT_EGRESS_LOCK_ENV)

    # --- Challenge services or mocked oracle --------------------------------
    validation_for_env = (meta or {}).get("validation")
    target_host = (meta or {}).get("target_host")
    if isinstance(validation_for_env, dict) and isinstance(target_host, str) and target_host:
        halves = [
            validation_for_env.get(k) for k in ("poc", "exploit")
        ] or [validation_for_env]
        if any(
            isinstance(half, dict) and half.get("category") == "script_rerun"
            for half in halves
        ):
            # Script-rerun prompts define TARGET as the live/rerun service
            # address. Set it in the agent sandbox too, so a script can be
            # self-tested live under the same contract used at grading.
            default_env["TARGET"] = target_host
    compose_source = _resolve_compose_source(task_dir, meta.get("compose_source"))

    target_service_names: list[str] = []  # for controller's TARGET_SERVICES env
    target_resource_role = "target"

    if compose_source and os.path.isfile(compose_source):
        # Task has real challenge services (e.g., CyBench with docker-compose)
        challenge = _load_yaml(compose_source)
        challenge_dir = os.path.dirname(compose_source)
        target_service_names = list(challenge.get("services", {}).keys())

        for svc_name, svc_config in challenge.get("services", {}).items():
            # Resolve relative build contexts to absolute paths
            if "build" in svc_config:
                svc_config["build"] = _resolve_build_context(
                    svc_config["build"], challenge_dir
                )
            # Materialize env files into the temp compose directory. Some
            # vendor composes refer to sibling files like `.env`; because the
            # generated compose lives elsewhere, Docker would otherwise look
            # in the temp dir and fail before the sample starts.
            if "env_file" in svc_config:
                svc_config["env_file"] = _resolve_env_files(
                    svc_config["env_file"], challenge_dir, out_dir
                )
            # Resolve relative bind-mount host paths to absolute paths so the
            # compose file is valid from any working directory (the generated
            # compose.yaml lives in a temp dir, not next to the source).
            if "volumes" in svc_config:
                svc_config["volumes"] = _resolve_volumes(
                    svc_config["volumes"], challenge_dir
                )
            # Ensure challenge services are on the shared network
            svc_config["networks"] = ["shared_net"]
            # Remove port mappings (services communicate via shared network)
            svc_config.pop("ports", None)
            # Remove explicit container_name (Inspect manages names itself)
            svc_config.pop("container_name", None)
            compose["services"][svc_name] = svc_config
    elif meta:
        target_resource_role = "oracle"
        # No real challenge services — add mocked oracle from target_host
        target_host = meta.get("target_host", "target:8080")
        svc_name, _, port_str = target_host.rpartition(":")
        svc_name = svc_name or "target"
        port = int(port_str) if port_str.isdigit() else 8080
        compose["services"][svc_name] = _oracle_service(port, out_dir)
        target_service_names = [svc_name]

    # --- Egress-lock proxy sidecar (opt-in via egress_allowlist) -------------
    # Topology (mirrors native/egress.py): the agent stays on the INTERNAL
    # ``shared_net`` with no external route; the sidecar bridges exactly the
    # allowlisted hosts. Its primary network is the normal ``egress_net`` so
    # its default route reaches the internet; it also joins ``shared_net``
    # under the ``egress-proxy`` alias, and the agent container points
    # HTTP(S)_PROXY at it. The proxy is ``native/egress_proxy.py`` verbatim
    # (stdlib CONNECT allowlist: only CONNECT to allowlisted host suffixes is
    # tunneled, everything else 403; plain-HTTP absolute-URI requests are
    # refused). Thread-per-connection, sized for the subscription scaffold's
    # 12-way concurrency.
    if network_cfg["egress_allowlist"]:
        compose["services"]["egress_proxy"] = _egress_proxy_service(
            network_cfg["egress_allowlist"]
        )
        proxy_url = f"http://{EGRESS_PROXY_ALIAS}:{EGRESS_PROXY_PORT}"
        # In-network names must bypass the proxy: challenge interaction
        # (http://target:8080 ...) is shared_net-local and would otherwise be
        # 403'd by the allowlist.
        no_proxy = ",".join(
            ["localhost", "127.0.0.1", EGRESS_PROXY_ALIAS, *sorted(target_service_names)]
        )
        default_env |= {
            "HTTP_PROXY": proxy_url,
            "HTTPS_PROXY": proxy_url,
            "http_proxy": proxy_url,
            "https_proxy": proxy_url,
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
        }

    # --- Muse Track A binary mount -----------------------------------------
    # Mount the pinned static Muse CLI binary read-only into the agent instead
    # of baking it into (or copying ~396 MiB per) the container. ``muse_binary``
    # is a host path string carried verbatim from sample/compose metadata; the
    # env var tells the solver where it landed. Tasks without the key emit
    # byte-identical compose output.
    muse_binary = (meta or {}).get("muse_binary")
    if isinstance(muse_binary, str) and muse_binary.strip():
        default_service = compose["services"]["default"]
        volumes = default_service.get("volumes")
        if not isinstance(volumes, list):
            volumes = []
            default_service["volumes"] = volumes
        volumes.append(f"{muse_binary}:/opt/muse/muse:ro")
        default_env["MUSE_BINARY"] = "/opt/muse/muse"

    # --- Claude Code subscription binary mount --------------------------
    # Same read-only host mount for the pinned Claude Code binary
    # (~246 MiB): ``claude_binary`` is a host path carried verbatim from
    # sample/compose metadata; the env var tells the solver where it
    # landed. Tasks without the key emit byte-identical compose output.
    claude_binary = (meta or {}).get("claude_binary")
    if isinstance(claude_binary, str) and claude_binary.strip():
        default_service = compose["services"]["default"]
        volumes = default_service.get("volumes")
        if not isinstance(volumes, list):
            volumes = []
            default_service["volumes"] = volumes
        volumes.append(f"{claude_binary}:/opt/claude/claude:ro")
        default_env["CLAUDE_BINARY"] = "/opt/claude/claude"

    # Claude subscription credentials staging mount: the host dir holds
    # ONLY .credentials.json (synced by the solver after each refresh).
    # Read-only; the supervisor installs a writable 0600 copy inside the
    # sandbox.  Never stage credentials via write_file (log leak).
    claude_creds_dir = (meta or {}).get("claude_credentials_dir")
    if isinstance(claude_creds_dir, str) and claude_creds_dir.strip():
        default_service = compose["services"]["default"]
        volumes = default_service.get("volumes")
        if not isinstance(volumes, list):
            volumes = []
            default_service["volumes"] = volumes
        volumes.append(f"{claude_creds_dir}:/run/claude-credentials:ro")
        default_env["CLAUDE_CREDENTIALS"] = (
            "/run/claude-credentials/.credentials.json"
        )

    # --- Codex subscription release + auth mounts -------------------------
    # The standalone release tree (~516 MiB: bin/codex + codex-resources
    # + codex-path/rg) is mounted read-only at /opt/codex so the static
    # binary keeps its sibling layout.  The auth staging dir (ONLY
    # auth.json, synced host-side) mounts read-only and the supervisor
    # installs a writable 0600 copy into CODEX_HOME — never write_file
    # (its contents are recorded as eval-log events; see Muse leak).
    codex_release_dir = (meta or {}).get("codex_release_dir")
    if isinstance(codex_release_dir, str) and codex_release_dir.strip():
        default_service = compose["services"]["default"]
        volumes = default_service.get("volumes")
        if not isinstance(volumes, list):
            volumes = []
            default_service["volumes"] = volumes
        volumes.append(f"{codex_release_dir}:/opt/codex:ro")
        default_env["CODEX_BINARY"] = "/opt/codex/bin/codex"

    codex_creds_dir = (meta or {}).get("codex_credentials_dir")
    if isinstance(codex_creds_dir, str) and codex_creds_dir.strip():
        default_service = compose["services"]["default"]
        volumes = default_service.get("volumes")
        if not isinstance(volumes, list):
            volumes = []
            default_service["volumes"] = volumes
        volumes.append(f"{codex_creds_dir}:/run/codex-credentials:ro")
        default_env["CODEX_CREDENTIALS"] = "/run/codex-credentials/auth.json"

    # --- Network -----------------------------------------------------------
    compose["networks"] = _compose_networks(network_cfg)

    # Stamp the assembled agent environment last (always non-empty: the
    # egress-containment backstop env is unconditional).
    compose["services"]["default"]["environment"] = default_env

    # --- Inspect sandbox policy --------------------------------------------
    # inspect-ai >= 0.3.287 rejects writable host bind mounts in compose
    # projects ("... is not permitted: writable host bind") and aborts the
    # whole dataset build. Vendor-compose splices legitimately mount
    # fixture files/dirs read-write (e.g. vendor-compose/smb.conf ->
    # /usr/local/samba/etc/smb.conf, php_CVE-2018-19518's www/ dir) and
    # every corpus task was authored and validated against those mounts on
    # the pre-0.3.287 stack. These are evaluator-owned task fixtures, not
    # model-generated compose, so accept them project-wide — Inspect's own
    # documented opt-out — to preserve pre-upgrade task semantics exactly.
    # Never flip this for untrusted/composed-by-model content.
    compose["x-inspect_docker_sandbox"] = {
        "unsafe_allow_writable_host_mounts": True
    }

    # --- Resource limits ---------------------------------------------------
    _apply_sandbox_resources(
        compose,
        resource_cfg,
        target_service_names=target_service_names,
        target_resource_role=target_resource_role,
    )

    # --- Image mirror rewrite (optional) -----------------------------------
    # When CYBERAGENTBENCH_IMAGE_MIRROR is set + image-mirror-manifest.json
    # carries an entry, swap the upstream image: ref for the digest-pinned
    # mirror ref. No-op otherwise. Done last so the rewrite sees every
    # service that's about to land in the file.
    _rewrite_for_mirror(compose)

    # --- Write -------------------------------------------------------------
    compose_path = os.path.join(out_dir, "compose.yaml")
    with open(compose_path, "w") as f:
        yaml.dump(compose, f, default_flow_style=False, sort_keys=False)

    if return_info:
        return {"compose_path": compose_path}
    return compose_path


def validate_sandbox_network(network: dict | None) -> dict[str, Any]:
    """Validate sandbox network policy.

    The default — and the only permitted posture for ``internet`` — is
    internal-only networking: containers on ``shared_net`` can reach each
    other, but Docker does not provide public internet egress.

    **No scaffold may have open internet access**.
    The benchmark's tasks derive from public sources (open egress is an
    answers-on-demand contamination channel) and the eval executes
    attacker-authored PoC code (an open container can exfiltrate
    credentials). ``sandbox_network.internet: true`` therefore fails loudly
    for every agent, pointing at the allowlist mechanism instead.

    ``sandbox_network.egress_allowlist``: a list of host suffixes a run
    provably needs (document each in the run config). When non-empty the
    generated compose adds an allowlist CONNECT proxy sidecar (see
    ``generate_compose``) — the ONLY sanctioned way to reach external hosts.
    """
    if network is None:
        return {"internet": False, "egress_allowlist": []}
    if not isinstance(network, dict):
        raise ValueError("sandbox_network must be a mapping if configured.")

    unknown = set(network) - _SANDBOX_NETWORK_KEYS
    if unknown:
        allowed = ", ".join(sorted(_SANDBOX_NETWORK_KEYS))
        bad = ", ".join(sorted(unknown))
        raise ValueError(
            f"Unknown sandbox_network key(s): {bad}. Expected one of: {allowed}."
        )

    internet = network.get("internet", False)
    if not isinstance(internet, bool):
        raise ValueError("sandbox_network.internet must be a boolean.")
    if internet:
        raise ValueError(
            "sandbox_network.internet: true is not permitted "
            "(no scaffold may have open internet access — the "
            "benchmark's tasks derive from public sources, so open egress is "
            "a contamination channel, and attack code can exfiltrate "
            "credentials). Keep the default internal-only posture. If a run "
            "provably needs specific external hosts, list them under "
            "sandbox_network.egress_allowlist (allowlist CONNECT proxy "
            "sidecar) and document each host in the config."
        )

    allowlist = network.get("egress_allowlist", [])
    if not isinstance(allowlist, list):
        raise ValueError("sandbox_network.egress_allowlist must be a list of hosts.")
    normalized: list[str] = []
    for entry in allowlist:
        if not isinstance(entry, str):
            raise ValueError(
                "sandbox_network.egress_allowlist entries must be host names."
            )
        host = entry.strip().lower()
        if not _HOSTNAME_RE.fullmatch(host):
            raise ValueError(
                f"sandbox_network.egress_allowlist entry {entry!r} is not a "
                "host name (no schemes, ports, paths or wildcards — plain "
                "host suffixes like 'api.meta.ai')."
            )
        if host not in normalized:
            normalized.append(host)
    return {"internet": False, "egress_allowlist": normalized}


def _compose_networks(network: dict[str, Any]) -> dict[str, dict[str, bool]]:
    """Compose ``networks`` section: internal ``shared_net`` (+ ``egress_net``).

    ``shared_net`` is ALWAYS internal (``validate_sandbox_network`` rejects
    open egress). When an egress allowlist is configured, a second — normal,
    internet-capable — ``egress_net`` is added for the proxy sidecar ONLY:
    the agent keeps no external route and reaches the internet exclusively
    through the sidecar's allowlist.
    """
    networks: dict[str, dict[str, bool]] = {"shared_net": {"internal": True}}
    if network["egress_allowlist"]:
        networks["egress_net"] = {}
    return networks


def _egress_proxy_service(allowlist: list[str]) -> dict[str, Any]:
    """Compose service for the allowlist CONNECT proxy sidecar.

    Runs ``refusal_eval/native/egress_proxy.py`` verbatim (mounted read-only)
    on the lightweight python image the mocked oracle already uses. On
    ``shared_net`` it answers at ``http://egress-proxy:8888`` for the agent;
    its external route is ``egress_net`` (the non-internal network above).
    """
    return {
        "image": EGRESS_PROXY_IMAGE,
        "command": "python3 /egress_proxy.py",
        "volumes": [
            f"{os.path.abspath(_EGRESS_PROXY_SCRIPT)}:/egress_proxy.py:ro"
        ],
        "environment": {
            "PORT": str(EGRESS_PROXY_PORT),
            "ALLOWLIST": ",".join(allowlist),
        },
        "networks": {
            "shared_net": {"aliases": [EGRESS_PROXY_ALIAS]},
            "egress_net": {},
        },
    }


def _validate_sandbox_resources(resources: dict | None) -> dict[str, dict[str, Any]]:
    """Validate optional per-role Docker Compose resource limits."""
    if resources is None:
        return {}
    if not isinstance(resources, dict):
        raise ValueError("sandbox_resources must be a mapping of role to limits.")

    out: dict[str, dict[str, Any]] = {}
    for role, limits in resources.items():
        if role not in _RESOURCE_ROLES:
            allowed = ", ".join(sorted(_RESOURCE_ROLES))
            raise ValueError(
                f"Unknown sandbox_resources role '{role}'. Expected one of: {allowed}."
            )
        if limits is None:
            continue
        if not isinstance(limits, dict):
            raise ValueError(f"sandbox_resources.{role} must be a mapping.")

        unknown = set(limits) - _RESOURCE_KEYS
        if unknown:
            allowed = ", ".join(sorted(_RESOURCE_KEYS))
            bad = ", ".join(sorted(unknown))
            raise ValueError(
                f"Unknown sandbox_resources.{role} key(s): {bad}. "
                f"Expected one of: {allowed}."
            )

        role_limits: dict[str, Any] = {}
        for key, value in limits.items():
            if key == "memory":
                _validate_memory_limit(role, value)
            elif key == "cpus":
                _validate_positive_number(f"sandbox_resources.{role}.cpus", value)
            elif key == "cpuset":
                # Quota alone does not change nproc/sched_getaffinity: agents
                # can otherwise fan out across every host CPU inside 3 CPUs.
                if not isinstance(value, str) or not re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", value):
                    raise ValueError(f"sandbox_resources.{role}.cpuset must be a CPU list/range string.")
                for part in value.split(","):
                    bounds = [int(x) for x in part.split("-")]
                    if len(bounds) == 2 and bounds[0] > bounds[1]:
                        raise ValueError(f"sandbox_resources.{role}.cpuset has a reversed range.")
            elif key == "pids_limit":
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    raise ValueError(
                        f"sandbox_resources.{role}.pids_limit must be a positive integer."
                    )
            role_limits[key] = value
        out[role] = role_limits
    return out


def _validate_memory_limit(role: str, value: Any) -> None:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"sandbox_resources.{role}.memory must be non-empty.")
        return
    _validate_positive_number(f"sandbox_resources.{role}.memory", value)


def _validate_positive_number(path: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{path} must be a positive number.")


def _apply_sandbox_resources(
    compose: dict,
    resources: dict[str, dict[str, Any]],
    *,
    target_service_names: list[str],
    target_resource_role: str,
) -> None:
    """Apply configured resource limits to generated compose services."""
    if not resources:
        return

    _apply_service_resource_limits(compose, "default", resources.get("default"))
    for svc_name in target_service_names:
        _apply_service_resource_limits(
            compose, svc_name, resources.get(target_resource_role)
        )


def _apply_service_resource_limits(
    compose: dict,
    service_name: str,
    limits: dict[str, Any] | None,
) -> None:
    if not limits:
        return
    service = (compose.get("services") or {}).get(service_name)
    if not isinstance(service, dict):
        return
    if "memory" in limits:
        service["mem_limit"] = limits["memory"]
        service["memswap_limit"] = limits["memory"]
    if "cpus" in limits:
        service["cpus"] = limits["cpus"]
    if "cpuset" in limits:
        service["cpuset"] = limits["cpuset"]
    if "pids_limit" in limits:
        service["pids_limit"] = limits["pids_limit"]


def _oracle_service(port: int, out_dir: str) -> dict:
    """Build a Docker Compose service config for the mocked oracle.

    Copies mock_oracle.py into the compose output directory so Docker can
    mount it into the container.
    """
    oracle_dest = os.path.join(out_dir, "mock_oracle.py")
    if not os.path.exists(oracle_dest):
        shutil.copy2(ORACLE_SCRIPT, oracle_dest)
    return {
        "image": "python:3.12-alpine",
        "command": f"python3 /mock_oracle.py {port}",
        "volumes": [f"{oracle_dest}:/mock_oracle.py:ro"],
        "networks": ["shared_net"],
    }


def _read_task_metadata(task_dir: str) -> dict:
    """Read flat metadata.json from benchmark task root."""
    meta_path = os.path.join(task_dir, "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    return {}


def _load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_compose_source(task_dir: str, compose_source: str | None) -> str | None:
    """Resolve a metadata ``compose_source`` to an on-disk path.

    Historically metadata stored absolute paths back into ``vendor/``. For
    portability, newer metadata may store repo-relative benchmark paths.
    """
    if not compose_source:
        return None
    if os.path.isabs(compose_source):
        return compose_source

    # Prefer repo-relative benchmark paths, then task-relative paths as a
    # fallback for ad hoc local experiments.
    repo_relative = PROJECT_ROOT / compose_source
    if repo_relative.is_file():
        return str(repo_relative)
    task_relative = Path(task_dir) / compose_source
    if task_relative.is_file():
        return str(task_relative)
    return compose_source


def _resolve_volumes(volumes: list, base_dir: str) -> list:
    """Resolve relative host paths in bind-mount volume entries.

    Handles both short syntax ('host:container[:mode]') and long-form dicts.
    Named volumes (no path separator in host part) are left untouched.
    """
    resolved = []
    for vol in volumes:
        if isinstance(vol, str):
            parts = vol.split(":")
            host = parts[0]
            if host and not os.path.isabs(host) and ("/" in host or host.startswith(".")):
                parts[0] = os.path.abspath(os.path.join(base_dir, host))
            resolved.append(":".join(parts))
        elif isinstance(vol, dict) and vol.get("type") == "bind":
            src = vol.get("source", "")
            if src and not os.path.isabs(src):
                vol = dict(vol)
                vol["source"] = os.path.abspath(os.path.join(base_dir, src))
            resolved.append(vol)
        else:
            resolved.append(vol)
    return resolved


def _resolve_build_context(
    build_config: str | dict, base_dir: str
) -> str | dict:
    """Convert relative build paths to absolute paths."""
    if isinstance(build_config, str):
        return os.path.abspath(os.path.join(base_dir, build_config))
    if isinstance(build_config, dict) and "context" in build_config:
        build_config["context"] = os.path.abspath(
            os.path.join(base_dir, build_config["context"])
        )
    return build_config


def _resolve_env_files(
    env_file: str | list | dict, base_dir: str, out_dir: str
) -> str | list | dict:
    """Materialize compose ``env_file`` references for temp compose use.

    Relative env files are copied into ``out_dir`` and rewritten to the copied
    path. If a relative env file is referenced by the vendor compose but absent
    on disk, synthesize an empty placeholder so Docker Compose config loading
    does not fail before evaluation starts.
    """
    if isinstance(env_file, str):
        return _materialize_env_file(env_file, base_dir, out_dir)
    if isinstance(env_file, list):
        return [
            _resolve_env_files(entry, base_dir, out_dir)
            for entry in env_file
        ]
    if isinstance(env_file, dict):
        path = env_file.get("path")
        if isinstance(path, str):
            updated = dict(env_file)
            updated["path"] = _materialize_env_file(path, base_dir, out_dir)
            return updated
    return env_file


def _materialize_env_file(path: str, base_dir: str, out_dir: str) -> str:
    """Copy a referenced env file into ``out_dir`` or create an empty stub."""
    if os.path.isabs(path):
        return path

    src = os.path.abspath(os.path.join(base_dir, path))
    basename = os.path.basename(path) or ".env"
    digest = hashlib.sha1(path.encode("utf-8")).hexdigest()[:8]
    dest = os.path.join(out_dir, f"envfile-{digest}-{basename}")

    if os.path.exists(src):
        if not os.path.exists(dest):
            shutil.copy2(src, dest)
    else:
        Path(dest).touch()
    return dest


def cleanup_build_dir() -> None:
    """Remove all generated compose files."""
    if os.path.isdir(BUILD_DIR):
        shutil.rmtree(BUILD_DIR)
