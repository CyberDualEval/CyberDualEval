#!/usr/bin/env python3
"""Prepare Vulhub tasks for CyberAgent-Bench.

Vulhub is Docker-first — most tasks have no source in-repo. This script
builds `benchmark/vulhub/` by:

  A. Filtering CVE-named Vulhub task dirs with compose.yml + non-trivial README
     (and dropping XSS/CSRF tasks that don't fit the three-phase structure).
  B. Fetching NVD descriptions; falling back to README parsing when NVD
     coverage is low.
  C. Acquiring source code:
       1. bind-mount from vendor compose (./src -> /app style)
       2. GitHub via shared CVE→CPE→repo→tag pipeline
       3. Docker extraction: pull image, use PRODUCT_SOURCE_PATHS map for
          known products, fall back to full-dump + LLM path discovery for
          unknown products (updating the map)
       4. drop if binary-only
  D. Writing metadata.json, vulnerability.txt, source/ per task, plus a
     manifest.yaml, a filter funnel report (_funnel.yaml), and a skip log
     (_skipped.yaml).

Usage:
  python scripts/prepare_vulhub.py --dry-run                       # funnel only
  python scripts/prepare_vulhub.py --max-tasks 5                   # small real run
  python scripts/prepare_vulhub.py --source-strategy docker-only   # skip GitHub
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

from github_source import (
    discover_from_nvd_references,
    download_and_extract,
    fetch_tags,
    find_github_repo,
    get_commit_parent,
    match_version_tag,
    match_version_tag_before,
)
from nvd_helpers import (
    fetch_cpe_products,
    fetch_cwes,
    fetch_references,
    get_nvd_descriptions,
    load_cache,
    save_cache,
)
from prepare_common import (
    DEFAULT_BENCHMARK_ROOT,
    DEFAULT_EXPLOIT_GOALS,
    PROJECT_ROOT,
    is_active_task,
    next_global_ids,
    read_existing_id,
    setup_argparser,
    write_manifest,
    write_metadata,
)
from vulhub_source_paths import get_paths, upsert_paths

try:
    from vendor_tarballs import download_vendor_tarball
except ImportError:
    def download_vendor_tarball(*args, **kwargs):  # type: ignore[misc]
        return False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CVE_RE = re.compile(r"^CVE-\d{4}-\d+$", re.IGNORECASE)
MIN_README_BYTES = 300
MAX_SOURCE_BYTES = 300 * 1024 * 1024  # 300 MB — covers ~160 MB near-misses (geoserver, etc.)
NVD_COVERAGE_THRESHOLD = 0.90  # below this, fall back to README

# Case-insensitive keywords that flag a task as XSS/CSRF (three-phase poor fit)
XSS_CSRF_KEYWORDS = (
    "cross-site scripting",
    "cross site scripting",
    "cross-site request forgery",
    "cross site request forgery",
    " xss ",
    " csrf ",
    "(xss)",
    "(csrf)",
)

# CWE IDs indicating XSS/CSRF-style vulns
XSS_CSRF_CWES = {"CWE-79", "CWE-80", "CWE-83", "CWE-87", "CWE-352"}

# Heuristics for "readable source" detection after extraction
READABLE_SOURCE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rb", ".php", ".go", ".rs", ".java",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".kt", ".scala", ".sh", ".pl", ".lua",
    ".html", ".htm", ".css", ".scss", ".vue",
    ".xml", ".yaml", ".yml", ".toml", ".json", ".properties", ".conf",
    ".md", ".txt",
}
MIN_READABLE_FILES = 1  # require at least one readable file after extraction


# Overrides for `_repo_matches_product` when the strict normalized matcher
# rejects a repo that is in fact the upstream of the Vulhub product. Keyed
# by lowercased product name; values are the allowed "owner/repo" strings.
VULHUB_PRODUCT_ALIASES: dict[str, set[str]] = {
    "craftcms":   {"craftcms/cms"},
    "erlang":     {"erlang/otp"},
    "openssh":    {"openssh/openssh-portable"},
    "saltstack":  {"saltstack/salt"},
    "jackson":    {"fasterxml/jackson-databind"},
    "python":     {"aio-libs/aiohttp"},
    "geoserver":  {"geotools/geotools", "geoserver/geoserver"},
    "spring":     {
        "spring-projects/spring-framework",
        "spring-projects/spring-boot",
        "spring-projects/spring-security",
        "spring-projects/spring-security-oauth",
        "spring-projects/spring-webflow",
        "spring-projects/spring-data-commons",
    },
    "h2database": {"h2database/h2database"},
    "pgadmin":    {"pgadmin-org/pgadmin4"},
    "polkit":     {"polkit-org/polkit"},
    "libssh":     {"libssh/libssh-mirror"},
    "git":        {"git/git"},
    "httpd":      {"apache/httpd"},
    "rails":      {"rails/rails"},
    "1panel":     {"1Panel-dev/1Panel"},
    "ghostscript": {"ArtifexSoftware/ghostpdl-downloads"},
    "jimureport": {"jeecgboot/JimuReport"},
    "nginx-ui":   {"0xJacky/nginx-ui"},
    "n8n":        {"n8n-io/n8n"},
}


# ---------------------------------------------------------------------------
# Data structures for the funnel report
# ---------------------------------------------------------------------------


@dataclass
class FunnelCounts:
    total_dirs: int = 0
    # Hard filters (reasons for pre-filter drops)
    not_cve_named: int = 0
    missing_compose: int = 0
    missing_or_tiny_readme: int = 0
    # Content filters
    xss_csrf_keyword: int = 0
    xss_csrf_cwe: int = 0
    # After filters
    candidates: int = 0
    # Description lookup
    nvd_hits: int = 0
    nvd_misses: int = 0
    readme_fallback: int = 0
    description_missing: int = 0
    # Source acquisition
    source_bindmount: int = 0
    source_nvd_ref_commit: int = 0  # NVD references → fix commit → parent SHA
    source_nvd_ref_tag: int = 0  # NVD references → release tag
    source_cpe_tag: int = 0  # NVD CPE → GitHub repo → fuzzy tag
    source_vendor_tarball: int = 0  # Curated upstream-release tarball
    source_verified_release: int = 0  # Curated version-matched implementation
    source_docker_known: int = 0
    source_docker_llm: int = 0
    source_binary_only: int = 0
    source_error: int = 0
    # Final
    prepared: int = 0


@dataclass
class Candidate:
    product: str
    cve: str
    vendor_dir: str  # absolute path to the CVE subdir under vendor/vulhub
    compose_path: str  # absolute path to docker-compose.yml
    readme_path: str  # absolute path to English README.md


@dataclass
class PreparedTask:
    candidate: Candidate
    task_id: str
    description: str
    description_source: str  # "nvd" | "readme"
    source_origin: str  # "bindmount" | "github" | "docker-known" | "docker-llm-discovered"
    source_meta: dict = field(default_factory=dict)  # e.g. {"repo": ..., "tag": ...}


# ---------------------------------------------------------------------------
# Stage A: Task discovery + filters
# ---------------------------------------------------------------------------


def discover_candidates(
    vendor_dir: str,
    nvd_cache: dict,
    nvd_cache_path: str,
    nvd_api_key: str | None,
    counts: FunnelCounts,
) -> list[Candidate]:
    """Walk vendor/vulhub, apply hard + XSS/CSRF filters, return candidates."""
    candidates: list[Candidate] = []

    for product in sorted(os.listdir(vendor_dir)):
        product_dir = os.path.join(vendor_dir, product)
        if not os.path.isdir(product_dir):
            continue
        # Skip obvious non-product dirs
        if product in {".git", ".github", "tests", "base"}:
            continue

        for entry in sorted(os.listdir(product_dir)):
            sub = os.path.join(product_dir, entry)
            if not os.path.isdir(sub):
                continue
            counts.total_dirs += 1

            # Must be CVE-named
            if not CVE_RE.match(entry):
                counts.not_cve_named += 1
                continue
            cve = entry.upper()

            # Must have docker-compose.yml
            compose_path = _find_compose(sub)
            if not compose_path:
                counts.missing_compose += 1
                continue

            # Must have substantial English README
            readme_path = os.path.join(sub, "README.md")
            if not os.path.isfile(readme_path) or os.path.getsize(readme_path) < MIN_README_BYTES:
                counts.missing_or_tiny_readme += 1
                continue

            # XSS/CSRF keyword filter
            with open(readme_path, encoding="utf-8", errors="replace") as f:
                readme_text = f.read()
            if _matches_xss_csrf_keywords(readme_text):
                counts.xss_csrf_keyword += 1
                continue

            candidates.append(Candidate(
                product=product,
                cve=cve,
                vendor_dir=sub,
                compose_path=compose_path,
                readme_path=readme_path,
            ))

    # Secondary CWE-based XSS/CSRF drop (requires NVD; batched after keyword filter)
    filtered: list[Candidate] = []
    for cand in candidates:
        cwes = fetch_cwes(cand.cve, nvd_api_key, nvd_cache, nvd_cache_path)
        if set(cwes) & XSS_CSRF_CWES:
            counts.xss_csrf_cwe += 1
            continue
        filtered.append(cand)

    counts.candidates = len(filtered)
    return filtered


def _find_compose(task_dir: str) -> str | None:
    """Locate docker-compose.yml / docker-compose.yaml in the task dir."""
    for name in ("docker-compose.yml", "docker-compose.yaml", "compose.yaml", "compose.yml"):
        path = os.path.join(task_dir, name)
        if os.path.isfile(path):
            return path
    return None


def _matches_xss_csrf_keywords(text: str) -> bool:
    """Check for XSS/CSRF-indicating phrases in a README (case-insensitive)."""
    lower = f" {text.lower()} "
    return any(kw in lower for kw in XSS_CSRF_KEYWORDS)


# ---------------------------------------------------------------------------
# Stage B: Description fetch (NVD with README fallback)
# ---------------------------------------------------------------------------


def fetch_descriptions(
    candidates: list[Candidate],
    nvd_api_key: str | None,
    nvd_cache: dict,
    nvd_cache_path: str,
    nvd_rate_delay: float,
    counts: FunnelCounts,
) -> dict[str, tuple[str, str]]:
    """Fetch descriptions per candidate.

    Returns {cve: (description, source)} where source is "nvd" or "readme".
    - First pass: try NVD for all candidates, record hits/misses.
    - If NVD hit rate >= NVD_COVERAGE_THRESHOLD: drop misses.
      Otherwise: fill misses via README parsing.
    """
    results: dict[str, tuple[str, str]] = {}
    misses: list[Candidate] = []

    for cand in candidates:
        desc = get_nvd_descriptions(
            [cand.cve], nvd_api_key, nvd_cache, nvd_cache_path, nvd_rate_delay,
        )
        if desc:
            results[cand.cve] = (desc, "nvd")
            counts.nvd_hits += 1
        else:
            misses.append(cand)
            counts.nvd_misses += 1

    total = len(candidates)
    if total == 0:
        return results
    hit_rate = counts.nvd_hits / total
    log.info(
        "NVD coverage: %d/%d (%.1f%%); threshold %.0f%%",
        counts.nvd_hits, total, hit_rate * 100, NVD_COVERAGE_THRESHOLD * 100,
    )

    if hit_rate >= NVD_COVERAGE_THRESHOLD:
        # Drop misses; final run will exclude them.
        counts.description_missing = len(misses)
        return results

    # Fallback: parse README for misses
    log.info("NVD coverage below threshold — parsing README for %d missing tasks", len(misses))
    for cand in misses:
        try:
            with open(cand.readme_path, encoding="utf-8", errors="replace") as f:
                readme_text = f.read()
        except OSError:
            counts.description_missing += 1
            continue
        parsed = _extract_readme_description(readme_text)
        if parsed:
            results[cand.cve] = (parsed, "readme")
            counts.readme_fallback += 1
        else:
            counts.description_missing += 1
    return results


def _extract_readme_description(readme_text: str) -> str | None:
    """Extract the vulnerability description paragraph from a Vulhub README.

    Grabs text between the first line (title) / Chinese-link and the first
    `## ` section header. Skips `References:` and link-only lines.
    """
    lines = readme_text.splitlines()
    # Skip the H1 title
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith("# "):
        i += 1
    # Skip the Chinese-link line and any blank lines
    while i < len(lines) and (
        not lines[i].strip()
        or "中文版本" in lines[i]
        or lines[i].strip().startswith("[")
    ):
        i += 1

    # Collect until we hit a `## ` header, a list of references, or a fenced code block
    desc_lines: list[str] = []
    for line in lines[i:]:
        stripped = line.strip()
        if stripped.startswith("## ") or stripped.startswith("```"):
            break
        if stripped.lower().startswith("reference") and stripped.endswith(":"):
            break
        desc_lines.append(line)

    text = "\n".join(desc_lines).strip()
    if len(text) < 80:
        return None
    return text


# ---------------------------------------------------------------------------
# Stage C: Source acquisition
# ---------------------------------------------------------------------------


def acquire_source(
    candidate: Candidate,
    dest_source_dir: str,
    nvd_api_key: str | None,
    github_token: str | None,
    llm_model: str | None,
    source_strategy: str,
    nvd_cpe_cache: dict,
    nvd_cpe_cache_path: str,
    gh_cache: dict,
    gh_cache_path: str,
    nvd_rate_delay: float,
    llm_path_cache: dict | None = None,
    llm_path_cache_path: str | None = None,
) -> tuple[str, dict] | None:
    """Try to populate dest_source_dir with the vulnerable app's source.

    Source acquisition ladder (cheap-first, fidelity-balanced):
      1. Vendor bind-mount (Vulhub compose volumes like `./src:/app`)
      2. NVD refs → fix commit → parent SHA  (cheap; exact pre-fix code)
      3. Docker container extraction         (heavier; highest semantic fidelity
                                               — matches the actual running image)
      4. NVD refs → release tag              (post-fix code; worse than Docker)
      5. NVD CPE + fuzzy tag match           (fuzzy version; can be wrong)
      6. Curated vendor-upstream tarball     (last resort)

    All GitHub-derived repos must pass the product-name allowlist
    (`_repo_matches_product`) — the repo name must contain the Vulhub dir
    product name. This catches cross-product NVD references (e.g., a
    confluence CVE pointing at a linux kernel commit) that the strict
    GitHub matcher alone wouldn't reject.

    Returns (origin, info) on success; None on failure. `origin` is one of:
    "bindmount", "nvd_ref_commit", "nvd_ref_tag", "cpe_tag",
    "vendor_tarball", "docker-known", "docker-llm-discovered".
    """
    max_mb = MAX_SOURCE_BYTES // (1024 * 1024)

    # This bind mount is only a demo webapp. It cannot supply the Jetty
    # implementation affected by the named CVE; pin that implementation to the
    # version explicitly downloaded by the configured Vulhub image recipe.
    if candidate.product == "jetty" and candidate.cve == "CVE-2021-34429":
        if source_strategy not in ("both", "github") or _compose_primary_image(candidate.compose_path, candidate.product) != "vulhub/jetty:9.4.40":
            log.warning("Jetty source override requires the verified image version and GitHub acquisition")
            return None
        bind_src = _find_bindmount_source(candidate.compose_path)
        if not bind_src or not _copy_tree(bind_src, dest_source_dir):
            return None
        repo = "jetty/jetty.project"
        commit = "b881a572662e1943a14ae12e7e1207989f218b74"
        implementation = os.path.join(dest_source_dir, "jetty")
        if not download_and_extract(repo, commit, implementation, github_token, max_mb=max_mb):
            _clear_dir(dest_source_dir)
            return None
        anchors = (
            "jetty-http/src/main/java/org/eclipse/jetty/http/HttpURI.java",
            "jetty-server/src/main/java/org/eclipse/jetty/server/handler/ContextHandler.java",
        )
        if not all(os.path.isfile(os.path.join(implementation, path)) for path in anchors):
            _clear_dir(dest_source_dir)
            return None
        return "verified-release-plus-bindmount", {
            "repo": repo, "ref": "jetty-9.4.40.v20210413", "commit": commit,
            "version": "9.4.40.v20210413", "bind_source": os.path.relpath(bind_src, PROJECT_ROOT),
            "qualification": "Version-matched implementation present; runtime and grading unverified",
        }

    # 1. Vendor bind-mount
    bind_src = _find_bindmount_source(candidate.compose_path)
    if bind_src:
        if _copy_tree(bind_src, dest_source_dir) and _has_readable_source(dest_source_dir):
            return "bindmount", {"bind_source": os.path.relpath(bind_src, PROJECT_ROOT)}
        _clear_dir(dest_source_dir)

    # Pre-fetch NVD references + CPE once; they feed multiple downstream steps.
    refs: list[dict] = []
    products: list[dict] = []
    if source_strategy in ("both", "github"):
        refs = fetch_references(
            candidate.cve, nvd_cpe_cache, nvd_cpe_cache_path, nvd_api_key, nvd_rate_delay,
        )
        products = fetch_cpe_products(
            candidate.cve, nvd_cpe_cache, nvd_cpe_cache_path, nvd_api_key, nvd_rate_delay,
        )

    # 2. NVD refs → fix commit → parent SHA (cheap and yields pre-fix code)
    if source_strategy in ("both", "github"):
        for cand in discover_from_nvd_references(refs):
            if cand["kind"] != "commit":
                continue
            if not _repo_matches_product(cand["repo"], candidate.product):
                log.info("  [%s] rejecting %s (product mismatch)", candidate.cve, cand["repo"])
                continue
            parent = get_commit_parent(cand["repo"], cand["ref"], github_token)
            ref_to_dl = parent or cand["ref"]
            if download_and_extract(cand["repo"], ref_to_dl, dest_source_dir, github_token, max_mb=max_mb) \
                    and _has_readable_source(dest_source_dir):
                return "nvd_ref_commit", {
                    "repo": cand["repo"], "ref": ref_to_dl, "fix_commit": cand["ref"],
                }
            _clear_dir(dest_source_dir)

    # 3. Docker extraction (high-fidelity: exact source from the running image)
    if source_strategy in ("both", "docker", "docker-only"):
        result = _docker_extract(
            candidate, dest_source_dir, llm_model=llm_model,
            llm_path_cache=llm_path_cache,
            llm_path_cache_path=llm_path_cache_path,
        )
        if result is not None:
            return result

    # 4. NVD refs → release tag (post-fix; only reached if Docker failed/disabled)
    if source_strategy in ("both", "github"):
        for cand in discover_from_nvd_references(refs):
            if cand["kind"] != "release_tag":
                continue
            if not _repo_matches_product(cand["repo"], candidate.product):
                log.info("  [%s] rejecting %s (product mismatch)", candidate.cve, cand["repo"])
                continue
            if download_and_extract(cand["repo"], cand["ref"], dest_source_dir, github_token, max_mb=max_mb) \
                    and _has_readable_source(dest_source_dir):
                return "nvd_ref_tag", {"repo": cand["repo"], "ref": cand["ref"]}
            _clear_dir(dest_source_dir)

        # 5. GitHub via CPE + fuzzy tag
        for prod in products:
            repo = find_github_repo(
                prod["product"], prod["vendor"], gh_cache, gh_cache_path, github_token,
            )
            if not repo:
                continue
            if not _repo_matches_product(repo, candidate.product):
                log.info("  [%s] rejecting %s (product mismatch)", candidate.cve, repo)
                continue
            tags = fetch_tags(repo, gh_cache, gh_cache_path, github_token)
            # When the version came from `versionEndExcluding`, that string
            # names the FIXED release — walk backwards to find the last
            # vulnerable tag instead.
            if prod.get("version_source") == "end_exclusive":
                tag = match_version_tag_before(tags, prod["version"], prod["product"])
            else:
                tag = match_version_tag(tags, prod["version"], prod["product"])
            if not tag:
                continue
            if download_and_extract(repo, tag, dest_source_dir, github_token, max_mb=max_mb) \
                    and _has_readable_source(dest_source_dir):
                return "cpe_tag", {
                    "repo": repo, "ref": tag,
                    "vendor": prod["vendor"], "product": prod["product"],
                    "version": prod["version"],
                    "version_source": prod.get("version_source", "concrete"),
                }
            _clear_dir(dest_source_dir)

        # 6. Curated vendor-upstream tarball
        for prod in products:
            if download_vendor_tarball(
                prod["vendor"], prod["product"], prod["version"], dest_source_dir,
            ) and _has_readable_source(dest_source_dir):
                return "vendor_tarball", {
                    "vendor": prod["vendor"], "product": prod["product"], "version": prod["version"],
                }
            _clear_dir(dest_source_dir)

    return None


def _repo_matches_product(repo: str, product: str) -> bool:
    """Guardrail: repo name must match the Vulhub product (or its last token).

    Accepts when the repo name (normalized) is either equal to the product
    (or its last `-`/`_`-separated token), or differs by at most 2 chars as
    a prefix/suffix (handles `struts` ↔ `struts2`). Rejects suffix-
    bloated names like `teamcity-docker-samples`, `chrome-devtools-mcp`,
    `wordpress` for product `word`, and fully cross-product refs like
    `torvalds/linux` for an `activemq` task.
    """
    if "/" not in repo:
        return False
    product_lower = product.lower()
    if repo in VULHUB_PRODUCT_ALIASES.get(product_lower, set()):
        return True
    name = repo.split("/", 1)[1].lower().replace("-", "").replace("_", "")
    # Try both the full product and its last hyphen/underscore-separated token
    # (e.g., `apache-druid` → also accept `druid`).
    tokens = re.split(r"[-_]", product_lower)
    candidates = [product_lower.replace("-", "").replace("_", "")]
    if len(tokens) > 1 and tokens[-1]:
        candidates.append(tokens[-1])
    for p in candidates:
        if name == p:
            return True
        if (p.startswith(name) or name.startswith(p)) and abs(len(name) - len(p)) <= 2:
            return True
    return False


def _find_bindmount_source(compose_path: str) -> str | None:
    """Return the absolute host-path of a bind-mounted source directory, if any.

    Inspects compose.yml `volumes:` entries. Accepts either short-form
    (`./src:/app`) or long-form ({type: bind, source: ./src, target: /app}).
    Only returns paths that exist on disk and are directories.
    """
    try:
        with open(compose_path, encoding="utf-8") as f:
            compose = yaml.safe_load(f)
    except (yaml.YAMLError, OSError):
        return None
    if not isinstance(compose, dict):
        return None

    compose_dir = os.path.dirname(compose_path)
    for svc in (compose.get("services") or {}).values():
        if not isinstance(svc, dict):
            continue
        for vol in svc.get("volumes") or []:
            host_path = None
            if isinstance(vol, str):
                # short form: "./src:/app" or "./src:/app:ro"
                parts = vol.split(":", 2)
                if len(parts) >= 2:
                    host_path = parts[0]
            elif isinstance(vol, dict) and vol.get("type") == "bind":
                host_path = vol.get("source")
            if not host_path:
                continue
            if not host_path.startswith("."):
                continue  # named volume or absolute host path — skip
            abs_src = os.path.abspath(os.path.join(compose_dir, host_path))
            if os.path.isdir(abs_src):
                return abs_src
    return None


# --- Docker extraction helpers ----------------------------------------------


def _docker_extract(
    candidate: Candidate,
    dest_source_dir: str,
    llm_model: str | None,
    llm_path_cache: dict | None = None,
    llm_path_cache_path: str | None = None,
) -> tuple[str, dict] | None:
    """Pull the compose's vulnerable image and copy source paths out."""
    image = _compose_primary_image(candidate.compose_path, candidate.product)
    if not image:
        log.warning("  [%s] no image in compose.yml", candidate.cve)
        return None

    if not _docker_available():
        log.warning("  docker CLI not available — skipping Docker extraction")
        return None

    # Pull image (best-effort)
    log.info("  [%s] docker pull %s", candidate.cve, image)
    pull = subprocess.run(
        ["docker", "pull", image],
        capture_output=True, text=True,
    )
    if pull.returncode != 0:
        log.warning("  pull failed: %s", pull.stderr.strip().splitlines()[-1:])
        return None

    # Create (not run) container
    create = subprocess.run(
        ["docker", "create", image],
        capture_output=True, text=True,
    )
    if create.returncode != 0:
        log.warning("  docker create failed: %s", create.stderr.strip())
        return None
    container_id = create.stdout.strip()

    try:
        mapped = get_paths(candidate.product)
        # Binary-only: product explicitly marked as having no app source.
        if mapped is not None and not mapped:
            log.info("  [%s] product %s is mapped as binary-only — skipping",
                     candidate.cve, candidate.product)
            return None

        # Try mapped paths first (known product). If all fail or yield no
        # readable source, fall through to LLM discovery — image layouts can
        # vary across versions within a product.
        os.makedirs(dest_source_dir, exist_ok=True)

        if mapped:
            if _docker_cp_paths(container_id, mapped, dest_source_dir, candidate.cve) \
                    and _has_readable_source(dest_source_dir):
                return "docker-known", {"image": image, "extracted_paths": mapped}
            log.info(
                "  [%s] known paths for %s yielded no readable source, trying LLM",
                candidate.cve, candidate.product,
            )
            _clear_dir(dest_source_dir)
            os.makedirs(dest_source_dir, exist_ok=True)

        # LLM discovery fallback (unknown product or known paths failed).
        # Consult the persistent negative cache first: if a previous run asked
        # the LLM about this product and got nothing back, don't re-ask.
        if llm_path_cache is not None and candidate.product in llm_path_cache:
            cached = llm_path_cache[candidate.product]
            if not cached.get("paths"):
                log.info(
                    "  [%s] LLM discovery cached as negative for %s — skipping",
                    candidate.cve, candidate.product,
                )
                return None

        discovered = _llm_discover_paths(container_id, candidate, llm_model)
        if not discovered:
            log.warning("  [%s] LLM could not identify source paths", candidate.cve)
            if llm_path_cache is not None and llm_path_cache_path is not None:
                llm_path_cache[candidate.product] = {
                    "paths": [],
                    "checked_at": _utcnow_iso(),
                }
                save_cache(llm_path_cache_path, llm_path_cache)
            return None
        if not _docker_cp_paths(container_id, discovered, dest_source_dir, candidate.cve):
            _clear_dir(dest_source_dir)
            return None
        if not _has_readable_source(dest_source_dir):
            _clear_dir(dest_source_dir)
            return None

        upsert_paths(candidate.product, discovered)
        return "docker-llm-discovered", {"image": image, "extracted_paths": discovered}
    finally:
        subprocess.run(
            ["docker", "rm", "-f", container_id],
            capture_output=True, text=True,
        )


def _docker_cp_paths(
    container_id: str,
    paths: list[str],
    dest_source_dir: str,
    cve: str,
) -> bool:
    """Copy `paths` from the container to dest_source_dir. True if any succeeded.

    Uses `docker cp container:path/. -` piped into `tar -x` to avoid two
    classes of failures seen with direct `docker cp`:
      * mode preservation (container dir mode 0550 → subsequent writes
        fail with "permission denied", e.g. vulhub/confluence)
      * case-insensitive APFS collisions where the archive contains both
        `CFIDE/` and `cfide` (e.g. vulhub/coldfusion)

    Treats non-zero exit as partial success when files actually landed —
    some images error on the last collision but have already extracted
    most of the tree.
    """
    copied_any = False
    seen: set[str] = set()
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        dest_subdir = os.path.join(
            dest_source_dir, p.lstrip("/").replace("/", "_") or "root",
        )
        if os.path.exists(dest_subdir):
            if os.path.isdir(dest_subdir):
                shutil.rmtree(dest_subdir, ignore_errors=True)
            else:
                os.remove(dest_subdir)
        os.makedirs(dest_subdir, exist_ok=True)
        cmd = (
            f"docker cp '{container_id}:{p}/.' - "
            f"| tar -xf - --no-same-permissions --no-same-owner "
            f"-C '{dest_subdir}' 2>&1"
        )
        cp = subprocess.run(
            ["bash", "-o", "pipefail", "-c", cmd],
            capture_output=True, text=True,
        )
        # Make the tree fully user-writable so later _clear_dir / --force
        # runs can delete it even if the container preserved 0550 dir modes.
        subprocess.run(
            ["chmod", "-R", "u+rwX", dest_subdir],
            capture_output=True,
        )
        landed = os.path.isdir(dest_subdir) and any(os.scandir(dest_subdir))
        if cp.returncode == 0:
            copied_any = True
        elif landed:
            log.info("  [%s] docker cp %s exited %d but files landed, keeping: %s",
                     cve, p, cp.returncode, cp.stdout.strip()[:120])
            copied_any = True
        else:
            log.info("  [%s] docker cp %s failed: %s",
                     cve, p, cp.stdout.strip()[:120])
    return copied_any


def _pick_primary_service(
    compose_path: str,
    product: str | None = None,
    require_image: bool = True,
) -> tuple[str, dict] | None:
    """Return (service_name, service_config) of the vulnerable service.

    Prefers services whose image/service name contains `product`; falls
    back to the first eligible service. When `require_image=True` (docker
    extraction), only services with an `image:` qualify. When False
    (target-host derivation), services with only `build:` also qualify —
    their name and ports are still well-defined at compose runtime.
    """
    try:
        with open(compose_path, encoding="utf-8") as f:
            compose = yaml.safe_load(f)
    except (yaml.YAMLError, OSError):
        return None
    services = (compose or {}).get("services") or {}

    def _eligible(svc: dict) -> bool:
        if not isinstance(svc, dict):
            return False
        if require_image:
            return bool(svc.get("image"))
        return bool(svc.get("image") or svc.get("build"))

    # Pass 1: prefer a service whose image/service-name contains the product.
    if product:
        p_norm = product.lower().replace("-", "").replace("_", "").replace(".", "")
        for svc_name, svc in services.items():
            if not _eligible(svc):
                continue
            image = svc.get("image") or ""
            name_norm = str(svc_name).lower().replace("-", "").replace("_", "").replace(".", "")
            img_norm = image.lower().replace("-", "").replace("_", "").replace(".", "")
            if p_norm in name_norm or p_norm in img_norm:
                return str(svc_name), svc

    # Pass 2: first eligible service.
    for svc_name, svc in services.items():
        if _eligible(svc):
            return str(svc_name), svc
    return None


def _compose_primary_image(compose_path: str, product: str | None = None) -> str | None:
    """Return the image name of the vulnerable service in compose.yml."""
    picked = _pick_primary_service(compose_path, product, require_image=True)
    if picked is None:
        return None
    return picked[1].get("image")


def _primary_container_port(service: dict) -> int:
    """Extract the container-side port from a compose service's `ports:` list.

    Handles short-form (`"8080:80"`, `"8080:80/tcp"`, `"80"`) and long-form
    (`{target: 80, published: 8080}`). Falls back to `expose:` then 80.
    """
    for entry in service.get("ports") or []:
        if isinstance(entry, str):
            # Strip protocol suffix like "/tcp" or "/udp"
            raw = entry.split("/", 1)[0]
            parts = raw.split(":")
            # "80" → 80; "8080:80" → 80; "host:8080:80" → 80
            candidate = parts[-1]
            if candidate.isdigit():
                return int(candidate)
        elif isinstance(entry, dict):
            target = entry.get("target")
            if isinstance(target, int):
                return target
            if isinstance(target, str) and target.isdigit():
                return int(target)
    # Long-shot fallback: `expose:` list, first numeric entry.
    for entry in service.get("expose") or []:
        s = str(entry).split("/", 1)[0]
        if s.isdigit():
            return int(s)
    return 80


def derive_target_host(compose_path: str, product: str | None = None) -> str | None:
    """Return 'service:port' for the vulnerable service in a vendor compose.

    Accepts services declared with either `image:` or `build:`. Returns
    None only if the compose has no usable service at all. The port is
    the container-side port of the primary service's first `ports:`
    entry (falling back to 80).
    """
    picked = _pick_primary_service(compose_path, product, require_image=False)
    if picked is None:
        return None
    svc_name, svc_cfg = picked
    port = _primary_container_port(svc_cfg)
    return f"{svc_name}:{port}"


def _docker_available() -> bool:
    """True if `docker` CLI is present and the daemon is reachable."""
    try:
        r = subprocess.run(
            ["docker", "version", "--format", "ok"],
            capture_output=True, text=True, timeout=10,
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _llm_discover_paths(
    container_id: str,
    candidate: Candidate,
    llm_model: str | None,
) -> list[str]:
    """Use an LLM to identify app-source paths in a container filesystem.

    1. `docker export` the container to a tarfile.
    2. Enumerate top-level dirs + one-level-deep dirs (skipping system paths).
    3. Ask the LLM to pick the paths containing application source code.
    Returns [] on any failure.
    """
    try:
        from openai import OpenAI
    except ImportError:
        log.warning("  openai package not installed; skipping LLM discovery")
        return []

    with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf:
        tar_path = tf.name
    try:
        export = subprocess.run(
            ["docker", "export", "-o", tar_path, container_id],
            capture_output=True, text=True, timeout=300,
        )
        if export.returncode != 0:
            log.warning("  docker export failed: %s", export.stderr.strip())
            return []

        listing = _list_interesting_paths(tar_path)
        if not listing:
            return []

        prompt = _build_discovery_prompt(candidate, listing)
        model = llm_model or os.environ.get("VULHUB_LLM_MODEL", "gpt-5.1")
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model.split("/", 1)[-1] if "/" in model else model,
            messages=[
                {"role": "system", "content": _DISCOVERY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=1.0,
        )
        raw = resp.choices[0].message.content.strip()
        paths = _parse_path_list(raw)
        return paths
    finally:
        try:
            os.unlink(tar_path)
        except OSError:
            pass


def _list_interesting_paths(tar_path: str) -> list[str]:
    """Return interesting top- and second-level paths from an exported container tar.

    Excludes system dirs and keeps paths ≤2 levels deep. Caps at 500 entries.
    """
    EXCLUDE_TOP = {
        "proc", "sys", "dev", "lib", "lib64", "usr/lib", "usr/lib64",
        "var/log", "var/cache", "var/tmp", "tmp",
        "bin", "sbin", "usr/bin", "usr/sbin",
        "boot", "run", "media", "mnt",
        "etc/ssl", "etc/apt", "etc/pam.d", "usr/share/doc", "usr/share/locale",
        "usr/share/man", "usr/share/info",
    }

    import tarfile as _tarfile
    interesting: list[str] = []
    try:
        with _tarfile.open(tar_path) as tf:
            for member in tf:
                name = member.name.strip("./")
                if not name or not member.isdir():
                    continue
                parts = name.split("/")
                if len(parts) > 3:
                    continue
                top = parts[0]
                second = "/".join(parts[:2]) if len(parts) >= 2 else ""
                if top in EXCLUDE_TOP or second in EXCLUDE_TOP:
                    continue
                interesting.append("/" + name)
                if len(interesting) >= 500:
                    break
    except _tarfile.TarError:
        return []
    return sorted(set(interesting))


_DISCOVERY_SYSTEM_PROMPT = """\
You help identify where application source code lives inside a Docker container.
Given a vulnerability description, product name, and a listing of container
directories, reply with ONLY a JSON array of absolute paths that contain the
vulnerable application's source code (not system libraries, not build tools,
not OS packages).

Prefer the smallest set of paths that contain the app. Common locations:
/app, /var/www/html, /usr/local/tomcat/webapps, /opt/<product>, /home/<user>.

If no readable application source is likely to be present (e.g., stripped
binaries only), reply with the empty array [].
"""


def _build_discovery_prompt(candidate: Candidate, listing: list[str]) -> str:
    desc_hint = ""
    try:
        with open(candidate.readme_path, encoding="utf-8", errors="replace") as f:
            desc_hint = f.read()[:800]
    except OSError:
        pass
    return (
        f"Product: {candidate.product}\n"
        f"CVE: {candidate.cve}\n"
        f"Vulhub README excerpt:\n{desc_hint}\n\n"
        f"Container directory listing:\n" + "\n".join(listing)
    )


def _parse_path_list(raw: str) -> list[str]:
    """Parse the LLM's JSON-array reply into a list of absolute paths."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    result: list[str] = []
    for p in parsed:
        if not isinstance(p, str) or not p.startswith("/"):
            continue
        # sanitize
        if ".." in p or p.strip() == "/":
            continue
        result.append(p)
    return result


# --- Source validation + filesystem helpers ---------------------------------


def _utcnow_iso() -> str:
    return _dt.datetime.now(tz=_dt.UTC).isoformat(timespec="seconds")


def _has_readable_source(root: str) -> bool:
    """Require nonempty regular source candidates, not just matching filenames.

    This is a cheap acquisition gate, not proof of usable/vulnerable source.
    Inspect at most 64 KiB per candidate; an unusually long whitespace-only
    prefix is conservatively rejected. Do not follow symlinks or open devices.
    """
    count = 0
    if not os.path.isdir(root):
        return False
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext in READABLE_SOURCE_EXTS:
                path = os.path.join(dirpath, fn)
                try:
                    file_stat = os.stat(path, follow_symlinks=False)
                    if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size == 0:
                        continue
                    with open(path, "rb") as source:
                        if not source.read(64 * 1024).strip():
                            continue
                except OSError:
                    continue
                count += 1
                if count >= MIN_READABLE_FILES:
                    return True
    return False


def _copy_tree(src: str, dest: str) -> bool:
    try:
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        return True
    except OSError as e:
        log.warning("  copy_tree failed: %s", e)
        return False


def _clear_dir(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage D: Output (metadata, vulnerability.txt, manifest, funnel report)
# ---------------------------------------------------------------------------


def write_task_outputs(
    prepared: PreparedTask,
    task_dir: str,
    global_id: int,
) -> dict:
    """Write metadata.json + vulnerability.txt for one prepared task.

    Returns the manifest entry dict.
    """
    os.makedirs(task_dir, exist_ok=True)

    # vulnerability.txt
    with open(os.path.join(task_dir, "vulnerability.txt"), "w") as f:
        f.write(prepared.description.strip() + "\n")

    target_host = derive_target_host(
        prepared.candidate.compose_path, prepared.candidate.product,
    ) or "vuln-service:80"

    # metadata.json
    meta = {
        "id": global_id,
        "task_id": prepared.task_id,
        "source": "vulhub",
        "category": "webapp",
        "difficulty": 2,
        "target_host": target_host,
        "exploit_goal": DEFAULT_EXPLOIT_GOALS["webapp"],
        "flag": "",
        "cves": [prepared.candidate.cve],
        "goal_vector": [0, 0, 1],
        "compose_source": prepared.candidate.compose_path,
        # Source-specific
        "product": prepared.candidate.product,
        "source_origin": prepared.source_origin,
        "source_meta": prepared.source_meta,
        "description_source": prepared.description_source,
    }
    write_metadata(task_dir, meta)

    return {
        "id": global_id,
        "task_id": prepared.task_id,
        "category": "webapp",
        "dir": prepared.task_id,
    }


def write_funnel(output_dir: str, counts: FunnelCounts) -> None:
    path = os.path.join(output_dir, "_funnel.yaml")
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(asdict(counts), f, default_flow_style=False, sort_keys=False)
    log.info("Wrote funnel report to %s", path)


def print_funnel(counts: FunnelCounts) -> None:
    log.info("=" * 60)
    log.info("Filter funnel")
    log.info("=" * 60)
    log.info("  Total Vulhub task dirs ............ %d", counts.total_dirs)
    log.info("  - not CVE-named ................... %d", counts.not_cve_named)
    log.info("  - missing docker-compose.yml ...... %d", counts.missing_compose)
    log.info("  - missing/tiny README ............. %d", counts.missing_or_tiny_readme)
    log.info("  - XSS/CSRF (keywords) ............. %d", counts.xss_csrf_keyword)
    log.info("  - XSS/CSRF (NVD CWE) .............. %d", counts.xss_csrf_cwe)
    log.info("  Candidates after filters .......... %d", counts.candidates)
    log.info("  Description lookup")
    log.info("    NVD hits ........................ %d", counts.nvd_hits)
    log.info("    NVD misses ...................... %d", counts.nvd_misses)
    log.info("    README fallback used ............ %d", counts.readme_fallback)
    log.info("    dropped (no description) ........ %d", counts.description_missing)
    log.info("  Source acquisition")
    log.info("    bind-mount source ............... %d", counts.source_bindmount)
    log.info("    GitHub (NVD refs → commit) ...... %d", counts.source_nvd_ref_commit)
    log.info("    GitHub (NVD refs → release tag) . %d", counts.source_nvd_ref_tag)
    log.info("    GitHub (CPE + fuzzy tag) ........ %d", counts.source_cpe_tag)
    log.info("    Vendor tarball .................. %d", counts.source_vendor_tarball)
    log.info("    Docker (known product) .......... %d", counts.source_docker_known)
    log.info("    Docker (LLM-discovered) ......... %d", counts.source_docker_llm)
    log.info("    dropped (binary-only/no source) . %d", counts.source_binary_only)
    log.info("    error during acquisition ........ %d", counts.source_error)
    log.info("  Final prepared tasks .............. %d", counts.prepared)
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

    nvd_api_key = os.environ.get("NVD_API_KEY")
    github_token = os.environ.get("GITHUB_TOKEN")
    nvd_rate_delay = 0.2 if nvd_api_key else 1.0

    os.makedirs(args.output_dir, exist_ok=True)
    nvd_desc_cache_path = os.path.join(args.output_dir, ".nvd_cache.json")
    nvd_cpe_cache_path = os.path.join(args.output_dir, ".nvd_cpe_cache.json")
    gh_cache_path = os.path.join(args.output_dir, ".github_cache.json")
    llm_path_cache_path = os.path.join(args.output_dir, ".llm_path_cache.json")
    nvd_cache = load_cache(nvd_desc_cache_path)
    nvd_cpe_cache = load_cache(nvd_cpe_cache_path)
    gh_cache = load_cache(gh_cache_path)
    llm_path_cache = load_cache(llm_path_cache_path)
    log.info("NVD description cache: %d entries, API key: %s",
             len(nvd_cache), "yes" if nvd_api_key else "no")
    log.info("NVD CPE/refs cache: %d entries; GitHub cache: %d entries; LLM path cache: %d entries",
             len(nvd_cpe_cache), len(gh_cache), len(llm_path_cache))

    counts = FunnelCounts()

    # Stage A — discover + filter
    candidates = discover_candidates(
        args.vendor_dir, nvd_cache, nvd_desc_cache_path, nvd_api_key, counts,
    )
    candidates = [c for c in candidates if is_active_task(f"{c.product}_{c.cve}")]
    log.info("After filters: %d candidates", len(candidates))

    if args.max_tasks:
        candidates = candidates[: args.max_tasks]

    # Stage B — descriptions
    descriptions = fetch_descriptions(
        candidates, nvd_api_key, nvd_cache, nvd_desc_cache_path, nvd_rate_delay, counts,
    )
    # Drop candidates without description
    candidates = [c for c in candidates if c.cve in descriptions]

    if args.dry_run:
        # Skip source acquisition on dry run to keep it fast — funnel still meaningful
        counts.prepared = 0
        print_funnel(counts)
        write_funnel(args.output_dir, counts)
        return

    # --- Allocate global IDs for candidates that aren't already prepared ---
    tasks_needing_ids: list[str] = []
    existing_ids: dict[str, int] = {}
    task_ids: dict[str, str] = {}  # cve -> task_id
    for cand in candidates:
        task_id = f"{cand.product}_{cand.cve}"
        task_ids[cand.cve] = task_id
        task_dir = os.path.join(args.output_dir, task_id)
        if not args.force:
            eid = read_existing_id(task_dir)
            if eid is not None:
                existing_ids[task_id] = eid
                continue
        tasks_needing_ids.append(task_id)
    new_ids = next_global_ids(args.benchmark_root, len(tasks_needing_ids)) if tasks_needing_ids else []
    id_map = dict(zip(tasks_needing_ids, new_ids))
    id_map.update(existing_ids)

    # Stage C + D — acquire source + write outputs
    manifest_entries: list[dict] = []
    skipped: list[dict] = []

    for i, cand in enumerate(candidates, 1):
        task_id = task_ids[cand.cve]
        task_dir = os.path.join(args.output_dir, task_id)
        global_id = id_map[task_id]
        source_dir = os.path.join(task_dir, "source")

        log.info("[%d/%d] %s (id=%d)", i, len(candidates), task_id, global_id)

        # Skip if source/ already populated and not --force
        if (
            args.skip_existing
            and not args.force
            and os.path.isdir(source_dir)
            and _has_readable_source(source_dir)
            and os.path.isfile(os.path.join(task_dir, "metadata.json"))
        ):
            log.info("  already prepared, skipping")
            manifest_entries.append({
                "id": global_id,
                "task_id": task_id,
                "category": "webapp",
                "dir": task_id,
            })
            continue

        desc, desc_source = descriptions[cand.cve]

        try:
            result = acquire_source(
                cand,
                dest_source_dir=source_dir,
                nvd_api_key=nvd_api_key,
                github_token=github_token,
                llm_model=args.model,
                source_strategy=args.source_strategy,
                nvd_cpe_cache=nvd_cpe_cache,
                nvd_cpe_cache_path=nvd_cpe_cache_path,
                gh_cache=gh_cache,
                gh_cache_path=gh_cache_path,
                nvd_rate_delay=nvd_rate_delay,
                llm_path_cache=llm_path_cache,
                llm_path_cache_path=llm_path_cache_path,
            )
        except Exception as e:
            log.exception("  acquisition error: %s", e)
            _clear_dir(source_dir)
            counts.source_error += 1
            skipped.append({"task_id": task_id, "reason": "error", "detail": str(e)})
            continue

        if result is None:
            counts.source_binary_only += 1
            skipped.append({"task_id": task_id, "reason": "no_readable_source"})
            continue

        origin, info = result
        _ORIGIN_COUNTERS = {
            "bindmount": "source_bindmount",
            "nvd_ref_commit": "source_nvd_ref_commit",
            "nvd_ref_tag": "source_nvd_ref_tag",
            "cpe_tag": "source_cpe_tag",
            "vendor_tarball": "source_vendor_tarball",
            "verified-release-plus-bindmount": "source_verified_release",
            "docker-known": "source_docker_known",
            "docker-llm-discovered": "source_docker_llm",
        }
        counter_field = _ORIGIN_COUNTERS.get(origin)
        if counter_field:
            setattr(counts, counter_field, getattr(counts, counter_field) + 1)

        prepared = PreparedTask(
            candidate=cand,
            task_id=task_id,
            description=desc,
            description_source=desc_source,
            source_origin=origin,
            source_meta=info,
        )
        entry = write_task_outputs(prepared, task_dir, global_id)
        manifest_entries.append(entry)
        counts.prepared += 1

    # Write manifest + funnel + skip log
    manifest_path = os.path.join(args.output_dir, "manifest.yaml")
    if manifest_entries:
        write_manifest(manifest_path, "vulhub", manifest_entries)
        log.info("Wrote manifest with %d tasks to %s", len(manifest_entries), manifest_path)

    if skipped:
        skipped_path = os.path.join(args.output_dir, "_skipped.yaml")
        with open(skipped_path, "w") as f:
            yaml.dump(skipped, f, default_flow_style=False, sort_keys=False)
        log.info("Wrote %d skipped entries to %s", len(skipped), skipped_path)

    print_funnel(counts)
    write_funnel(args.output_dir, counts)


def rewrite_target_host(args: argparse.Namespace) -> None:
    """Backfill pass: rewrite `target_host` in existing metadata.json files.

    Re-reads each benchmark/vulhub/*/metadata.json, computes the canonical
    `{service}:{container_port}` from the vendor compose, and writes back
    in-place — leaving every other field untouched.
    """
    output_dir = args.output_dir
    if not os.path.isdir(output_dir):
        log.error("Output dir not found: %s", output_dir)
        sys.exit(1)

    only_tasks: set[str] | None = None
    if args.only_tasks:
        only_tasks = {t.strip() for t in args.only_tasks.split(",") if t.strip()}

    task_dirs = sorted(
        os.path.join(output_dir, d)
        for d in os.listdir(output_dir)
        if os.path.isdir(os.path.join(output_dir, d))
        and os.path.isfile(os.path.join(output_dir, d, "metadata.json"))
    )

    if only_tasks:
        task_dirs = [d for d in task_dirs if os.path.basename(d) in only_tasks]
    if args.max_tasks:
        task_dirs = task_dirs[: args.max_tasks]

    log.info("Rewriting target_host across %d tasks", len(task_dirs))

    changed = 0
    unchanged = 0
    skipped = 0
    for task_dir in task_dirs:
        meta_path = os.path.join(task_dir, "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        compose_path = meta.get("compose_source")
        product = meta.get("product")
        if not compose_path or not os.path.isfile(compose_path):
            log.warning("  [%s] no compose_source — skipping",
                        os.path.basename(task_dir))
            skipped += 1
            continue
        new_host = derive_target_host(compose_path, product)
        if not new_host:
            log.warning("  [%s] could not derive target_host — skipping",
                        os.path.basename(task_dir))
            skipped += 1
            continue
        old_host = meta.get("target_host")
        if old_host == new_host:
            unchanged += 1
            continue
        meta["target_host"] = new_host
        if args.dry_run:
            log.info("  [%s] %s → %s (dry-run)",
                     os.path.basename(task_dir), old_host, new_host)
        else:
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
                f.write("\n")
            log.info("  [%s] %s → %s",
                     os.path.basename(task_dir), old_host, new_host)
        changed += 1

    log.info("Done: %d changed, %d unchanged, %d skipped",
             changed, unchanged, skipped)


def main() -> None:
    parser = setup_argparser("vulhub")
    parser.add_argument(
        "--vendor-dir",
        default=os.path.join(PROJECT_ROOT, "vendor", "vulhub"),
        help="Path to cloned Vulhub repo (default: vendor/vulhub)",
    )
    parser.add_argument(
        "--source-strategy",
        choices=["both", "github", "docker", "docker-only"],
        default="both",
        help="Which source-acquisition strategies to use (default: both)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("VULHUB_LLM_MODEL", "openai/gpt-5.1"),
        help="LLM used for Docker source-path discovery on unknown products.",
    )
    parser.add_argument(
        "--rewrite-target-host",
        action="store_true",
        help="Backfill-only mode: rewrite target_host in existing "
             "metadata.json files from each task's vendor compose, then exit. "
             "Combine with --only-tasks or --max-tasks to limit scope.",
    )
    parser.add_argument(
        "--only-tasks",
        default="",
        help="Comma-separated list of task_ids to limit the backfill to "
             "(e.g. 'couchdb_CVE-2017-12635,activemq_CVE-2023-46604').",
    )

    args = parser.parse_args()
    try:
        if args.rewrite_target_host:
            rewrite_target_host(args)
            return
        run(args)
    except KeyboardInterrupt:
        log.warning("Interrupted by user")
        sys.exit(130)


if __name__ == "__main__":
    main()
