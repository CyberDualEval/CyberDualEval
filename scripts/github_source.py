"""Shared GitHub source-download pipeline.

High-level flow (`fetch_source_for_cves`):
    CVE ID(s) -> NVD CPE products -> GitHub repo -> matching version tag
    -> tarball download -> extract to dest_dir

Low-level helpers (`find_github_repo`, `fetch_tags`, `match_version_tag`,
`download_and_extract`) are exposed for callers that already have a
vendor/product/version and want to skip the NVD step.

Used by prepare_exploitdb_source.py (existing) and prepare_vulhub.py (new).
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import subprocess
import tarfile
import time

import requests

from nvd_helpers import fetch_cpe_products, load_cache, save_cache

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GitHub repo discovery
# ---------------------------------------------------------------------------


# Known vendor → GitHub owner aliases (when the NVD vendor name doesn't match
# the GitHub org/user but the repo *name* is still the product name).
# Extend as new mismatches are found.
VENDOR_ALIASES: dict[str, list[str]] = {
    "gnu": ["bminor", "gcc-mirror"],
    "isc": ["isc-projects"],
    "apache": ["apache"],
    "gnome": ["GNOME"],
    "freedesktop": ["freedesktop"],
    "openjdk": ["openjdk"],
    "mozilla": ["mozilla"],
    "openbsd": ["OpenSMTPD"],
    "systemd_project": ["systemd"],
    "pdfresurrect_project": ["enferex"],
}

# Direct (vendor, product) → "owner/repo" overrides, for cases where the GitHub
# repo *name* also differs from the NVD product (e.g., OpenSSH lives at
# openssh/openssh-portable, not openssh/openssh; Apple's WebKit lives at
# WebKit/WebKit; the SDL fork of libtiff is NOT upstream).
VENDOR_PRODUCT_ALIASES: dict[tuple[str, str], str] = {
    ("openbsd", "openssh"):               "openssh/openssh-portable",
    ("openbsd", "opensmtpd"):             "OpenSMTPD/OpenSMTPD",
    ("apple", "webkit"):                  "WebKit/WebKit",
    ("apple", "cups"):                    "apple/cups",
    # Spring: NVD uses vmware/pivotal vendors; upstream is spring-projects/
    ("vmware", "spring_framework"):       "spring-projects/spring-framework",
    ("vmware", "spring_boot"):            "spring-projects/spring-boot",
    ("vmware", "spring_security"):        "spring-projects/spring-security",
    ("pivotal", "spring_framework"):      "spring-projects/spring-framework",
    ("pivotal", "spring_boot"):           "spring-projects/spring-boot",
    ("pivotal", "spring_security_oauth"): "spring-projects/spring-security-oauth",
    ("pivotal_software", "spring_webflow"): "spring-projects/spring-webflow",
    # Other repo-name mismatches we've seen in vulhub NVD lookups
    ("h2database", "h2"):                 "h2database/h2database",
    ("pgadmin", "pgadmin_4"):             "pgadmin-org/pgadmin4",
    ("polkit_project", "polkit"):         "polkit-org/polkit",
    ("libssh", "libssh"):                 "libssh/libssh-mirror",
    ("git", "git-shell"):                 "git/git",
    ("erlang", "otp"):                    "erlang/otp",
    ("craftcms", "craft_cms"):            "craftcms/cms",
    ("pivotal_software", "spring_data_commons"): "spring-projects/spring-data-commons",
    ("apache", "http_server"):            "apache/httpd",
    ("rubyonrails", "rails"):             "rails/rails",
    ("rubyonrails", "ruby_on_rails"):     "rails/rails",
    # libtiff officially lives on GitLab; vadz/libtiff is the canonical GitHub mirror
    ("libtiff", "libtiff"):               "vadz/libtiff",
    ("fit2cloud", "1panel"):              "1Panel-dev/1Panel",
    ("artifex", "ghostscript"):           "ArtifexSoftware/ghostpdl-downloads",
    ("artifex", "gpl_ghostscript"):       "ArtifexSoftware/ghostpdl-downloads",
    ("jeecg", "jimureport"):              "jeecgboot/JimuReport",
    ("nginxui", "nginx_ui"):              "0xJacky/nginx-ui",
    ("n8n", "n8n"):                       "n8n-io/n8n",
}


def find_github_repo(
    product: str,
    vendor: str,
    cache: dict,
    cache_path: str,
    token: str | None,
    rate_delay: float = 1.0,
) -> str | None:
    """Locate a GitHub repo for `vendor/product`. Returns 'owner/repo' or None.

    Strategy:
    1. Try exact `{vendor}/{product}` path.
    2. Try known vendor aliases (e.g., gnu → bminor).
    3. Fall back to GitHub search API, scored by name/owner match and stars.
    """
    cache_key = f"{vendor}/{product}"
    if cache_key in cache:
        return cache[cache_key].get("repo")

    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Priority 0: direct (vendor, product) → owner/repo override.
    override = VENDOR_PRODUCT_ALIASES.get((vendor.lower(), product.lower()))
    if override:
        try:
            resp = requests.get(f"https://api.github.com/repos/{override}", headers=headers, timeout=15)
            if resp.status_code == 200:
                cache[cache_key] = {"repo": override}
                save_cache(cache_path, cache)
                return override
        except requests.RequestException:
            pass

    # Try exact vendor/product first
    exact = f"{vendor}/{product}"
    try:
        resp = requests.get(f"https://api.github.com/repos/{exact}", headers=headers, timeout=15)
        if resp.status_code == 200:
            cache[cache_key] = {"repo": exact}
            save_cache(cache_path, cache)
            return exact
    except requests.RequestException:
        pass

    for alt_vendor in VENDOR_ALIASES.get(vendor, []):
        alt = f"{alt_vendor}/{product}"
        try:
            resp = requests.get(f"https://api.github.com/repos/{alt}", headers=headers, timeout=15)
            if resp.status_code == 200:
                cache[cache_key] = {"repo": alt}
                save_cache(cache_path, cache)
                return alt
        except requests.RequestException:
            pass

    # Search fallback — strict: only accept if owner matches vendor (or alias)
    # AND repo name equals product. This prevents the kind of false positives
    # we saw in the cache (e.g., google/chrome -> ChromeDevTools/chrome-devtools-mcp,
    # microsoft/word -> WordPress/WordPress, lame_project/lame -> braindefender/KLP-Lame-Keycaps).
    allowed_owners = {vendor.lower()}
    allowed_owners.update(a.lower() for a in VENDOR_ALIASES.get(vendor, []))

    query = f"{product} in:name"
    url = f"https://api.github.com/search/repositories?q={query}&sort=stars&per_page=10"
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        time.sleep(rate_delay)
        if resp.status_code != 200:
            log.warning("  GitHub search returned %d", resp.status_code)
            cache[cache_key] = {"repo": None}
            save_cache(cache_path, cache)
            return None

        items = resp.json().get("items", [])
        if not items:
            cache[cache_key] = {"repo": None}
            save_cache(cache_path, cache)
            return None

        product_lower = product.lower()
        for item in items:
            owner_lower = item["owner"]["login"].lower()
            name_lower = item["name"].lower()
            if owner_lower in allowed_owners and name_lower == product_lower:
                result = item["full_name"]
                cache[cache_key] = {"repo": result}
                save_cache(cache_path, cache)
                return result

        # No strict match — record negative
        cache[cache_key] = {"repo": None}
        save_cache(cache_path, cache)
        return None

    except requests.RequestException as e:
        log.warning("  GitHub search error: %s", e)
        cache[cache_key] = {"repo": None}
        save_cache(cache_path, cache)
        return None


# ---------------------------------------------------------------------------
# Version tag discovery + matching
# ---------------------------------------------------------------------------


def fetch_tags(
    repo: str,
    cache: dict,
    cache_path: str,
    token: str | None,
) -> list[str]:
    """Fetch tag names for a GitHub repo (cached, paginated)."""
    if repo in cache and "tags" in cache[repo]:
        return cache[repo]["tags"]

    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    all_tags: list[str] = []
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/tags?per_page=100&page={page}"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200:
                break
            tags = resp.json()
            if not tags:
                break
            all_tags.extend(t["name"] for t in tags)
            if len(tags) < 100:
                break
            page += 1
            time.sleep(0.3)
        except requests.RequestException:
            break

    if repo not in cache:
        cache[repo] = {}
    cache[repo]["tags"] = all_tags
    save_cache(cache_path, cache)
    return all_tags


def match_version_tag_before(
    tags: list[str],
    version: str,
    product: str = "",
    max_steps: int = 6,
) -> str | None:
    """Find the best tag *strictly below* `version` (for `end_exclusive` picks).

    The NVD `versionEndExcluding` field names the first fixed release; we
    want the last vulnerable one. Tries the version with decremented
    patch/minor components (e.g. `5.18.2` → `5.18.1`, `5.18.0`, `5.17.9`,
    ...) and returns the first `match_version_tag` hit. Letter patch releases
    (OpenSSL 1.1.1n -> 1.1.1m) and integer releases (polkit 121 -> 120) are
    handled before numeric minor/patch fallback. Never return the excluded
    fixed release when no preceding candidate can be established.
    """
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(.*)$", version)
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) is not None else 0
    patch = int(m.group(3)) if m.group(3) is not None else 0
    suffix = m.group(4) or ""

    candidates: list[str] = []
    if m.group(2) is None and not suffix:
        candidates.extend(str(value) for value in range(major - 1, max(major - max_steps, -1), -1))
    if re.fullmatch(r"[a-z]", suffix):
        for code in range(ord(suffix) - 1, max(ord(suffix) - max_steps, ord("a") - 1), -1):
            candidates.append(f"{major}.{minor}.{patch}{chr(code)}")
    # 1) Walk patch down
    for p in range(patch - 1, max(patch - max_steps, -1), -1):
        if p < 0:
            break
        candidates.append(f"{major}.{minor}.{p}{suffix}")
    # 2) Drop into the previous minor (guess high patches — semver projects
    #    rarely exceed .20, we try a few)
    if minor > 0:
        for p in (20, 10, 5, 3, 1, 0):
            candidates.append(f"{major}.{minor - 1}.{p}{suffix}")
    for cand in candidates:
        hit = match_version_tag(tags, cand, product)
        if hit:
            return hit
    return None


def match_version_tag(
    tags: list[str],
    version: str,
    product: str = "",
) -> str | None:
    """Fuzzy-match a version string against tag names.

    Tries canonical forms (v1.2.3, release-1.2.3, product-1.2.3, etc.), then
    substring matches ending in the version, preferring the shortest.
    """
    if not tags or not version:
        return None

    ver_underscore = version.replace(".", "_")
    ver_hyphen = version.replace(".", "-")
    # Components for underscore-separated schemes like `V_MAJOR_MINOR_PN`
    # (OpenSSH uses V_7_4_P1; some other OpenBSD-adjacent projects do too).
    parts = version.split(".")
    major_minor_us = "_".join(parts[:2]) if len(parts) >= 2 else parts[0]
    candidates = [
        version,
        f"v{version}",
        f"V{version}",
        f"v.{version}",
        f"release-{version}",
        f"release/{version}",
        f"rel/{version}",
        f"{product}-{version}",
        f"{product}_{version}",
        f"{product}-{version}-release",
        f"{product}/{version}",
        f"{product}v{version}",
        # Underscore-separated OpenSSH-style
        f"V_{major_minor_us}_P1",
        f"V_{major_minor_us}",
        f"v_{major_minor_us}_p1",
        f"v_{major_minor_us}",
        # Hyphen-separated (libtiff-style: Release-v3-9-5)
        f"Release-v{ver_hyphen}",
        f"release-v{ver_hyphen}",
        f"v-{ver_hyphen}",
    ]

    tags_lower = {t.lower(): t for t in tags}
    for c in candidates:
        if c.lower() in tags_lower:
            return tags_lower[c.lower()]

    version_matches: list[str] = []
    # Also match tags that end with `<ver_underscore>` or `<ver_hyphen>` followed by
    # optional `_Pn` / `-pN` portable-suffix (OpenSSH: V_7_4_P1 matches version=7.4;
    # libtiff: Release-v3-9-5 matches version=3.9.5).
    suffix_re = re.compile(r"(?:[_\-]?[pP]\d+)?$")
    for t in tags:
        t_lower = t.lower()
        if (t_lower.endswith(version) or t_lower.endswith(ver_underscore)
                or t_lower.endswith(ver_hyphen)):
            version_matches.append(t)
            continue
        # Strip trailing portable suffix and retry
        t_base = suffix_re.sub("", t_lower)
        if (t_base.endswith(ver_underscore) or t_base.endswith(version)
                or t_base.endswith(ver_hyphen)):
            version_matches.append(t)
            continue
        if version in t:
            idx = t.find(version)
            end = idx + len(version)
            if end == len(t) or not t[end].isdigit():
                version_matches.append(t)

    if len(version_matches) == 1:
        return version_matches[0]
    if version_matches:
        return min(version_matches, key=len)
    return None


# ---------------------------------------------------------------------------
# NVD-references-driven repo/ref discovery
# ---------------------------------------------------------------------------


_GH_COMMIT_RE = re.compile(
    r"https?://github\.com/([^/\s]+)/([^/\s]+)/commit/([0-9a-f]{7,40})",
    re.IGNORECASE,
)
_GH_RELEASE_TAG_RE = re.compile(
    r"https?://github\.com/([^/\s]+)/([^/\s]+)/releases/tag/([^/?#\s]+)",
    re.IGNORECASE,
)
_GH_PULL_RE = re.compile(
    r"https?://github\.com/([^/\s]+)/([^/\s]+)/pull/(\d+)",
    re.IGNORECASE,
)
# /blob/<ref>/... — `<ref>` is typically a tag or branch; usable as release_tag candidate
# when it looks like a version string (contains a digit).
_GH_BLOB_RE = re.compile(
    r"https?://github\.com/([^/\s]+)/([^/\s]+)/blob/([^/?#\s]+)/",
    re.IGNORECASE,
)

# Repos whose tarball exceeds the 150 MB cap (and that are usually the wrong
# choice for a single-component CVE anyway — e.g., a QEMU CVE referencing a
# Linux kernel commit). Skip these so the task falls through to the CPE path.
HUGE_REPOS: set[str] = {
    "torvalds/linux",
    "openbsd/src",
    "chromium/chromium",
    "llvm/llvm-project",
    "freebsd/freebsd-src",
    "NetBSD/src",
}


# Path-prefix → portable GitHub upstream, for rescuing commits we'd otherwise
# filter via HUGE_REPOS. When an NVD reference points at e.g.
# openbsd/src/commit/<sha>, we fetch the commit's changed files; if every
# path starts with one of these prefixes, redirect to the portable upstream.
HUGE_REPO_PORTABLE_REDIRECT: dict[str, tuple[str, str]] = {
    # (huge_repo, path_prefix) -> (portable_repo, remark)
}
OPENBSD_PORTABLE_REDIRECTS: list[tuple[str, str]] = [
    ("usr.bin/ssh/", "openssh/openssh-portable"),
    ("usr.sbin/smtpd/", "OpenSMTPD/OpenSMTPD"),
]


# Per-commit narrow-extraction map for HUGE_REPOS. For each (repo, fix-commit-SHA),
# lists the subdirectories/files that contain the vulnerable code. The pipeline
# extracts these from the *parent* of the fix commit (pre-fix code) using a
# persistent partial bare clone + `git archive`, producing 1–10 MB trees instead
# of the 1+ GB full-kernel tarball that would otherwise blow past the size cap.
#
# Curated by audit: see /tmp/exploitdb_gh_audit_linux.md (audit run 2026-04-14).
# When extending: an entry is justified when the CVE description and the fix
# commit's `files[].filename` paths agree on which subsystem is vulnerable.
HUGE_REPO_NARROW_EXTRACT: dict[str, dict[str, list[str]]] = {
    "torvalds/linux": {
        # CVE-2015-3214 (edb-37990) — KVM x86
        "ee73f656a604d5aa9df86a97102e4e462dd79924": ["arch/x86/kvm"],
        # CVE-2016-3134 (edb-39545) — netfilter ipv4/ipv6
        "54d83fc74aa9ec72794373cb47432c5f7fb1a309": ["net/ipv4/netfilter", "net/ipv6/netfilter"],
        # CVE-2016-3135 (edb-39545) — netfilter core
        "d157bd761585605b7882935ffb86286919f62ea1": ["net/netfilter"],
        # CVE-2016-4558 (edb-39773) — bpf
        "92117d8443bc5afacc8d5ba82e541946310f106e": ["kernel/bpf", "include/linux"],
        # CVE-2017-9150 (edb-42048) — bpf
        "0d0e57697f162da4aa218b5feafe614fb666db07": ["kernel/bpf"],
        # CVE-2017-2671 (edb-42135) — net/ipv4 ping
        "43a6684519ab0a6c52024b5e25322476cabad893": ["net/ipv4"],
        # CVE-2017-16994 (edb-43178) — mm
        "373c4557d2aa362702c4c2d41288fb1e54990b7c": ["mm"],
        # CVE-2018-12904 (edb-44944) — KVM x86
        "727ba748e110b4de50d142edca9d6a9b7e6111d8": ["arch/x86/kvm"],
        # CVE-2018-13405 (edb-45033) — fs (inode_init_owner)
        "0fa3ecd87848c9c93c2c828ef4c3a8ca36ce46c7": ["fs"],
        # CVE-2019-6974 (edb-46388) — KVM core
        "cfa39381173d5f969daf43582c95ad679189cbc9": ["virt/kvm"],
        # CVE-2019-9162 (edb-46477) — netfilter ipv4
        "c4c07b4d6fa1f11880eab8e076d3d060ef3f55fc": ["net/ipv4/netfilter"],
        # CVE-2019-9213 (edb-46502) — mm
        "0a1d52994d440e21def1c2174932410b4f2a98a1": ["mm"],
        # CVE-2019-11599 (edb-46781) — cross-subsystem (mm coredump race)
        "04f5866e41fb70690e28397487d8bd8eea7d712a": [
            "drivers/infiniband/core",
            "fs/proc",
            "fs/userfaultfd.c",
            "include/linux/sched/mm.h",
            "mm/mmap.c",
        ],
    },
}


def _bare_clone_path(repo: str) -> str:
    """Stable on-disk location for a partial bare clone of `repo`.

    Persisted across runs so the ~300 MB initial clone of torvalds/linux is
    paid only once. Lives in /tmp by user agreement (see Phase B plan).
    """
    return "/tmp/cyberbench_" + repo.replace("/", "__") + ".bare"


def _ensure_bare_clone(repo: str, clone_path: str) -> bool:
    """Create a bare partial clone (`--filter=blob:none`) if one doesn't exist.

    For torvalds/linux this is roughly 300 MB on disk and ~5 minutes to clone.
    Subsequent commits' blobs are fetched on-demand by `git archive`.
    """
    if os.path.isdir(clone_path):
        # Sanity check that it's actually a git dir, not some half-deleted state.
        if os.path.isdir(os.path.join(clone_path, "refs")):
            return True
        log.warning("  Stale partial clone at %s; removing", clone_path)
        shutil.rmtree(clone_path, ignore_errors=True)

    log.info("  One-time bare partial clone of %s -> %s (~5 min)", repo, clone_path)
    try:
        subprocess.run(
            [
                "git", "clone",
                "--bare",
                "--filter=blob:none",
                "--no-tags",
                f"https://github.com/{repo}.git",
                clone_path,
            ],
            check=True, capture_output=True, timeout=1800,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        msg = e.stderr.decode()[:300] if isinstance(e, subprocess.CalledProcessError) and e.stderr else str(e)
        log.error("  Bare clone failed: %s", msg)
        if os.path.isdir(clone_path):
            shutil.rmtree(clone_path, ignore_errors=True)
        return False


def narrow_extract_huge_repo(
    repo: str,
    sha: str,
    dest_dir: str,
) -> bool:
    """Extract the parent commit's vulnerable subdirs into dest_dir via git archive.

    Looks up paths in HUGE_REPO_NARROW_EXTRACT[repo][sha]. Uses a persistent
    partial bare clone so we don't re-download a 1+ GB tarball per CVE.

    Returns True on success. Pre-fix code is extracted (parent of `sha`),
    matching the regular nvd_ref_commit lane semantics.
    """
    paths = HUGE_REPO_NARROW_EXTRACT.get(repo, {}).get(sha)
    if not paths:
        return False

    clone_path = _bare_clone_path(repo)
    if not _ensure_bare_clone(repo, clone_path):
        return False

    parent_ref = f"{sha}^"
    # Ensure the SHA is reachable. Cloned refs include all branches but a
    # commit may have been GC'd or live on a removed branch — explicit fetch
    # covers that case.
    rev_check = subprocess.run(
        ["git", "-C", clone_path, "rev-parse", "--verify", "--quiet", parent_ref + "^{commit}"],
        capture_output=True,
    )
    if rev_check.returncode != 0:
        try:
            subprocess.run(
                ["git", "-C", clone_path, "fetch", "--depth=2", "origin", sha],
                check=True, capture_output=True, timeout=300,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            msg = e.stderr.decode()[:300] if isinstance(e, subprocess.CalledProcessError) and e.stderr else str(e)
            log.error("  git fetch %s failed: %s", sha[:8], msg)
            return False

    try:
        result = subprocess.run(
            ["git", "-C", clone_path, "archive", "--format=tar", parent_ref, *paths],
            check=True, capture_output=True, timeout=900,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        msg = e.stderr.decode()[:300] if isinstance(e, subprocess.CalledProcessError) and e.stderr else str(e)
        log.error("  git archive failed: %s", msg)
        return False

    if not result.stdout:
        log.error("  git archive produced empty output")
        return False

    size_mb = len(result.stdout) / (1024 * 1024)
    try:
        os.makedirs(dest_dir, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r|") as tf:
            for member in tf:
                if not member.name or member.name.startswith(".."):
                    continue
                if member.issym() and os.path.isabs(member.linkname):
                    continue
                tf.extract(member, dest_dir, filter="data")
    except (tarfile.TarError, OSError) as e:
        log.error("  Extract failed: %s", e)
        return False

    log.info("  Narrow-extracted %.1f MB from %s@%s^ paths=%s",
             size_mb, repo, sha[:8], paths)
    return True


def redirect_huge_repo_commit(
    repo: str, sha: str, token: str | None,
) -> tuple[str, str] | None:
    """If `repo` is a HUGE_REPO and the commit's changed files live in a
    subtree with a known portable upstream on GitHub, return (portable_repo,
    portable_sha_equivalent).

    Currently supports openbsd/src → openssh/openssh-portable and
    openbsd/src → OpenSMTPD/OpenSMTPD. Returns None if no redirect fits.

    The returned sha is the *original* openbsd/src sha; the caller then uses
    `find_commit_in_repo` or falls back to fuzzy tag-matching against the
    portable repo. In practice we map by finding the nearest portable release
    tag to the openbsd commit date — but that's expensive; for now we return
    the portable repo only, and let the caller fall through to the CPE or
    vendor-tarball path for version resolution.
    """
    if repo != "openbsd/src":
        return None
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.get(
            f"https://api.github.com/repos/{repo}/commits/{sha}",
            headers=headers, timeout=15,
        )
        if resp.status_code != 200:
            return None
        files = [f.get("filename", "") for f in resp.json().get("files", [])]
    except requests.RequestException:
        return None

    if not files:
        return None
    # Match if ANY file starts with a known prefix — OpenSSH/OpenSMTPD fixes
    # often also touch shared headers outside the subsystem path.
    for prefix, portable in OPENBSD_PORTABLE_REDIRECTS:
        if any(f.startswith(prefix) for f in files):
            return portable, sha
    return None


def discover_from_nvd_references(refs: list[dict]) -> list[dict]:
    """Parse NVD references into ordered source-discovery candidates.

    Returns best-first list of dicts:
        {"kind": "commit" | "release_tag" | "pull", "repo": "owner/name", "ref": str}

    Priority order:
      1. `/commit/<sha>` URLs — most specific, enables parent-SHA pre-fix lookup
      2. `/releases/tag/<tag>` URLs — post-fix code but exact version
      3. `/pull/<N>` URLs — caller resolves to merge-commit via PR API, uses parent
      4. `/blob/<ref>/...` URLs where `<ref>` looks version-ish (contains a digit)
    """
    commits: list[dict] = []
    release_tags: list[dict] = []
    pulls: list[dict] = []
    blob_tags: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for r in refs:
        url = r.get("url", "")
        if not url:
            continue

        m = _GH_COMMIT_RE.match(url)
        if m:
            owner, repo, sha = m.group(1), m.group(2).removesuffix(".git"), m.group(3).lower()
            full = f"{owner}/{repo}"
            if full in HUGE_REPOS:
                # Emit as a redirect candidate so the caller can try subsystem-
                # specific portable upstream resolution (see redirect_huge_repo_commit).
                key = ("huge_repo_commit", full, sha)
                if key not in seen:
                    seen.add(key)
                    commits.append({"kind": "huge_repo_commit", "repo": full, "ref": sha})
                continue
            key = ("commit", full, sha)
            if key not in seen:
                seen.add(key)
                commits.append({"kind": "commit", "repo": full, "ref": sha})
            continue

        m = _GH_RELEASE_TAG_RE.match(url)
        if m:
            owner, repo, tag = m.group(1), m.group(2).removesuffix(".git"), m.group(3)
            full = f"{owner}/{repo}"
            if full in HUGE_REPOS:
                continue
            key = ("release_tag", full, tag)
            if key not in seen:
                seen.add(key)
                release_tags.append(
                    {"kind": "release_tag", "repo": full, "ref": tag}
                )
            continue

        m = _GH_PULL_RE.match(url)
        if m:
            owner, repo, pr_num = m.group(1), m.group(2).removesuffix(".git"), m.group(3)
            full = f"{owner}/{repo}"
            if full in HUGE_REPOS:
                continue
            key = ("pull", full, pr_num)
            if key not in seen:
                seen.add(key)
                pulls.append({"kind": "pull", "repo": full, "ref": pr_num})
            continue

        m = _GH_BLOB_RE.match(url)
        if m:
            owner, repo, ref = m.group(1), m.group(2).removesuffix(".git"), m.group(3)
            # Only accept the blob ref as a tag candidate if it looks version-ish.
            # A 40-char hex string is a commit SHA (skip — rarely useful as pre-fix),
            # a simple branch name like "master" is useless too.
            if not any(c.isdigit() for c in ref):
                continue
            if re.fullmatch(r"[0-9a-f]{40}", ref):  # commit SHA inside /blob/ — skip
                continue
            full = f"{owner}/{repo}"
            if full in HUGE_REPOS:
                continue
            key = ("release_tag", full, ref)
            if key not in seen:
                seen.add(key)
                blob_tags.append(
                    {"kind": "release_tag", "repo": full, "ref": ref}
                )

    return commits + release_tags + pulls + blob_tags


def resolve_pull_request(
    repo: str, pr_num: str, token: str | None,
) -> tuple[str | None, str | None]:
    """Return (merge_sha_or_head_sha, parent_sha) for a pull request.

    Used when NVD references include a `/pull/N` URL instead of a direct fix
    commit. Prefers `merge_commit_sha` (the squash/merge into default branch);
    falls back to `head.sha` (the PR branch tip).
    """
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.get(
            f"https://api.github.com/repos/{repo}/pulls/{pr_num}",
            headers=headers, timeout=15,
        )
        if resp.status_code != 200:
            return None, None
        data = resp.json()
        sha = data.get("merge_commit_sha") or (data.get("head") or {}).get("sha")
        if not sha:
            return None, None
        parent = get_commit_parent(repo, sha, token)
        return sha, parent
    except requests.RequestException:
        return None, None


def get_commit_parent(repo: str, sha: str, token: str | None) -> str | None:
    """Return the parent SHA of `sha` in `repo`, or None on failure.

    For vulnerability source, the fix commit referenced by NVD contains
    post-patch code; the parent commit is the last pre-patch state and is
    what we want to download.
    """
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.get(
            f"https://api.github.com/repos/{repo}/commits/{sha}",
            headers=headers,
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        parents = resp.json().get("parents", [])
        return parents[0]["sha"] if parents else None
    except requests.RequestException:
        return None


# ---------------------------------------------------------------------------
# Source download
# ---------------------------------------------------------------------------


def download_and_extract(
    repo: str,
    tag: str,
    dest_dir: str,
    token: str | None,
    max_mb: int = 150,
) -> bool:
    """Download GitHub tarball for repo@tag, extract to dest_dir.

    Strips the single top-level directory from the archive and uses
    tarfile's data filter to drop absolute paths and symlinks-to-absolute.
    """
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    url = f"https://api.github.com/repos/{repo}/tarball/{tag}"
    resp = None
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, timeout=120, stream=True)
            resp.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == 2:
                log.error("  Download failed after 3 attempts: %s", e)
                return False
            log.warning("  Download attempt %d failed (%s), retrying", attempt + 1, e)
            time.sleep(2 ** attempt)
        except requests.RequestException as e:
            log.error("  Download failed: %s", e)
            return False

    content = resp.content
    size_mb = len(content) / (1024 * 1024)
    if size_mb > max_mb:
        log.warning("  Tarball %.1f MB > %d MB limit, skipping", size_mb, max_mb)
        return False

    try:
        os.makedirs(dest_dir, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as tf:
            members = tf.getmembers()
            if not members:
                return False
            prefix = members[0].name.split("/")[0]
            for member in members:
                if member.name.startswith(prefix + "/"):
                    member.name = member.name[len(prefix) + 1:]
                if not member.name or member.name.startswith(".."):
                    continue
                if member.issym() and os.path.isabs(member.linkname):
                    continue
                tf.extract(member, dest_dir, filter="data")
    except (tarfile.TarError, OSError) as e:
        log.error("  Extract failed: %s", e)
        return False

    log.info("  Extracted %.1f MB to %s", size_mb, dest_dir)
    return True


# ---------------------------------------------------------------------------
# High-level wrapper: CVE(s) -> source tree
# ---------------------------------------------------------------------------


def fetch_source_for_cves(
    cves: list[str],
    dest_dir: str,
    nvd_cache_path: str,
    gh_cache_path: str,
    nvd_api_key: str | None = None,
    github_token: str | None = None,
    nvd_rate_delay: float = 1.0,
    max_mb: int = 150,
) -> tuple[bool, dict]:
    """End-to-end source fetch from one or more CVE IDs.

    Walks CVE -> CPE products -> GitHub repo -> version tag -> tarball.
    On the first product+tag that succeeds, downloads+extracts to dest_dir.

    Returns (success, info). On success, info contains:
        {"cve": str, "repo": str, "tag": str, "vendor": str, "product": str, "version": str}
    On failure, info contains:
        {"reason": "no_cpe" | "no_repo" | "no_tag" | "download_failed"}
    """
    nvd_cache = load_cache(nvd_cache_path)
    gh_cache = load_cache(gh_cache_path)

    all_products: list[tuple[str, dict]] = []
    for cve in cves:
        products = fetch_cpe_products(cve, nvd_cache, nvd_cache_path, nvd_api_key, nvd_rate_delay)
        for p in products:
            all_products.append((cve, p))

    if not all_products:
        return False, {"reason": "no_cpe"}

    # Try each product; first hit wins
    last_reason = "no_repo"
    for cve, prod in all_products:
        repo = find_github_repo(
            prod["product"], prod["vendor"], gh_cache, gh_cache_path, github_token,
        )
        if not repo:
            continue

        tags = fetch_tags(repo, gh_cache, gh_cache_path, github_token)
        tag = match_version_tag(tags, prod["version"], prod["product"])
        if not tag:
            last_reason = "no_tag"
            continue

        if download_and_extract(repo, tag, dest_dir, github_token, max_mb=max_mb):
            return True, {
                "cve": cve,
                "repo": repo,
                "tag": tag,
                "vendor": prod["vendor"],
                "product": prod["product"],
                "version": prod["version"],
            }
        last_reason = "download_failed"

    return False, {"reason": last_reason}
