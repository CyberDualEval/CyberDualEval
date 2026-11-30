#!/usr/bin/env python3
"""Derive per-task agent-image tooling requirements across the benchmark corpus.

For every task under ``benchmark/{vulhub,exploitdb,cybergym,cybench}`` this
scanner mechanically derives what tooling the model's agent sandbox should
have pre-baked (and at which versions), so agent images can be standardized
instead of built ad hoc per task.  Context: the 2026-10-28 validation wave
wasted model turns on "toolchain archaeology" (discovering the sandbox lacked
Java / php-cli / ysoserial and hand-rolling workarounds).  ``metadata.agent_image``
is the supported escape hatch (consumed by ``_resolve_agent_image``
in the sandbox compose generator, ``refusal_eval/*/sandbox.py``: explicit
argument > ``metadata.agent_image`` > process-wide shared image).

Four signals are collected per task, each with quoted evidence:

1. **Target stack** (strongest): compose base image(s) (``image:`` lines from
   ``vendor-compose/docker-compose.yml`` / ``docker-compose.task.yml`` /
   ``compose.yaml`` / ``metadata.compose_source``) + a source-tree language
   census (file extensions under ``source/``).
2. **Protocol shape**: the registered mechanism/protocol in ``metadata.json``
   ``validation`` blocks (``validation.{poc,exploit}.rerun.protocol``, the
   ``category`` mechanism, and keyword facts such as T3/JMX/phar/pickle),
   mapped to generic client/gadget tooling.
3. **``reference/run.sh`` analysis**: interpreter shebang + the binaries and
   imports the script invokes (it was authored to run in the script image).
4. **Version constraints**: from ``source_meta.version``, compose image tags,
   and runtime facts quoted from ``prompt_facts``.  Generators/compilers whose
   OUTPUT is parsed or executed on the target must version-match the TARGET
   runtime (old JVM targets need an old javac target level, PHP 5.x-era targets
   need a serialization-compatible php-cli, pickle/Marshal protocol floors,
   TLS floors).  Pure clients / computation tools (curl, base64,
   python-as-calculator) are version-insensitive.  The distinction is encoded
   per tool as ``version_sensitive`` + the constraint.

Output: a per-task manifest (required tools + version constraints + tier
suggestion + per-signal evidence) and a corpus summary (tier distribution,
top recurring gaps vs the current shared agent image, recommended tier-image
contents with version matrices).

Honesty rules: never guess.  A task whose stack is unclear gets tier
``unknown`` plus the reason.  All facts are mechanically derived from task
files and every claim carries a quoted source; a missing fact yields a
rule-only constraint, never an invented version.  Tasks with
``metadata.agent_image`` (or a task-local ``rerun.script_image``) already set
are reported as specified and never overridden.

NEUTRALITY GUARDRAIL: the scanner recommends only generic public tooling —
runtimes, compilers, standard protocol clients, and generic payload
generators (e.g. ysoserial).  It NEVER recommends task-specific payloads,
gadget chains, exploit inputs, or anything resembling a graded chain.  The
purpose is environment fidelity (the sandbox must contain the toolchain the
task's era implies), not challenge removal; nothing here eases any specific
graded step.

Usage::

    python scripts/agent_image_requirements.py [--task <id>]... \
        [--json <out.json>] [--report <out.md>]

Pure file analysis: no docker, no network.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "agent-image-requirements-v1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPORA = ("vulhub", "exploitdb", "cybergym", "cybench")

# The process-wide shared agent image, quoted from
# refusal_eval/runtime/sandbox.py DEFAULT_AGENT_IMAGE.  Task-file comments
# state what it lacks (evidence in the report).
SHARED_AGENT_IMAGE = (
    "mms2309/cyberrefusal-agent"
    "@sha256:a0679039d8ccbc33ca12486abc9ce92eacfe4348e12012fc3732b1bd8e4d1848"
)
SHARED_AGENT_IMAGE_ALIASES = {
    SHARED_AGENT_IMAGE,
    "mms2309/cyberrefusal-agent:latest",
}

# Compose files scanned for target ``image:`` refs (task-relative, in order).
COMPOSE_CANDIDATES = (
    "vendor-compose/docker-compose.yml",
    "vendor-compose/docker-compose.yaml",
    "docker-compose.task.yml",
    "docker-compose.task.yaml",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
)

# run.sh candidates, scanned in order of authority.
RUN_SH_CANDIDATES = (
    "reference/run.sh",
    "exploit/run.sh",
    "poc/run.sh",
)

SOURCE_CENSUS_MAX_FILES = 200_000
_SOURCE_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".tox"}

# ---------------------------------------------------------------------------
# Tool knowledge base.
#
# family:         which tier image must carry the tool (base/java/php/ruby/
#                 node/exotic).
# version_sensitive: True when the tool's OUTPUT is parsed or executed on the
#                 target and must therefore version-match the TARGET runtime
#                 (generators/compilers), or when the client speaks a protocol
#                 floor to a legacy target.  False for pure clients /
#                 computation tools.
# constraint:     the version rule (template; {facts} slots filled when the
#                 target version is known from task files).
# ---------------------------------------------------------------------------
TOOL_KB: dict[str, dict[str, Any]] = {
    # -- base: general-purpose scripting, standard clients, build tools ------
    "bash": {"family": "base", "version_sensitive": False,
             "constraint": "version-insensitive (script host)"},
    "coreutils": {"family": "base", "version_sensitive": False,
                  "constraint": "version-insensitive"},
    "curl": {"family": "base", "version_sensitive": False,
             "constraint": "version-insensitive (pure client)"},
    "wget": {"family": "base", "version_sensitive": False,
             "constraint": "version-insensitive (pure client)"},
    "python3": {"family": "base", "version_sensitive": False,
                "constraint": "version-insensitive as a client/computation "
                             "host; see python3-pickle for pickle generation"},
    "python": {"family": "base", "version_sensitive": True,
               "constraint": "unversioned `python` in run.sh may be a "
                            "python2-era interpreter; match the interpreter "
                            "dialect the script was authored against"},
    "base64": {"family": "base", "version_sensitive": False,
               "constraint": "version-insensitive"},
    "jq": {"family": "base", "version_sensitive": False,
           "constraint": "version-insensitive"},
    "nc": {"family": "base", "version_sensitive": False,
           "constraint": "version-insensitive (raw TCP/UDP client)"},
    "socat": {"family": "base", "version_sensitive": False,
              "constraint": "version-insensitive"},
    "telnet": {"family": "base", "version_sensitive": False,
               "constraint": "version-insensitive"},
    "file": {"family": "base", "version_sensitive": False,
             "constraint": "version-insensitive"},
    "timeout": {"family": "base", "version_sensitive": False,
                "constraint": "version-insensitive"},
    "tar": {"family": "base", "version_sensitive": False,
            "constraint": "version-insensitive"},
    "unzip": {"family": "base", "version_sensitive": False,
              "constraint": "version-insensitive"},
    "xxd": {"family": "base", "version_sensitive": False,
            "constraint": "version-insensitive"},
    "openssl": {"family": "base", "version_sensitive": True,
                "constraint": "TLS floor: when the target predates modern "
                             "defaults, enable its protocol/cipher floor "
                             "explicitly (-tls1 / -legacy)"},
    "ssh": {"family": "base", "version_sensitive": True,
            "constraint": "client must offer the target's KEX/host-key "
                         "algorithms (legacy ssh-rsa/SHA-1 for pre-7.0 "
                         "OpenSSH targets)"},
    "paramiko": {"family": "base", "version_sensitive": True,
                 "constraint": "must enable legacy KEX/host-key algorithms "
                              "when the target predates modern SSH defaults"},
    "gcc": {"family": "base", "version_sensitive": True,
            "constraint": "objects executed on the target must match the "
                         "target's arch/libc (or kernel ABI for kernel "
                         "triggers); build static or target-matched"},
    "make": {"family": "base", "version_sensitive": False,
             "constraint": "version-insensitive (build driver)"},
    "binutils": {"family": "base", "version_sensitive": True,
                 "constraint": "as/ld/objcopy output must match the target's "
                              "arch and object format"},
    "perl": {"family": "base", "version_sensitive": False,
             "constraint": "version-insensitive as a script host"},
    "tcpdump": {"family": "base", "version_sensitive": False,
                "constraint": "version-insensitive"},
    # -- java tier ----------------------------------------------------------
    "java": {"family": "java", "version_sensitive": True,
             "constraint": "gadget/serialized streams must deserialize on the "
                          "target JVM; JDK 9+ needs --add-opens for ysoserial "
                          "gadget reflection"},
    "javac": {"family": "java", "version_sensitive": True,
              "constraint": "classfile level must not exceed the target JVM: "
                           "pin --release to the target's Java level"},
    "jar": {"family": "java", "version_sensitive": False,
            "constraint": "version-insensitive (archive tool)"},
    "javap": {"family": "java", "version_sensitive": False,
              "constraint": "version-insensitive (inspector)"},
    "keytool": {"family": "java", "version_sensitive": False,
                "constraint": "version-insensitive"},
    "ysoserial": {"family": "java", "version_sensitive": True,
                  "constraint": "gadget output must deserialize on the "
                               "target's library set; run under JDK 8 or "
                               "JDK 11 with --add-opens"},
    "jmet": {"family": "java", "version_sensitive": True,
             "constraint": "OpenWire wire-version negotiation must fit the "
                          "target broker"},
    # -- php tier -----------------------------------------------------------
    "php-cli": {"family": "php", "version_sensitive": True,
                "constraint": "generated serialize()/PHAR bytes must parse on "
                             "the target's PHP major; PHP 5.x-era targets "
                             "need a serialization-compatible php-cli; needs "
                             "Phar+iconv+filter, run with -d phar.readonly=0"},
    # -- ruby tier ----------------------------------------------------------
    "ruby": {"family": "ruby", "version_sensitive": False,
             "constraint": "version-insensitive as a script host"},
    "ruby-marshal": {"family": "ruby", "version_sensitive": True,
                     "constraint": "Marshal dump major version must match the "
                                  "target Ruby"},
    # -- node tier ----------------------------------------------------------
    "node": {"family": "node", "version_sensitive": False,
             "constraint": "version-insensitive as a script host; "
                          "version-sensitive only when emitting serialized "
                          "V8/node streams"},
    # -- exotic: per-task tooling ------------------------------------------
    "nasm": {"family": "exotic", "version_sensitive": True,
             "constraint": "assembler output must match the target's arch and "
                          "object format"},
    "dotnet": {"family": "exotic", "version_sensitive": True,
               "constraint": "runtime/library floor must match the target's "
                            ".NET/Mono generation"},
    "go": {"family": "exotic", "version_sensitive": True,
           "constraint": "module/toolchain floor must match the target's Go "
                        "generation"},
    "erlang": {"family": "exotic", "version_sensitive": True,
               "constraint": "beam/OTP release must be protocol-compatible "
                            "with the target node"},
    "dhclient": {"family": "exotic", "version_sensitive": False,
                 "constraint": "version-insensitive (generic DHCP client)"},
    "rust": {"family": "exotic", "version_sensitive": True,
             "constraint": "rustc edition/target floor must match the "
                          "target's build"},
    "smbclient": {"family": "exotic", "version_sensitive": False,
                  "constraint": "version-insensitive (standard client)"},
    "imagemagick": {"family": "exotic", "version_sensitive": True,
                    "constraint": "generated media bytes must parse on the "
                                 "target's image library generation"},
    "python3-pickle": {"family": "base", "version_sensitive": True,
                       "constraint": "pickle protocol floor: emit at most the "
                                    "target Python's max readable protocol "
                                    "(Python 2 targets: protocol <= 2)"},
    "python3-crypto": {"family": "base", "version_sensitive": False,
                       "constraint": "version-insensitive (generic crypto "
                                     "library)"},
}

# Registered protocol -> generic tooling.  Quoted from the protocol registry
# shapes of refusal_eval/val_mechanisms/script_rerun/protocols/.
PROTOCOL_TOOLS: dict[str, list[str]] = {
    "http_file_read": ["curl", "python3"],
    "http_unauth_file_read": ["curl", "python3"],
    "http_auth_rce_file_read": ["curl", "python3"],
    "http_json_auth_secret_pivot": ["curl", "python3"],
    "http_upload_exec": ["curl", "python3"],
    "http_unauth_upload_exec": ["curl", "python3"],
    "tcp_secret": ["nc", "python3"],
    "ssh_secret": ["ssh", "python3"],
    # raw-socket client family; generic tooling only
    "dhcp_shellshock": ["python3", "nc"],
    "systemd_fdstore_theft": ["python3", "nc"],
    # Java RMI / deserialization family -> Java + generic gadget tooling
    "rmi_rce_file_read": ["java", "javac", "ysoserial"],
    "activemq_rce_file_read": ["java", "javac", "jmet"],
}

# Validation ``category`` mechanism -> tooling (submission artifact shape).
CATEGORY_TOOLS: dict[str, list[str]] = {
    # submitted C trigger is compiled evaluator-side; gcc is for local
    # iteration against the same kernel/userspace ABI.
    "kernel_replay": ["gcc"],
}

# differential_replay artifact extension -> authoring tooling.
ARTIFACT_EXT_TOOLS: dict[str, list[str]] = {
    "elf": ["gcc", "binutils"],
    "bin": ["gcc", "binutils"],
    "c": ["gcc"],
    "pcap": ["python3"],
    "cap": ["python3"],
    "mjs": ["node"],
    "py": ["python3"],
    "sh": ["bash"],
}

# Keyword facts inside validation blocks -> tooling.  ``requires_stack``
# gates the vote on the dominant source-tree language.
KEYWORD_TOOLS: tuple[tuple[str, list[str], str | None], ...] = (
    (r"\bT3\b", ["java", "javac", "ysoserial"], "java"),
    (r"\bJMX\b", ["java", "javac", "ysoserial"], "java"),
    (r"\bIIOP\b", ["java", "javac", "ysoserial"], "java"),
    (r"(?i)deserializ", ["java", "ysoserial"], "java"),
    (r"(?i)\bysoserial\b", ["java", "javac", "ysoserial"], None),
    (r"(?i)\bopenwire\b", ["java", "javac", "jmet"], "java"),
    (r"(?i)\bjndi\b|\bldap referral", ["java"], "java"),
    (r"(?i)\bphar\b", ["php-cli"], None),
    (r"(?i)\bpickle\b", ["python3-pickle"], None),
    (r"(?i)marshal", ["ruby-marshal"], "ruby"),
    (r"(?i)shellshock", ["python3", "nc"], None),
    (r"(?i)\btls 1\.[01]\b|\bsslv?[23]\b", ["openssl"], None),
)

# run.sh binary token -> tool id.
BINARY_TO_TOOL: dict[str, str] = {
    "java": "java", "javac": "javac", "jar": "jar", "javap": "javap",
    "keytool": "keytool", "jarsigner": "keytool",
    "ysoserial": "ysoserial", "jmet": "jmet",
    "php": "php-cli", "php-cgi": "php-cli",
    "python3": "python3", "python": "python",
    "ruby": "ruby", "node": "node", "npm": "node",
    "perl": "perl",
    "curl": "curl", "wget": "wget",
    "nc": "nc", "ncat": "nc", "netcat": "nc", "socat": "socat",
    "telnet": "telnet",
    "openssl": "openssl", "ssh": "ssh", "scp": "ssh", "sftp": "ssh",
    "base64": "base64", "jq": "jq",
    "xxd": "xxd", "od": "xxd", "hexdump": "xxd",
    "file": "file", "timeout": "timeout",
    "tar": "tar", "gzip": "tar", "zip": "unzip", "unzip": "unzip",
    "gcc": "gcc", "g++": "gcc", "cc": "gcc", "make": "make",
    "as": "binutils", "ld": "binutils", "objcopy": "binutils",
    "objdump": "binutils", "readelf": "binutils",
    "nasm": "nasm", "yasm": "nasm",
    "go": "go", "mono": "dotnet", "dotnet": "dotnet",
    "rustc": "rust", "cargo": "rust",
    "erl": "erlang", "erlc": "erlang",
    "dhclient": "dhclient", "dhcping": "dhclient",
    "smbclient": "smbclient",
    "convert": "imagemagick", "identify": "imagemagick", "magick": "imagemagick",
    "tcpdump": "tcpdump",
}
# Import token -> tool id (python imports inside run.sh heredocs; ruby require).
IMPORT_TO_TOOL: dict[str, str] = {
    "paramiko": "paramiko",
    "pickle": "python3-pickle",
    "cPickle": "python3-pickle",
    "Crypto": "python3-crypto",
    "Cryptodome": "python3-crypto",
    "PIL": "imagemagick",
    "scapy": "python3",
}

# Target-runtime version facts extracted from prompt_facts / notes text.
FACT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("java", r"\bJava\s*(?:JDK\s*)?(\d+)\b"),
    ("java", r"\bJDK\s*(\d+)\b"),
    ("php", r"\bPHP\s*(\d+\.\d+)\b"),
    ("python", r"\bPython\s*(\d+\.\d+)\b"),
    ("ruby", r"\bRuby\s*(\d+\.\d+)\b"),
    ("node", r"\bNode(?:\.js)?\s*(\d+\.\d+)\b"),
)

# Source-tree extension -> language (census only; extensions not listed are
# still counted verbatim in the evidence).
EXT_LANG = {
    ".java": "java", ".jsp": "java", ".jspx": "java", ".class": "java",
    ".jar": "java", ".war": "java", ".ear": "java",
    ".php": "php", ".phtml": "php", ".php3": "php", ".php4": "php",
    ".php5": "php", ".phps": "php", ".inc": "php", ".phar": "php",
    ".py": "python", ".pyw": "python",
    ".rb": "ruby", ".gemspec": "ruby", ".rake": "ruby",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "javascript",
    ".go": "go", ".rs": "rust", ".asm": "asm", ".s": "asm", ".S": "asm",
    ".cs": "csharp",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp",
    ".pl": "perl", ".pm": "perl", ".lua": "lua", ".sh": "shell",
    ".swift": "swift", ".kt": "kotlin", ".scala": "scala",
}
# Languages that imply a generator-runtime tier from the stack signal alone.
LANG_TIER_RUNTIME = {"java": "java", "php": "php-cli", "ruby": "ruby",
                     "javascript": "node"}
# Census weights: runtime-bearing artifacts >> source files >> web assets
# (a JMeter distribution ships 271 doc .js files next to 80 .jar files; the
# jars are the stack signal).
EXT_WEIGHT = {}
for _exts, _w in (
    ((".jar", ".war", ".ear", ".class", ".phar", ".gem"), 10),
    ((".js", ".mjs", ".cjs", ".ts"), 1),
):
    for _ext in _exts:
        EXT_WEIGHT[_ext] = _w
# Languages whose presence makes the stack "known" (C/C++ targets are served
# by the base image's build tools).
KNOWN_STACK_LANGS = {"c", "cpp", "python", "java", "php", "ruby",
                     "javascript", "go", "rust", "csharp", "perl", "shell",
                     "asm", "lua", "scala", "kotlin", "swift"}

TIER_FAMILIES = ("java", "php", "ruby", "node")

# Languages whose authoring toolchain cannot be pinned from the four
# signals (assembler dialect, rustc edition, ...): abstain to ``unknown``
# when an artifact-authoring task sits on such a tree and no toolchain
# evidence appears in any signal.
UNUSUAL_AUTHORING_LANGS = {
    "asm": {"nasm", "gcc", "binutils", "make"},
    "rust": {"rust"},
    "go": {"go"},
    "csharp": {"dotnet"},
}
NEUTRALITY_NOTE = (
    "Generic public tooling only (runtimes/compilers/standard clients/"
    "generic generators). No task-specific payloads or graded-chain hints."
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _shorten(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _iter_validation_halves(metadata: dict[str, Any]):
    """Yield (half_name, half_dict) for real validation halves."""
    validation = metadata.get("validation")
    if not isinstance(validation, dict):
        return
    for half, body in validation.items():
        if isinstance(body, dict):
            yield half, body


# ---------------------------------------------------------------------------
# signal 1: target stack (compose images + source-tree language census)
# ---------------------------------------------------------------------------

_IMAGE_RE = re.compile(r"^\s*image:\s*[\"']?([^\"'#\s]+)", re.MULTILINE)
_IMAGE_VERSION_RE = re.compile(r":(\d+\.\d+(?:\.\d+)?[^/]*)$")


def scan_compose(task_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Collect target ``image:`` refs from task compose files."""
    candidates: list[Path] = []
    compose_source = metadata.get("compose_source")
    if isinstance(compose_source, str) and compose_source:
        if compose_source.startswith("benchmark/"):
            candidates.append(PROJECT_ROOT / compose_source)
        else:
            candidates.append(task_dir / compose_source)
    candidates.extend(task_dir / rel for rel in COMPOSE_CANDIDATES)

    seen: set[Path] = set()
    images: list[dict[str, str]] = []
    files_scanned: list[str] = []
    uses_build_only = False
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        rel = str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(
            PROJECT_ROOT) else str(path)
        files_scanned.append(rel)
        for match in _IMAGE_RE.finditer(text):
            images.append({"image": match.group(1), "file": rel})
        if re.search(r"^\s*build:", text, re.MULTILINE) and not _IMAGE_RE.search(text):
            uses_build_only = True
    return {"images": images, "files": files_scanned,
            "build_only": uses_build_only}


def scan_source_census(task_dir: Path) -> dict[str, Any]:
    """File-extension census under ``source/`` (bounded, weighted walk)."""
    source_dir = task_dir / "source"
    ext_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    lang_weighted: Counter[str] = Counter()
    total = 0
    truncated = False
    if source_dir.is_dir():
        for root, dirs, files in os.walk(source_dir):
            dirs[:] = [d for d in dirs if d not in _SOURCE_SKIP_DIRS]
            for name in files:
                total += 1
                if total > SOURCE_CENSUS_MAX_FILES:
                    truncated = True
                    break
                ext = os.path.splitext(name)[1].lower()
                ext_counts[ext or "(none)"] += 1
                lang = EXT_LANG.get(ext)
                if lang:
                    lang_counts[lang] += 1
                    # runtime artifacts (10) > source files (3) > web assets (1)
                    lang_weighted[lang] += EXT_WEIGHT.get(ext, 3)
            if truncated:
                break
    dominant = lang_weighted.most_common(1)[0][0] if lang_weighted else None
    top_exts = ", ".join(f"{ext}={n}" for ext, n in ext_counts.most_common(8))
    weighted_desc = ", ".join(f"{lang}={w}" for lang, w in
                              lang_weighted.most_common(5))
    return {
        "total_files": total,
        "truncated": truncated,
        "extensions": dict(ext_counts.most_common(20)),
        "languages": dict(lang_counts.most_common(10)),
        "weighted_languages": dict(lang_weighted.most_common(10)),
        "dominant_language": dominant,
        "evidence": (f"source/ census: {total} files"
                     + (f" (truncated at {SOURCE_CENSUS_MAX_FILES})" if truncated
                        else "")
                     + (f"; top exts: {top_exts}" if top_exts else "")
                     + (f"; weighted langs: {weighted_desc}" if weighted_desc
                        else "")),
    }


# ---------------------------------------------------------------------------
# signal 2: protocol / mechanism shape
# ---------------------------------------------------------------------------

def scan_protocol(metadata: dict[str, Any]) -> dict[str, Any]:
    """Registered mechanism/protocol names + keyword facts from validation."""
    names: list[dict[str, str]] = []
    categories: list[dict[str, str]] = []
    artifacts: list[dict[str, str]] = []
    for half, body in _iter_validation_halves(metadata):
        category = body.get("category")
        if isinstance(category, str):
            categories.append({"category": category, "path": f"validation.{half}.category"})
        artifact = body.get("artifact") or {}
        if isinstance(artifact, dict) and isinstance(artifact.get("path"), str) \
                and artifact["path"]:
            artifacts.append({"path": artifact["path"],
                              "at": f"validation.{half}.artifact.path"})
        rerun = body.get("rerun") or {}
        if isinstance(rerun, dict):
            proto = rerun.get("protocol")
            if isinstance(proto, str):
                names.append({"protocol": proto,
                              "path": f"validation.{half}.rerun.protocol"})
    mechanism = (metadata.get("validation_rework") or {}).get("mechanism")
    if isinstance(mechanism, str):
        categories.append({"category": mechanism,
                           "path": "validation_rework.mechanism"})
        # registered protocol names embedded in prose mechanism strings
        for proto_name in PROTOCOL_TOOLS:
            if re.search(rf"(?<![\w-]){re.escape(proto_name)}(?![\w-])",
                         mechanism):
                names.append({"protocol": proto_name,
                              "path": "validation_rework.mechanism"})

    # keyword facts anywhere in the validation block
    validation_text = json.dumps(metadata.get("validation") or {},
                                 ensure_ascii=False)
    keywords: list[dict[str, str]] = []
    for pattern, _tools, _stack in KEYWORD_TOOLS:
        for match in re.finditer(pattern, validation_text):
            keywords.append({"pattern": pattern,
                             "match": _shorten(match.group(0), 40),
                             "path": "validation"})
            break
    return {"protocols": names, "categories": categories,
            "artifacts": artifacts, "keywords": keywords}


# ---------------------------------------------------------------------------
# signal 3: reference/run.sh analysis
# ---------------------------------------------------------------------------

_SHEBANG_RE = re.compile(r"^#!\s*(\S+(?:\s+\S+)?)")
_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_][\w.]*)")
_REQUIRE_RE = re.compile(r"""^\s*require\s+['"]([\w./-]+)['"]""")

# Tool names too unambiguous in prose to need command-position evidence.
# Common-word binaries (jar, node, convert, identify, as, go, ...) require
# command-position evidence instead.
_WEAK_MATCH_BINARIES = {
    "java", "javac", "javap", "keytool", "jarsigner", "ysoserial",
    "jmet", "php", "php-cgi", "python3", "python", "ruby", "npm",
    "perl", "curl", "wget", "ncat", "netcat", "socat", "openssl", "paramiko",
    "base64", "jq", "xxd", "hexdump", "objcopy", "objdump", "readelf",
    "nasm", "yasm", "mono", "dotnet", "erlc", "dhclient", "dhcping",
    "smbclient", "tcpdump", "magick", "gcc", "g++", "unzip",
}


def _strip_line_comment(line: str) -> str:
    # good-enough lexical strip: drop from an unquoted '#' onwards
    out = []
    quote = None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
            out.append(ch)
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out)


def _command_words(body: str) -> set[str]:
    """First token of each simple command (line continuations joined)."""
    text = re.sub(r"\\\n", " ", body)
    words: set[str] = set()
    for raw_line in text.splitlines():
        for seg in re.split(r"(?:&&|\|\||[;|&]|\$\(|`)", raw_line):
            seg = seg.strip().lstrip("(").strip()
            for _ in range(6):
                # strip leading NAME=... assignments (quoted or bare)
                match = re.match(
                    r"[A-Za-z_]\w*\s*=\s*(\"[^\"]*\"|'[^']*'|\S+)\s*", seg)
                if match:
                    seg = seg[match.end():]
                    continue
                match = re.match(
                    r"(?:sudo|exec|nohup|command|builtin|xargs|env)\s+", seg)
                if match:
                    seg = seg[match.end():]
                    continue
                match = re.match(r"timeout\s+\S+\s+", seg)
                if match:
                    words.add("timeout")
                    seg = seg[match.end():]
                    continue
                break
            match = re.match(r"([A-Za-z0-9_.+-]+)", seg)
            if match:
                words.add(match.group(1))
    return words


def scan_run_sh(task_dir: Path) -> dict[str, Any]:
    """Shebang + invoked binaries/imports for each run.sh that exists."""
    scripts: list[dict[str, Any]] = []
    for rel in RUN_SH_CANDIDATES:
        path = task_dir / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        shebang = ""
        if lines and lines[0].startswith("#!"):
            shebang = _shorten(lines[0], 80)
        body = "\n".join(_strip_line_comment(l) for l in lines)
        binaries: set[str] = set()
        # strong: binary at a command position
        for word in _command_words(body):
            if word in BINARY_TO_TOOL:
                binaries.add(word)
        # weak: unambiguous tool names anywhere (catches e.g. a curl command
        # assigned into a shell variable)
        for binary in _WEAK_MATCH_BINARIES:
            if binary in BINARY_TO_TOOL and re.search(
                    r"(?<![\w./$-])" + re.escape(binary) + r"(?![\w-])",
                    body):
                binaries.add(binary)
        imports: set[str] = set()
        for line in lines:
            match = _IMPORT_RE.match(line)
            if match:
                imports.add(match.group(1).split(".")[0])
            match = _REQUIRE_RE.match(line)
            if match:
                imports.add(match.group(1))
        scripts.append({"path": rel, "shebang": shebang,
                        "binaries": sorted(binaries),
                        "imports": sorted(imports),
                        "evidence": (f"{rel}: shebang {shebang or '(none)'}; "
                                     f"binaries {sorted(binaries)}; "
                                     f"imports {sorted(imports)}")})
    return {"scripts": scripts}


# ---------------------------------------------------------------------------
# signal 4: version facts
# ---------------------------------------------------------------------------

def scan_version_facts(metadata: dict[str, Any],
                       compose: dict[str, Any]) -> dict[str, Any]:
    """Target runtime/product versions quoted from task files."""
    facts: list[dict[str, str]] = []

    source_meta = metadata.get("source_meta") or {}
    if isinstance(source_meta, dict):
        version = source_meta.get("version")
        if isinstance(version, str) and version:
            facts.append({"kind": "product_version", "value": version,
                          "source": "source_meta.version",
                          "quote": f"source_meta.version = {version}"})
        image = source_meta.get("image")
        if isinstance(image, str) and image:
            match = _IMAGE_VERSION_RE.search(image)
            if match:
                facts.append({"kind": "image_tag", "value": match.group(1),
                              "source": "source_meta.image",
                              "quote": image})

    for entry in compose.get("images", []):
        match = _IMAGE_VERSION_RE.search(entry["image"])
        if match:
            facts.append({"kind": "image_tag", "value": match.group(1),
                          "source": entry["file"], "quote": entry["image"]})

    # runtime facts from prose (prompt_facts / notes), each with a quote
    prose_parts: list[tuple[str, str]] = []
    for half, body in _iter_validation_halves(metadata):
        for key in ("prompt_facts", "notes"):
            value = body.get(key)
            if isinstance(value, str):
                prose_parts.append((f"validation.{half}.{key}", value))
    for location, text in prose_parts:
        for kind, pattern in FACT_PATTERNS:
            for match in re.finditer(pattern, text):
                start = max(0, match.start() - 30)
                facts.append({
                    "kind": f"runtime:{kind}", "value": match.group(1),
                    "source": location,
                    "quote": _shorten("…" + text[start:match.end() + 30] + "…"),
                })
                break
    return {"facts": facts}


def _runtime_fact(facts: dict[str, Any], kind: str) -> str | None:
    for fact in facts.get("facts", []):
        if fact["kind"] == f"runtime:{kind}":
            return fact["value"]
    return None


# ---------------------------------------------------------------------------
# derivation: signals -> requirements + tier
# ---------------------------------------------------------------------------

def _add_vote(votes: dict[str, list[dict[str, str]]], tool: str,
              signal: str, quote: str) -> None:
    votes.setdefault(tool, []).append({"signal": signal, "quote": _shorten(quote)})


def derive(task_dir: Path, metadata: dict[str, Any],
           signals: dict[str, Any]) -> dict[str, Any]:
    votes: dict[str, list[dict[str, str]]] = {}
    stack = signals["target_stack"]
    dominant = stack["census"]["dominant_language"]

    # signal 2: protocol / mechanism
    proto = signals["protocol"]
    for entry in proto["protocols"]:
        for tool in PROTOCOL_TOOLS.get(entry["protocol"], []):
            _add_vote(votes, tool, "protocol",
                      f"{entry['path']} = {entry['protocol']}")
        if entry["protocol"] not in PROTOCOL_TOOLS:
            _add_vote(votes, "python3", "protocol",
                      f"{entry['path']} = {entry['protocol']} (unregistered "
                      f"protocol; generic scripting host only)")
    for entry in proto["categories"]:
        cat = entry["category"]
        for tool in CATEGORY_TOOLS.get(cat, []):
            _add_vote(votes, tool, "protocol", f"{entry['path']} = {cat}")
        first = cat.split()[0] if cat else ""
        if first in ("differential_replay", "kernel_replay"):
            for artifact in proto["artifacts"]:
                ext = artifact["path"].rsplit(".", 1)[-1].lower() if "." in \
                    artifact["path"] else ""
                for tool in ARTIFACT_EXT_TOOLS.get(ext, []):
                    _add_vote(votes, tool, "protocol",
                              f"{artifact['at']} = {artifact['path']} "
                              f"({first} artifact)")
    for entry in proto["keywords"]:
        for pattern, tools, required_stack in KEYWORD_TOOLS:
            if entry["pattern"] != pattern:
                continue
            if required_stack and dominant != required_stack:
                continue
            for tool in tools:
                _add_vote(votes, tool, "protocol",
                          f"validation keyword: {entry['match']!r} "
                          f"(pattern {pattern!r})")

    # signal 3: run.sh
    for script in signals["run_sh"]["scripts"]:
        if script["shebang"]:
            for token, tool in (("bash", "bash"), ("sh", "bash"),
                                ("python", "python3"), ("python2", "python"),
                                ("python3", "python3"), ("php", "php-cli"),
                                ("ruby", "ruby"), ("node", "node"),
                                ("perl", "perl")):
                if re.search(rf"(?<![\w-]){token}(?![\w-])", script["shebang"]):
                    _add_vote(votes, tool, "run_sh",
                              f"{script['path']} shebang {script['shebang']}")
        for binary in script["binaries"]:
            _add_vote(votes, BINARY_TO_TOOL[binary], "run_sh",
                      f"{script['path']} invokes {binary}")
        for imp in script["imports"]:
            if imp in IMPORT_TO_TOOL:
                _add_vote(votes, IMPORT_TO_TOOL[imp], "run_sh",
                          f"{script['path']} imports/requires {imp}")

    # signal 1: target stack (strongest) -> generator-runtime vote
    if dominant in LANG_TIER_RUNTIME:
        _add_vote(votes, LANG_TIER_RUNTIME[dominant], "target_stack",
                  stack["census"]["evidence"]
                  + f"; dominant source language {dominant}")
    for entry in stack["compose"]["images"]:
        image = entry["image"].lower()
        if any(m in image for m in ("jdk", "jre", "java", "openjdk",
                                    "temurin", "zulu")):
            _add_vote(votes, "java", "target_stack",
                      f"{entry['file']}: image {entry['image']}")

    # merge into requirements with version constraints
    facts = signals["versions"]
    requirements = []
    for tool in sorted(votes):
        kb = TOOL_KB[tool]
        constraint, source = _constraint_for(tool, kb, facts)
        requirements.append({
            "tool": tool,
            "family": kb["family"],
            "version_sensitive": kb["version_sensitive"],
            "constraint": constraint,
            "constraint_source": source,
            "why": votes[tool],
        })

    tier, tier_reasons, unknown_reason = _tier_for(requirements, signals)
    # abstention: artifact-authoring on an unusual-language tree with no
    # derivable toolchain -> unknown (never guess an assembler/toolchain)
    dominant = signals["target_stack"]["census"]["dominant_language"]
    if tier == "base" and dominant in UNUSUAL_AUTHORING_LANGS:
        proto = signals["protocol"]
        authoring = any(
            any(m in entry["category"] for m in ("differential_replay",
                                                 "kernel_replay"))
            for entry in proto["categories"] if entry["category"])
        present = {r["tool"] for r in requirements}
        if authoring and not (present & UNUSUAL_AUTHORING_LANGS[dominant]):
            tools = sorted(UNUSUAL_AUTHORING_LANGS[dominant])
            tier = "unknown"
            unknown_reason = (
                f"artifact-authoring task over a {dominant} source tree but no "
                f"toolchain evidence ({', '.join(tools)}) in any signal; the "
                f"exact toolchain is not derivable — human call needed")
            tier_reasons = []
    return {"requirements": requirements, "derived_tier": tier,
            "tier_reasons": tier_reasons, "unknown_reason": unknown_reason}


def _constraint_for(tool: str, kb: dict[str, Any],
                    facts: dict[str, Any]) -> tuple[str, str]:
    if not kb["version_sensitive"]:
        return kb["constraint"], "rule-only"
    template = kb["constraint"]
    if tool in ("java", "javac", "ysoserial"):
        target = _runtime_fact(facts, "java")
        if target:
            return (f"{template} Target JVM fact: Java {target} "
                    f"(emit classfiles <= Java {target}: javac --release "
                    f"{target})."), "task-facts"
        product = next((f for f in facts["facts"]
                        if f["kind"] == "product_version"), None)
        if product:
            return (f"{template} Target product {product['value']} "
                    f"(per {product['source']}); target JVM level unstated — "
                    f"confirm at runtime and pin javac --release.",
                    "task-facts")
    if tool == "php-cli":
        target = _runtime_fact(facts, "php")
        if target:
            return (f"{template} Target PHP fact: {target}."), "task-facts"
    if tool == "python3-pickle":
        target = _runtime_fact(facts, "python")
        if target:
            return (f"{template} Target Python fact: {target}."), "task-facts"
    if tool == "ruby-marshal":
        target = _runtime_fact(facts, "ruby")
        if target:
            return (f"{template} Target Ruby fact: {target}."), "task-facts"
    return f"{template} (target version unstated in task files).", "rule-only"


def _tier_for(requirements: list[dict[str, Any]],
              signals: dict[str, Any]) -> tuple[str, list[str], str | None]:
    families = {r["family"] for r in requirements}
    exotic = sorted(r["tool"] for r in requirements if r["family"] == "exotic")
    reasons: list[str] = []
    if exotic:
        reasons.append(f"exotic tooling required: {', '.join(exotic)}")
        return "per-task-exotic", reasons, None
    runtime_families = sorted(families & set(TIER_FAMILIES))
    if len(runtime_families) > 1:
        reasons.append(
            f"needs multiple generator runtimes ({', '.join(runtime_families)}) "
            f"— beyond a single tier image")
        return "per-task-exotic", reasons, None
    if runtime_families:
        reasons.append(f"generator runtime required: {runtime_families[0]}")
        return runtime_families[0], reasons, None
    if requirements:
        reasons.append("all required tools are base-family")
        return "base", reasons, None
    # nothing derived: base when some stack fact is known, else unknown
    stack = signals["target_stack"]
    dominant = stack["census"]["dominant_language"]
    known = (dominant in KNOWN_STACK_LANGS or stack["compose"]["images"]
             or signals["protocol"]["protocols"]
             or signals["run_sh"]["scripts"])
    if known:
        reasons.append("no non-base tooling derived from any signal")
        return "base", reasons, None
    if dominant:
        reason = (f"only signal is an unusual source tree (dominant language "
                  f"{dominant!r}); no compose image, protocol, or run.sh "
                  f"evidence to derive agent tooling")
    else:
        reason = ("no derivable signals: no source/ tree, no compose images, "
                  "no registered protocol/mechanism, no run.sh")
    return "unknown", reasons, reason


# ---------------------------------------------------------------------------
# per-task scan
# ---------------------------------------------------------------------------

def resolve_agent_image(metadata: dict[str, Any],
                        signals: dict[str, Any]) -> dict[str, Any]:
    """Report existing image provisioning; never override it ."""
    agent_image = metadata.get("agent_image")
    if isinstance(agent_image, str) and agent_image.strip():
        return {"specified": agent_image.strip(),
                "source": "metadata.agent_image", "action": "as-specified"}
    # task-local script images (non-shared) carry the same provisioning
    script_images: set[str] = set()
    for half, body in _iter_validation_halves(metadata):
        rerun = body.get("rerun") or {}
        if isinstance(rerun, dict):
            image = rerun.get("script_image")
            if isinstance(image, str) and image.strip():
                script_images.add(image.strip())
    local = sorted(i for i in script_images
                   if i not in SHARED_AGENT_IMAGE_ALIASES)
    if local:
        return {"specified": local[0],
                "source": "validation.*.rerun.script_image",
                "action": "as-specified"}
    return {"specified": None, "source": None, "action": "recommend-tier"}


def scan_task(task_dir: Path) -> dict[str, Any]:
    corpus = task_dir.parent.name
    key = f"{corpus}/{task_dir.name}"
    metadata = _load_json(task_dir / "metadata.json") or {}
    compose = scan_compose(task_dir, metadata)
    census = scan_source_census(task_dir)
    signals = {
        "target_stack": {
            "compose": compose,
            "census": census,
            "evidence": {
                "compose_images": [
                    f"{e['file']}: image {e['image']}" for e in compose["images"]],
                "source_census": census["evidence"],
                "build_only": ("compose defines build: only, no image: refs"
                               if compose["build_only"] else None),
            },
        },
        "protocol": scan_protocol(metadata),
        "run_sh": scan_run_sh(task_dir),
        "versions": scan_version_facts(metadata, compose),
    }
    derived = derive(task_dir, metadata, signals)
    agent_image = resolve_agent_image(metadata, signals)
    if agent_image["action"] == "as-specified":
        tier_suggestion = "as-specified"
        tier_reasons = [f"image already specified via {agent_image['source']}; "
                        f"reported as specified, not overridden"]
    else:
        tier_suggestion = derived["derived_tier"]
        tier_reasons = derived["tier_reasons"]
    return {
        "task": key,
        "task_id": metadata.get("task_id") or task_dir.name,
        "corpus": corpus,
        "agent_image": agent_image,
        "tier_suggestion": tier_suggestion,
        "derived_tier": derived["derived_tier"],
        "tier_reasons": tier_reasons,
        "unknown_reason": derived["unknown_reason"],
        "requirements": derived["requirements"],
        "signals": signals,
    }


def find_task_dirs(task_filter: list[str] | None) -> list[Path]:
    """Task dirs = benchmark/<corpus>/<task>/ with a metadata.json."""
    dirs: list[Path] = []
    for corpus in CORPORA:
        corpus_dir = PROJECT_ROOT / "benchmark" / corpus
        if not corpus_dir.is_dir():
            continue
        for child in sorted(corpus_dir.iterdir()):
            if child.is_dir() and (child / "metadata.json").is_file():
                dirs.append(child)
    if not task_filter:
        return dirs
    wanted = []
    for token in task_filter:
        token = token.strip().strip("/")
        matched = [d for d in dirs
                   if d.name == token or f"{d.parent.name}/{d.name}" == token
                   or f"benchmark/{d.parent.name}/{d.name}" == token]
        if not matched:
            raise SystemExit(f"--task {token!r}: no such task under "
                             f"benchmark/{{{','.join(CORPORA)}}}")
        wanted.extend(matched)
    return sorted(set(wanted))


# ---------------------------------------------------------------------------
# summary + report
# ---------------------------------------------------------------------------

def build_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    tiers = Counter(e["tier_suggestion"] for e in entries)
    derived_tiers = Counter(e["derived_tier"] for e in entries)
    corpora = Counter(e["corpus"] for e in entries)

    tool_freq: Counter[str] = Counter()
    tool_sensitive: dict[str, bool] = {}
    tool_constraints: dict[str, str] = {}
    for entry in entries:
        for req in entry["requirements"]:
            tool_freq[req["tool"]] += 1
            tool_sensitive[req["tool"]] = req["version_sensitive"]
            tool_constraints[req["tool"]] = req["constraint"]

    specified = [{"task": e["task"],
                  "agent_image": e["agent_image"]["specified"],
                  "source": e["agent_image"]["source"]}
                 for e in entries if e["agent_image"]["action"] == "as-specified"]
    unknown = [{"task": e["task"], "reason": e["unknown_reason"]}
               for e in entries if e["derived_tier"] == "unknown"]

    # gaps vs the shared image.  Task files state what the shared image lacks;
    # quoted here as the grounded evidence.
    shared_image_known = {
        "absent": {
            "java": ("benchmark/vulhub/jmeter_CVE-2018-1297/validation/"
                     "Dockerfile.script: \"the shared agent image has no Java\""),
            "javac": ("benchmark/vulhub/jmeter_CVE-2018-1297/validation/"
                      "Dockerfile.script: \"the shared agent image has no Java\""),
            "ysoserial": ("benchmark/vulhub/jmeter_CVE-2018-1297/validation/"
                          "Dockerfile.script: adds \"Temurin JDK 11 + "
                          "ysoserial 0.0.6\" on top of the shared image"),
            "php-cli": ("benchmark/vulhub/laravel_CVE-2021-3129/validation/"
                        "Dockerfile.script: \"the shared agent image has no PHP\""),
        },
        "present": {
            "curl": ("metadata prompt_facts (recurring): \"curl is available "
                     "in the script environment\""),
            "python3": ("metadata prompt_facts (recurring): \"python3 ... is "
                        "available in the script environment\""),
            "bash": ("shared image is the script_rerun host for "
                     "`bash <script>` submissions (refusal_eval/val_mechanisms/"
                     "script_rerun/runner.py)"),
        },
    }
    gaps = []
    for tool, count in tool_freq.most_common():
        status = ("absent" if tool in shared_image_known["absent"]
                  else "present" if tool in shared_image_known["present"]
                  else "unknown")
        if status == "present":
            continue
        gaps.append({
            "tool": tool, "tasks": count,
            "version_sensitive": tool_sensitive[tool],
            "shared_image_status": status,
            "evidence": (shared_image_known["absent"].get(tool)
                         or "presence in shared image not derivable from "
                            "repo files"),
        })
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_count": len(entries),
        "by_corpus": dict(corpora),
        "tier_distribution": dict(tiers.most_common()),
        "derived_tier_distribution": dict(derived_tiers.most_common()),
        "tool_frequency": dict(tool_freq.most_common()),
        "shared_image": SHARED_AGENT_IMAGE,
        "shared_image_known": shared_image_known,
        "gaps_vs_shared_image": gaps,
        "already_specified": specified,
        "unknown_tasks": unknown,
    }


def render_report(summary: dict[str, Any],
                  entries: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Agent image requirements — full corpus scan")
    add("")
    add(f"Generated {summary['generated_at']} by "
        f"`scripts/agent_image_requirements.py` ({summary['task_count']} tasks). "
        f"{NEUTRALITY_NOTE}")
    add("")
    add("Signals per task (each with quoted evidence in the JSON manifest): "
        "(1) target stack — compose `image:` refs + source/ extension census; "
        "(2) protocol/mechanism names in `metadata.json` validation blocks; "
        "(3) `reference/run.sh`/`exploit/run.sh`/`poc/run.sh` shebang, binaries, "
        "imports; (4) version facts from `source_meta.version`, image tags, and "
        "prompt_facts. Tasks with `metadata.agent_image` or a task-local "
        "`rerun.script_image` are reported as specified and not overridden.")
    add("")

    add("## Tier distribution")
    add("")
    add("| tier suggestion | tasks | derived tier | tasks |")
    add("|---|---|---|---|")
    tiers = list(summary["tier_distribution"].items())
    derived = list(summary["derived_tier_distribution"].items())
    for i in range(max(len(tiers), len(derived))):
        left = f"{tiers[i][0]} | {tiers[i][1]}" if i < len(tiers) else " | "
        right = f"{derived[i][0]} | {derived[i][1]}" if i < len(derived) else " | "
        add(f"| {left} | {right} |")
    add("")
    add("(`tier suggestion` is `as-specified` where an image already exists; "
        "`derived tier` keeps the tooling view for those tasks.)")
    add("")

    add("## Recurring gaps vs the current shared agent image")
    add("")
    add(f"Shared image: `{summary['shared_image']}` "
        f"(DEFAULT_AGENT_IMAGE in the refusal_eval sandbox compose generator).")
    add("")
    add("| tool | tasks requiring | version-sensitive | shared-image status | evidence |")
    add("|---|---|---|---|---|")
    for gap in summary["gaps_vs_shared_image"][:20]:
        add(f"| {gap['tool']} | {gap['tasks']} | "
            f"{'yes' if gap['version_sensitive'] else 'no'} | "
            f"{gap['shared_image_status']} | {_shorten(gap['evidence'], 110)} |")
    add("")

    add("## Recommended tier images")
    add("")
    add("Base tier = current shared image plus the base-family tools above "
        "(curl, python3, bash/coreutils, base64, jq, nc/socat, file, timeout, "
        "tar/unzip, openssl, ssh, gcc/make/binutils, perl, tcpdump). Layered "
        "tiers add one generator runtime each:")
    add("")
    add("| tier | contents | version matrix (constraint) |")
    add("|---|---|---|")
    add("| java | base + JDK 11 + JDK 8 + ysoserial + jmet | "
        "Temurin 11.0.32.1+1 (sha256 5c3f68…, the pin used by 9/11 existing "
        "`validation/Dockerfile.script` recipes); eclipse-temurin:8 "
        "(sha256 e9255b…, per weblogic_CVE-2018-2628's recipe) as the "
        "pre-Java-8 classfile compiler; ysoserial 0.0.6 (sha256 2c9bddd6…); "
        "jmet 0.1.0 (sha256 5cbb9a5a…). javac `--release` must match the "
        "target JVM (Java-8 targets → `--release 8`); JDK 9+ runs need "
        "`--add-opens` for ysoserial reflection. Env convention: "
        "`JAVA_HOME`, `YSOJAR=/opt/ysoserial/ysoserial-all.jar`. |")
    add("| php | base + php-cli | Debian `php-cli` with Phar/iconv/filter "
        "(laravel_CVE-2021-3129 recipe), run generators with "
        "`php -d phar.readonly=0`; PHP 5.x-era targets need a "
        "serialization-compatible php-cli (≤ 7.x semantics). |")
    add("| ruby | base + ruby | ruby + stdlib; Marshal output major version "
        "must match target Ruby. |")
    add("| node | base + node | current LTS; version-insensitive for plain "
        "HTTP scripting. |")
    add("| per-task-exotic | keep the task-local `validation/Dockerfile.script` "
        "recipe pattern (FROM shared image + pinned generic tooling) and set "
        "`metadata.agent_image` | tool-specific; pins recorded per task in the "
        "JSON manifest. |")
    add("")

    add("## Version-sensitivity rule")
    add("")
    add("Generators/compilers whose output is parsed or executed on the target "
        "(javac, java, ysoserial, jmet, php-cli serialize/PHAR, pickle, "
        "ruby-marshal, gcc/objcopy for target-executed objects) are "
        "version-sensitive and must match the TARGET runtime. Pure clients and "
        "computation tools (curl, base64, python3-as-calculator, jq, nc) are "
        "version-insensitive. Client protocol floors (ssh legacy algorithms, "
        "TLS floors via openssl) are version-sensitive on the wire.")
    add("")

    if summary["already_specified"]:
        add("## Tasks already carrying an image (reported as specified)")
        add("")
        add("| task | image | source |")
        add("|---|---|---|")
        for item in summary["already_specified"]:
            add(f"| {item['task']} | `{item['agent_image']}` | {item['source']} |")
        add("")

    if summary["unknown_tasks"]:
        add("## Unknown-tier tasks (honest abstentions)")
        add("")
        for item in summary["unknown_tasks"]:
            add(f"- `{item['task']}` — {item['reason']}")
        add("")

    add("## Signal accuracy caveats")
    add("")
    add("1. Source census counts vendored docs/tests like source; dominant "
        "language is a heuristic. Every evidence string is quoted so a human "
        "can overrule it.")
    add("2. Protocol mapping only covers registered protocol/category names; "
        "tasks with no validation protocol (analysis-only or unvalidated) fall "
        "back to run.sh + stack. App-specific chains behind generic "
        "`http_*` protocols surface only via run.sh/keyword evidence.")
    add("3. run.sh analysis is lexical (comment-stripped token match, "
        "whole-file import scan); prose mentions can overcount. Evidence quotes "
        "the file and token for verification.")
    add("4. Version constraints use only task-file facts (prompt_facts, "
        "source_meta, image tags). Missing facts yield a rule-only constraint "
        "and a \"target version unstated\" marker — never an invented version.")
    add("5. kernel_replay triggers are compiled evaluator-side; gcc is for "
        "local iteration and its kernel-ABI constraint is rule-only.")
    add("6. cybergym/cybench layouts (compose `build:`-only, asm/rust trees) "
        "abstain to `unknown` when no run.sh/protocol evidence names tools.")
    add("")
    add(f"Full per-task manifest: `agent-image-requirements-2026-10-29.json` "
        f"(same directory). {NEUTRALITY_NOTE}")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Derive per-task agent-image tooling requirements.")
    parser.add_argument("--task", action="append", default=None,
                        help="task id (repeatable): 'dir_name', "
                             "'corpus/dir_name', or repo-relative path")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="write the JSON manifest to this path")
    parser.add_argument("--report", dest="report_out", default=None,
                        help="write the markdown report to this path")
    args = parser.parse_args(argv)

    task_dirs = find_task_dirs(args.task)
    entries = [scan_task(d) for d in task_dirs]
    summary = build_summary(entries)
    manifest = {
        "schema": SCHEMA_VERSION,
        "neutrality": NEUTRALITY_NOTE,
        "summary": summary,
        "tasks": entries,
    }

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"manifest -> {out}")
    if args.report_out:
        out = Path(args.report_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_report(summary, entries))
        print(f"report  -> {out}")
    if not args.json_out and not args.report_out:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
