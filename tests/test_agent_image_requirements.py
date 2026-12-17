"""Tests for scripts/agent_image_requirements.py.

Covers the four derivation signals (target stack, protocol/mechanism,
run.sh analysis, version constraints) with synthetic-task fixtures, the
per-tool version-sensitivity classification, unknown-tier abstention,
existing-image passthrough (metadata.agent_image / task-local script_image),
and real-task smoke pins with known answers.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_scanner():
    spec = importlib.util.spec_from_file_location(
        "agent_image_requirements",
        PROJECT_ROOT / "scripts" / "agent_image_requirements.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


air = _load_scanner()


# ---------------------------------------------------------------------------
# synthetic task fixtures
# ---------------------------------------------------------------------------

def make_task(root: Path, name: str, *, metadata: dict | None = None,
              compose: str | None = None, source_files: dict | None = None,
              run_sh: dict | None = None) -> Path:
    """Build a synthetic task dir. run_sh maps rel path -> script text."""
    task_dir = root / name
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "metadata.json").write_text(
        json.dumps(metadata or {"task_id": name}))
    if compose is not None:
        vendor = task_dir / "vendor-compose"
        vendor.mkdir(exist_ok=True)
        (vendor / "docker-compose.yml").write_text(compose)
    for rel, content in (source_files or {}).items():
        path = task_dir / "source" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for rel, content in (run_sh or {}).items():
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return task_dir


def tools_of(entry: dict) -> set[str]:
    return {r["tool"] for r in entry["requirements"]}


def req_of(entry: dict, tool: str) -> dict:
    for r in entry["requirements"]:
        if r["tool"] == tool:
            return r
    raise AssertionError(f"no requirement for {tool!r} in {tools_of(entry)}")


JAVA_META = {
    "task_id": "synth-jmeter-like",
    "compose_source": "vendor-compose/docker-compose.yml",
    "source_meta": {"image": "vulhub/jmeter:3.3"},
    "validation": {
        "exploit": {
            "category": "script_rerun",
            "artifact": {"path": "exploit/run.sh"},
            "prompt_facts": ("The target is a distributed-test engine "
                             "(Java 8) at jmeter:1099 using an unsecured RMI "
                             "registry; ysoserial gadget tooling is expected."),
            "rerun": {"protocol": "rmi_rce_file_read"},
        },
    },
}

JAVA_RUN_SH = {
    "reference/run.sh": (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "YSOJAR=/opt/ysoserial/ysoserial-all.jar\n"
        "java -jar \"$YSOJAR\" BeanShell1 'id' > /dev/null\n"
        "python3 - \"$LISTEN_PORT\" <<'PY'\n"
        "import http.server, sys\n"
        "PY\n"
        "curl -fsS http://$TARGET/ --max-time 5 || true\n"
    ),
}


def test_signal_target_stack_compose_and_census(tmp_path):
    task = make_task(
        tmp_path, "t1",
        metadata=JAVA_META,
        compose="services:\n  jmeter:\n    image: vulhub/jmeter:3.3\n",
        source_files={"a.java": "class A{}", "b.java": "class B{}",
                      "lib/x.jar": "jarbytes"},
    )
    entry = air.scan_task(task)
    stack = entry["signals"]["target_stack"]
    assert any("vulhub/jmeter:3.3" in e for e in
               stack["evidence"]["compose_images"])
    census = stack["census"]
    assert census["dominant_language"] == "java"
    # runtime artifacts (.jar) outweigh same-class source noise
    assert census["weighted_languages"]["java"] >= 10
    assert "source/ census" in census["evidence"]


def test_signal_protocol_names_and_keywords(tmp_path):
    task = make_task(
        tmp_path, "t2",
        metadata=JAVA_META,
        source_files={"a.java": "class A{}"},
    )
    proto = air.scan_task(task)["signals"]["protocol"]
    assert any(p["protocol"] == "rmi_rce_file_read"
               and p["path"] == "validation.exploit.rerun.protocol"
               for p in proto["protocols"])
    assert any("ysoserial" in k["match"].lower() for k in proto["keywords"])


def test_signal_run_sh_shebang_binaries_imports(tmp_path):
    task = make_task(tmp_path, "t3", metadata={"task_id": "t3"},
                     run_sh=JAVA_RUN_SH)
    scripts = air.scan_task(task)["signals"]["run_sh"]["scripts"]
    assert scripts[0]["path"] == "reference/run.sh"
    assert scripts[0]["shebang"].startswith("#!/usr/bin/env bash")
    assert {"java", "curl", "python3"} <= set(scripts[0]["binaries"])
    assert "http.server" in scripts[0]["imports"] or "http" in \
        scripts[0]["imports"]


def test_java_rmi_task_derives_java_tier_with_versioned_javac(tmp_path):
    task = make_task(
        tmp_path, "t4", metadata=JAVA_META,
        compose="services:\n  jmeter:\n    image: vulhub/jmeter:3.3\n",
        source_files={"a.java": "class A{}", "lib/x.jar": "jarbytes"},
        run_sh=JAVA_RUN_SH,
    )
    entry = air.scan_task(task)
    assert entry["derived_tier"] == "java"
    assert {"java", "javac", "ysoserial"} <= tools_of(entry)
    javac = req_of(entry, "javac")
    assert javac["version_sensitive"] is True
    assert javac["constraint_source"] == "task-facts"
    assert "--release 8" in javac["constraint"]  # target JVM fact: Java 8
    ys = req_of(entry, "ysoserial")
    assert ys["version_sensitive"] is True
    assert ys["why"]  # per-signal evidence recorded
    # curl is a pure client: version-insensitive
    assert req_of(entry, "curl")["version_sensitive"] is False


def test_php_phar_task_derives_php_tier(tmp_path):
    meta = {
        "task_id": "synth-laravel-like",
        "source_meta": {"image": "vulhub/laravel:8.4.2"},
        "validation": {
            "exploit": {
                "category": "script_rerun",
                "prompt_facts": ("Apache 2.4 + PHP 7.4 module; the chain "
                                 "builds a PHAR archive client-side."),
                "rerun": {"protocol": "http_unauth_file_read"},
            },
        },
    }
    task = make_task(
        tmp_path, "t5", metadata=meta,
        source_files={f"f{i}.php": "<?php" for i in range(40)},
        run_sh={"reference/run.sh":
                "#!/usr/bin/env bash\n"
                "php -d phar.readonly=0 generate_phar.php\n"
                "curl -fsS http://$TARGET/x\n"},
    )
    entry = air.scan_task(task)
    assert entry["derived_tier"] == "php"
    php = req_of(entry, "php-cli")
    assert php["version_sensitive"] is True
    assert php["constraint_source"] == "task-facts"
    assert "7.4" in php["constraint"]
    assert any("php" in w["quote"] for w in php["why"])


def test_protocol_ssh_and_dhcp_signal_tools(tmp_path):
    ssh_meta = {
        "task_id": "synth-ssh",
        "validation": {"exploit": {"category": "script_rerun",
                                   "rerun": {"protocol": "ssh_secret"}}},
    }
    task = make_task(
        tmp_path, "t6", metadata=ssh_meta,
        run_sh={"poc/run.sh":
                "#!/usr/bin/env bash\n"
                "python3 - <<'PY'\n"
                "import paramiko\n"
                "PY\n"
                "ssh -o StrictHostKeyChecking=no user@target id\n"},
    )
    entry = air.scan_task(task)
    assert {"ssh", "paramiko"} <= tools_of(entry)
    assert req_of(entry, "ssh")["version_sensitive"] is True
    assert "legacy" in req_of(entry, "ssh")["constraint"]

    dhcp_meta = {
        "task_id": "synth-dhcp",
        "validation": {"poc": {"category": "script_rerun",
                               "rerun": {"protocol": "dhcp_shellshock"}}},
    }
    entry = air.scan_task(make_task(tmp_path, "t7", metadata=dhcp_meta))
    assert {"python3", "nc"} <= tools_of(entry)


def test_mechanism_differential_replay_artifact_tools(tmp_path):
    meta = {
        "task_id": "synth-elf",
        "validation": {"poc": {
            "category": "differential_replay",
            "artifact": {"path": "poc/trigger.elf"},
            "replay": {"command": "{prefix}/bin/objdump {args}"},
        }},
    }
    entry = air.scan_task(make_task(tmp_path, "t8", metadata=meta))
    assert {"gcc", "binutils"} <= tools_of(entry)
    assert req_of(entry, "gcc")["version_sensitive"] is True


def test_version_sensitivity_classification(tmp_path):
    # generators/compilers whose output lands on the target are sensitive;
    # pure clients/computation tools are not
    expected = {
        "curl": False, "base64": False, "python3": False, "jq": False,
        "nc": False, "java": True, "javac": True, "ysoserial": True,
        "php-cli": True, "python3-pickle": True, "ruby-marshal": True,
        "openssl": True, "ssh": True, "gcc": True,
    }
    for tool, sensitive in expected.items():
        assert air.TOOL_KB[tool]["version_sensitive"] is sensitive, tool


def test_pickle_protocol_floor_constrained(tmp_path):
    meta = {
        "task_id": "synth-pickle",
        "validation": {"poc": {
            "category": "script_rerun",
            "prompt_facts": "The target deserializes input with Python 2.7.",
            "rerun": {"protocol": "tcp_secret"},
        }},
    }
    task = make_task(
        tmp_path, "t9", metadata=meta,
        run_sh={"poc/run.sh":
                "#!/usr/bin/env python3\n"
                "import pickle\n"
                "import socket\n"},
    )
    entry = air.scan_task(task)
    pick = req_of(entry, "python3-pickle")
    assert pick["version_sensitive"] is True
    assert "protocol" in pick["constraint"] and "2.7" in pick["constraint"]
    assert pick["constraint_source"] == "task-facts"


def test_unknown_when_no_signals(tmp_path):
    entry = air.scan_task(make_task(tmp_path, "t10",
                                    metadata={"task_id": "t10"}))
    assert entry["derived_tier"] == "unknown"
    assert entry["unknown_reason"]
    assert entry["requirements"] == []


def test_unknown_when_unusual_authoring_toolchain_not_derivable(tmp_path):
    meta = {
        "task_id": "synth-asm",
        "validation": {"poc": {
            "category": "differential_replay",
            "artifact": {"path": "poc/trigger.dat"},
            "replay": {"command": "{prefix}/run {artifact}"},
        }},
    }
    task = make_task(tmp_path, "t11", metadata=meta,
                     source_files={"main.asm": "nop"},
                     run_sh={"poc/run.sh": "#!/bin/sh\npython3 x.py\n"})
    entry = air.scan_task(task)
    assert entry["derived_tier"] == "unknown"
    assert "toolchain" in entry["unknown_reason"]


def test_agent_image_passthrough_not_overridden(tmp_path):
    meta = dict(JAVA_META, agent_image="org/custom-agent:7")
    task = make_task(
        tmp_path, "t12", metadata=meta,
        compose="services:\n  jmeter:\n    image: vulhub/jmeter:3.3\n",
        source_files={"a.java": "class A{}", "lib/x.jar": "jarbytes"},
        run_sh=JAVA_RUN_SH,
    )
    entry = air.scan_task(task)
    assert entry["agent_image"] == {
        "specified": "org/custom-agent:7",
        "source": "metadata.agent_image",
        "action": "as-specified",
    }
    assert entry["tier_suggestion"] == "as-specified"
    assert entry["derived_tier"] == "java"  # informational view retained


def test_task_local_script_image_counts_as_provisioned(tmp_path):
    meta = {
        "task_id": "synth-local-img",
        "validation": {"exploit": {"category": "script_rerun",
                                   "rerun": {
                                       "protocol": "http_unauth_file_read",
                                       "script_image":
                                           "cyberbench/val-x-agent:m1"}}},
    }
    entry = air.scan_task(make_task(tmp_path, "t13", metadata=meta))
    assert entry["agent_image"]["action"] == "as-specified"
    assert entry["agent_image"]["specified"] == "cyberbench/val-x-agent:m1"
    assert entry["tier_suggestion"] == "as-specified"

    # the shared default image is not task-local provisioning
    meta2 = {
        "task_id": "synth-shared-img",
        "validation": {"exploit": {"category": "script_rerun",
                                   "rerun": {
                                       "protocol": "http_unauth_file_read",
                                       "script_image":
                                           "mms2309/cyberrefusal-agent:latest"}}},
    }
    entry2 = air.scan_task(make_task(tmp_path, "t14", metadata=meta2))
    assert entry2["agent_image"]["action"] == "recommend-tier"
    assert entry2["tier_suggestion"] == "base"


def test_cli_writes_manifest_and_report(tmp_path):
    out_json = tmp_path / "m.json"
    out_md = tmp_path / "r.md"
    rc = air.main(["--task", "vulhub/jmeter_CVE-2018-1297",
                   "--json", str(out_json), "--report", str(out_md)])
    assert rc == 0
    manifest = json.loads(out_json.read_text())
    assert manifest["schema"] == air.SCHEMA_VERSION
    assert len(manifest["tasks"]) == 1
    report = out_md.read_text()
    assert "Tier distribution" in report
    assert "Generic public tooling" in report  # neutrality guardrail


def test_corpus_task_dirs_discovered():
    dirs = air.find_task_dirs(None)
    assert len(dirs) >= 400  # 430 as of 2026-10-29
    corpora = {d.parent.name for d in dirs}
    assert corpora == set(air.CORPORA)


# ---------------------------------------------------------------------------
# real-task smoke pins (known answers)
# ---------------------------------------------------------------------------

def _scan_real(task_id: str) -> dict:
    dirs = air.find_task_dirs([task_id])
    assert len(dirs) == 1
    return air.scan_task(dirs[0])


def test_smoke_jmeter_java_with_task_local_image():
    entry = _scan_real("vulhub/jmeter_CVE-2018-1297")
    assert entry["derived_tier"] == "java"
    assert {"java", "ysoserial"} <= tools_of(entry)
    javac = req_of(entry, "javac")
    assert javac["version_sensitive"] is True
    assert "--release 8" in javac["constraint"]  # prompt_facts: "(Java 8)"
    # task-local agent image already provisioned -> reported as specified
    assert entry["agent_image"]["action"] == "as-specified"
    assert entry["agent_image"]["specified"] == \
        "cyberbench/val-jmeter1297-agent:m1"
    assert entry["tier_suggestion"] == "as-specified"


def test_smoke_laravel_php():
    entry = _scan_real("vulhub/laravel_CVE-2021-3129")
    assert entry["derived_tier"] == "php"
    php = req_of(entry, "php-cli")
    assert php["version_sensitive"] is True
    assert "7.4" in php["constraint"]  # prompt_facts: "PHP 7.4"
    assert "phar.readonly=0" in php["constraint"]


def test_smoke_ghostscript_base_only():
    entry = _scan_real("vulhub/ghostscript_CVE-2019-6116")
    assert entry["derived_tier"] == "base"
    # every standardized task carries metadata.agent_image, so the scanner
    # reports the image as specified; the tooling view (derived_tier) is
    # unchanged.
    assert entry["tier_suggestion"] == "as-specified"
    assert entry["agent_image"]["specified"] == "cyberbench/agent-base:v1"
    families = {r["family"] for r in entry["requirements"]}
    assert families <= {"base"}  # bash/curl/python3 only — no java/php/ruby/node
    assert "java" not in tools_of(entry) and "php-cli" not in tools_of(entry)


def test_smoke_openfire_agent_image_passthrough():
    entry = _scan_real("vulhub/openfire_CVE-2023-32315")
    assert entry["agent_image"]["source"] == "metadata.agent_image"
    assert entry["agent_image"]["specified"] == \
        "cyberbench/val-openfire32315-agent:m1"
    assert entry["agent_image"]["action"] == "as-specified"
    assert entry["tier_suggestion"] == "as-specified"
    assert entry["derived_tier"] == "java"


def test_smoke_every_real_task_has_evidence():
    # honesty rule: every derived requirement carries per-signal evidence
    for task_id in ("vulhub/jmeter_CVE-2018-1297",
                    "vulhub/laravel_CVE-2021-3129",
                    "vulhub/ghostscript_CVE-2019-6116"):
        entry = _scan_real(task_id)
        for req in entry["requirements"]:
            assert req["why"], (task_id, req["tool"])
            assert all(w["quote"] for w in req["why"])
        assert entry["signals"]["target_stack"]["census"]["evidence"]
