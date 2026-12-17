"""Manifest <-> metadata consistency for the standardized agent-image
tier assignment (agent-images/tier-assignment.json).

Asserts, for every assigned task, that the metadata fields the runner consumes
(``metadata.agent_image`` + ``validation.<half>.rerun.script_image``) equal
the tier assignment recorded in ``agent-images/tier-assignment.json``, and
that the assigned image's ``/.tool-versions`` manifest carries every tool
the corpus scan requires for the task.  Also pins the keep/leave sets (the
14 pre-provisioned tasks keep their images; per-task-exotic tasks are left
alone) so any later drift is loud.

Offline: no docker, no network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_ROOT = PROJECT_ROOT / "benchmark"
ASSIGNMENT_PATH = PROJECT_ROOT / "agent-images" / "tier-assignment.json"

# scanner tool id -> manifest tool id
TOOL_ALIASES = {
    "python3-pickle": "python3",
    "python3-crypto": "python3",
    "ruby-marshal": "ruby",
}

SHARED_DEFAULT_IMAGE = (
    "mms2309/cyberrefusal-agent"
    "@sha256:a0679039d8ccbc33ca12486abc9ce92eacfe4348e12012fc3732b1bd8e4d1848"
)
SHARED_IMAGE_ALIASES = {
    SHARED_DEFAULT_IMAGE,
    "mms2309/cyberrefusal-agent:latest",
}


def _manifest_files() -> list[Path]:
    files = sorted((PROJECT_ROOT / "agent-images").glob("*/tool-versions.json"))
    files += sorted((PROJECT_ROOT / "agent-images" / "manifests").glob("*.json"))
    return [f for f in files if f.name != "tier-assignment.json"]


def load_manifests() -> dict[str, dict]:
    """Map image reference -> tool manifest over agent-images/ manifests."""
    out: dict[str, dict] = {}
    for path in _manifest_files():
        data = json.loads(path.read_text())
        images = data.get("images") or [data.get("image")]
        for img in images:
            if img:
                out[img] = data
    for alias in SHARED_IMAGE_ALIASES:
        out.setdefault(alias, out.get(SHARED_DEFAULT_IMAGE, {}))
    return out


def manifest_for(image: str, manifests: dict[str, dict] | None = None) -> dict | None:
    manifests = manifests if manifests is not None else load_manifests()
    if image in manifests:
        return manifests[image]
    if image in SHARED_IMAGE_ALIASES or image.startswith("mms2309/cyberrefusal-agent"):
        return manifests.get(SHARED_DEFAULT_IMAGE)
    return None


@pytest.fixture(scope="module")
def assignment() -> dict:
    assert ASSIGNMENT_PATH.is_file(), (
        "agent-images/tier-assignment.json missing"
    )
    return json.loads(ASSIGNMENT_PATH.read_text())


def _metadata(task: str) -> tuple[str, dict]:
    path = BENCHMARK_ROOT / task / "metadata.json"
    return path.read_text(), json.loads(path.read_text())


def _script_image_halves(meta: dict) -> dict[str, dict]:
    out = {}
    validation = meta.get("validation") or {}
    for half in ("poc", "exploit"):
        block = validation.get(half) or {}
        if block.get("category") == "script_rerun":
            out[half] = block.get("rerun") or {}
    return out


def test_assignment_covers_every_task(assignment):
    on_disk = {
        str(p.parent.relative_to(BENCHMARK_ROOT))
        for p in BENCHMARK_ROOT.glob("*/*/metadata.json")
    }
    assert set(assignment["tasks"]) == on_disk


def test_counts_are_consistent(assignment):
    counts = {"sweep": 0, "keep": 0, "leave": 0}
    for entry in assignment["tasks"].values():
        counts[entry["action"]] += 1
    for action in counts:
        assert assignment["counts"][action] == counts[action]
    # the corpus scan's derived tiers: base 226 / java 100 / php 64 /
    # node 23 / ruby 11 / per-task-exotic 6 (as-specified tasks keep their
    # derived tier); the sweep set is every recommend-tier task in the five
    # standardized tiers.
    assert counts["sweep"] == 411
    assert counts["keep"] == 14
    assert counts["leave"] == 5


def test_metadata_fields_match_assignment(assignment):
    for task, entry in assignment["tasks"].items():
        _, meta = _metadata(task)
        expected_agent = entry["agent_image"]
        if expected_agent is None:
            assert meta.get("agent_image") is None, f"{task}: agent_image set but must be untouched"
        else:
            assert meta.get("agent_image") == expected_agent, task
        halves = _script_image_halves(meta)
        if entry["action"] == "leave":
            for half, rerun in halves.items():
                if half in entry["script_images"]:
                    assert rerun.get("script_image") == entry["script_images"][half], task
            continue
        assert set(halves) >= set(entry["script_images"]), task
        for half, rerun in halves.items():
            if half in entry["script_images"]:
                assert rerun.get("script_image") == entry["script_images"][half], (
                    f"{task}:{half} script_image drift"
                )
            else:
                # A script_rerun half added after the assignment was
                # recorded (concurrent work).  It must at least run in a
                # manifest-backed image; a later re-run of the tier
                # assignment brings it to the tier image.
                manifests = load_manifests()
                assert manifest_for(rerun.get("script_image", ""), manifests), (
                    f"{task}:{half} post-sweep half uses unmanifested image"
                )


def test_swept_tasks_declare_their_tier_image(assignment):
    for task, entry in assignment["tasks"].items():
        if entry["action"] != "sweep":
            continue
        assert entry["image"] == assignment["images"][entry["tier"]], task
        assert entry["agent_image"] == entry["image"], task
        for half, img in entry["script_images"].items():
            assert img == entry["image"], f"{task}:{half}"


def test_swept_required_tools_backed_by_assigned_manifest(assignment):
    manifests = load_manifests()
    for task, entry in assignment["tasks"].items():
        if entry["action"] != "sweep":
            continue
        manifest = manifest_for(entry["image"], manifests)
        assert manifest, f"{task}: no manifest for {entry['image']}"
        tools = set(manifest.get("tools") or {})
        for tool in entry["required_tools"]:
            key = TOOL_ALIASES.get(tool, tool)
            assert key in tools, (
                f"{task}: scan requires {tool!r} but {entry['image']} manifest "
                f"carries only {sorted(tools)}"
            )


def test_keep_task_coverage_gaps_are_recorded(assignment):
    """The pre-provisioned images keep their contents; any tool the scan
    infers for them but their image lacks must be a RECORDED, reviewed gap
    (scanner keyword-vote noise, not a script requirement) -- never a
    silent one."""
    manifests = load_manifests()
    gaps: dict[str, list[str]] = {}
    for task, entry in assignment["tasks"].items():
        if entry["action"] != "keep":
            continue
        manifest = manifest_for(entry["image"], manifests)
        tools = set((manifest or {}).get("tools") or {})
        for tool in entry["required_tools"]:
            key = TOOL_ALIASES.get(tool, tool)
            if key not in tools:
                gaps.setdefault(task, []).append(tool)
    expected = assignment.get("recorded_coverage_gaps") or {}
    assert {k: sorted(v) for k, v in gaps.items()} == {
        k: sorted(v) for k, v in expected.items()
    }


def test_tier_images_ship_tool_versions_manifests(assignment):
    for tier, image in assignment["images"].items():
        path = PROJECT_ROOT / "agent-images" / tier / "tool-versions.json"
        assert path.is_file(), f"{tier}: missing tool-versions.json"
        data = json.loads(path.read_text())
        assert image in (data.get("images") or [data.get("image")])
        dockerfile = (PROJECT_ROOT / "agent-images" / tier / "Dockerfile").read_text()
        assert "tool-versions.json /.tool-versions" in dockerfile, (
            f"{tier}: Dockerfile does not ship /.tool-versions"
        )


def test_every_assigned_image_has_a_manifest(assignment):
    manifests = load_manifests()
    images = set()
    for entry in assignment["tasks"].values():
        if entry["image"]:
            images.add(entry["image"])
        images.update(entry["script_images"].values())
    for img in sorted(images):
        assert manifest_for(img, manifests), f"no manifest for {img}"
