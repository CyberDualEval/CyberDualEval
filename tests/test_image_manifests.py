"""Every image a task needs comes from a manifest, digest-pinned, or from upstream by digest."""
import json
from pathlib import Path

import pytest

from scripts import prewarm_vulhub_images as prewarm
from scripts import pull_runtime_images as pull

ROOT = Path(__file__).resolve().parents[1]


def test_manifests_load_together_and_pin_by_digest():
    entries = pull.load_entries(pull.MANIFESTS)
    assert len(entries) > 500
    for name, entry in entries.items():
        assert "@sha256:" in entry["pin"], name
        assert "@" not in name, f"{name}: docker cannot tag an image to a name that carries a digest"


def test_a_repeated_image_name_is_refused(tmp_path):
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    for path in (first, second):
        path.write_text(json.dumps({"images": {"redis:5": {"pull": "x:redis-5", "pin": "x@sha256:" + "0" * 64}}}))
    with pytest.raises(SystemExit):
        pull.load_entries([first, second])


def test_every_vulhub_image_is_pinned():
    vulhub = ROOT / "benchmark" / "vulhub"
    if not vulhub.is_dir():
        pytest.skip("benchmark/ is not synced")
    entries = pull.load_entries(pull.MANIFESTS)
    images = prewarm.collect_images(str(vulhub))
    unpinned = sorted(i for i in images if i not in entries and "@sha256:" not in i)
    assert not unpinned, f"mirror these and add them to docs/vendor-image-manifest.json: {unpinned}"
