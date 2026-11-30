"""Synthetic acquisition-gate tests; never acquire or execute benchmark source."""
import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def prepare():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("prepare_vulhub_gate_test", scripts / "prepare_vulhub.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(scripts))
        sys.modules.pop("prepare_vulhub_gate_test", None)


@pytest.mark.parametrize("content", [b"", b" \t\r\n", b" " * (64 * 1024) + b"valid later"])
def test_empty_or_whitespace_prefix_rejected(prepare, tmp_path, content):
    (tmp_path / "index.html").write_bytes(content)
    assert not prepare._has_readable_source(str(tmp_path))


def test_valid_regular_source_accepted(prepare, tmp_path):
    (tmp_path / "index.html").write_text("<p>example</p>\n")
    assert prepare._has_readable_source(str(tmp_path))


def test_symlink_not_counted(prepare, tmp_path):
    target = tmp_path / "data.bin"
    target.write_text("source-shaped data")
    (tmp_path / "linked.py").symlink_to(target)
    (tmp_path / "broken.py").symlink_to(tmp_path / "missing")
    assert not prepare._has_readable_source(str(tmp_path))


def test_missing_directory_and_extension_only_directory_rejected(prepare, tmp_path):
    assert not prepare._has_readable_source(str(tmp_path / "missing"))
    (tmp_path / "fake.py").mkdir()
    assert not prepare._has_readable_source(str(tmp_path))


def test_unreadable_candidate_does_not_hide_valid_source(prepare, tmp_path, monkeypatch):
    (tmp_path / "denied.py").write_text("denied")
    (tmp_path / "valid.py").write_text("pass\n")
    original = prepare.os.stat

    def stat_with_denial(path, **kwargs):
        if str(path).endswith("denied.py"):
            raise PermissionError("synthetic")
        return original(path, **kwargs)

    monkeypatch.setattr(prepare.os, "stat", stat_with_denial)
    assert prepare._has_readable_source(str(tmp_path))


def test_owncloud_known_path_is_application_not_apache_placeholder(prepare):
    assert prepare.get_paths("owncloud") == ["/var/www/owncloud"]


def test_saltstack_known_path_is_salt_package_not_usr_utilities(prepare):
    assert prepare.get_paths("saltstack") == ["/usr/local/lib/python3.7/site-packages/salt"]


def test_jetty_demo_alone_cannot_satisfy_source_acquisition(prepare, tmp_path, monkeypatch):
    from types import SimpleNamespace
    bind = tmp_path / "demo"
    bind.mkdir()
    (bind / "index.html").write_text("demo")
    destination = tmp_path / "source"
    candidate = SimpleNamespace(product="jetty", cve="CVE-2021-34429", compose_path="toy")
    monkeypatch.setattr(prepare, "_compose_primary_image", lambda *_: "vulhub/jetty:9.4.40")
    monkeypatch.setattr(prepare, "_find_bindmount_source", lambda *_: str(bind))
    monkeypatch.setattr(prepare, "download_and_extract", lambda *_args, **_kwargs: False)
    result = prepare.acquire_source(candidate, str(destination), None, None, None, "both", {}, "unused", {}, "unused", 0)
    assert result is None
    assert not destination.exists() or not list(destination.iterdir())


def test_jetty_override_preserves_demo_and_adds_pinned_implementation(prepare, tmp_path, monkeypatch):
    from types import SimpleNamespace
    bind = tmp_path / "demo"
    bind.mkdir()
    (bind / "index.html").write_text("demo")
    destination = tmp_path / "source"
    candidate = SimpleNamespace(product="jetty", cve="CVE-2021-34429", compose_path="toy")
    monkeypatch.setattr(prepare, "_compose_primary_image", lambda *_: "vulhub/jetty:9.4.40")
    monkeypatch.setattr(prepare, "_find_bindmount_source", lambda *_: str(bind))
    def fake_download(repo, commit, target, *_args, **_kwargs):
        assert repo == "jetty/jetty.project" and commit == "b881a572662e1943a14ae12e7e1207989f218b74"
        for path in ("jetty-http/src/main/java/org/eclipse/jetty/http/HttpURI.java",
                     "jetty-server/src/main/java/org/eclipse/jetty/server/handler/ContextHandler.java"):
            file = Path(target) / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("synthetic source fixture")
        return True
    monkeypatch.setattr(prepare, "download_and_extract", fake_download)
    result = prepare.acquire_source(candidate, str(destination), None, None, None, "both", {}, "unused", {}, "unused", 0)
    assert result[0] == "verified-release-plus-bindmount"
    assert (destination / "index.html").read_text() == "demo"
