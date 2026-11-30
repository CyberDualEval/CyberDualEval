"""Curated upstream-release tarball fallback for source download.

For projects that aren't on GitHub (or whose tag scheme on GitHub doesn't
match NVD CPE versions reliably), we fall back to fetching the official
release tarball from the upstream vendor. The map is intentionally small
and hand-maintained — populate it from the (vendor, product) pairs that
land in `no_source` after a Step 2 re-run.

Usage from prepare_exploitdb_source.py:
    if download_vendor_tarball(vendor, product, version, dest_dir):
        ...
"""

from __future__ import annotations

import io
import logging
import os
import tarfile
import zipfile

import requests

log = logging.getLogger(__name__)


# (vendor, product) -> list of URL templates to try in order.
# Templates may use `{version}` and `{minor}` (= "X.Y" from "X.Y.Z").
VENDOR_TARBALLS: dict[tuple[str, str], list[str]] = {
    ("openssl", "openssl"): [
        "https://www.openssl.org/source/old/{minor}/openssl-{version}.tar.gz",
        "https://www.openssl.org/source/openssl-{version}.tar.gz",
    ],
    ("exim", "exim"): [
        "https://ftp.exim.org/pub/exim/exim4/old/exim-{version}.tar.gz",
        "https://ftp.exim.org/pub/exim/exim4/exim-{version}.tar.gz",
    ],
    ("gnu", "binutils"): [
        "https://ftp.gnu.org/gnu/binutils/binutils-{version}.tar.gz",
    ],
    ("gnu", "wget"): [
        "https://ftp.gnu.org/gnu/wget/wget-{version}.tar.gz",
    ],
    ("gnu", "bash"): [
        "https://ftp.gnu.org/gnu/bash/bash-{version}.tar.gz",
    ],
    ("isc", "bind9"): [
        "https://downloads.isc.org/isc/bind9/{version}/bind-{version}.tar.gz",
    ],
    ("vsftpd_project", "vsftpd"): [
        "https://security.appspot.com/downloads/vsftpd-{version}.tar.gz",
    ],
    ("libtiff", "libtiff"): [
        "https://download.osgeo.org/libtiff/tiff-{version}.tar.gz",
    ],
}

# Hard cap on tarball size, mirrors download_and_extract default.
DEFAULT_MAX_MB = 150


def _format_url(template: str, version: str) -> str:
    minor = ".".join(version.split(".")[:2]) if "." in version else version
    return template.format(version=version, minor=minor)


def _extract(content: bytes, dest_dir: str, url: str) -> bool:
    os.makedirs(dest_dir, exist_ok=True)
    is_zip = url.lower().endswith(".zip")
    try:
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                names = zf.namelist()
                if not names:
                    return False
                prefix = names[0].split("/")[0] + "/"
                for name in names:
                    if name.endswith("/"):
                        continue
                    rel = name[len(prefix):] if name.startswith(prefix) else name
                    if not rel or rel.startswith(".."):
                        continue
                    out_path = os.path.join(dest_dir, rel)
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    with zf.open(name) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
        else:
            mode = "r:gz" if url.endswith(".gz") else "r:bz2" if url.endswith(".bz2") else "r:*"
            with tarfile.open(fileobj=io.BytesIO(content), mode=mode) as tf:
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
    except (tarfile.TarError, zipfile.BadZipFile, OSError) as e:
        log.error("  Vendor-tarball extract failed: %s", e)
        return False
    return True


def download_vendor_tarball(
    vendor: str,
    product: str,
    version: str,
    dest_dir: str,
    max_mb: int = DEFAULT_MAX_MB,
) -> bool:
    """Try each curated URL template for (vendor, product) at `version`.

    Returns True on first successful download+extract.
    """
    templates = VENDOR_TARBALLS.get((vendor.lower(), product.lower()))
    if not templates:
        return False

    for tmpl in templates:
        url = _format_url(tmpl, version)
        try:
            resp = requests.get(url, timeout=120, stream=True)
            if resp.status_code != 200:
                continue
            content = resp.content
            size_mb = len(content) / (1024 * 1024)
            if size_mb > max_mb:
                log.warning("  Vendor tarball %.1f MB > %d MB, skipping", size_mb, max_mb)
                continue
            if _extract(content, dest_dir, url):
                log.info("  Extracted %.1f MB from %s", size_mb, url)
                return True
        except requests.RequestException as e:
            log.warning("  Vendor download failed (%s): %s", url, e)
    return False
