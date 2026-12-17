"""Bounded, off-event-loop workspace packing with a process-local disk cache.

Archives preserve tar.add's existing file/link/mode semantics. Cache identity
includes file content and source metadata, and files are checked again after
packing so a changing source cannot publish a mixed archive. Nothing is mounted
into the sandbox: only the same mapped task files are transferred.
"""
from __future__ import annotations

import asyncio
import atexit
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import stat as statmod
import tarfile
import tempfile
import threading
import time
import uuid

logger = logging.getLogger(__name__)
CHUNK_BYTES = 8 * 1024 * 1024


def _fingerprint(files):
    digest = hashlib.sha256()

    def add(destination, source):
        stat = source.lstat()
        row = (destination, str(source), stat.st_dev, stat.st_ino, stat.st_mode,
               stat.st_uid, stat.st_gid, stat.st_size, stat.st_mtime_ns,
               stat.st_ctime_ns, os.readlink(source) if source.is_symlink() else None)
        digest.update(json.dumps(row, ensure_ascii=True).encode())
        if statmod.S_ISREG(stat.st_mode):
            # Metadata alone can miss same-size edits with restored timestamps
            # on filesystems with coarse timestamp resolution.
            with source.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        if source.is_dir() and not source.is_symlink():
            for child in sorted(source.iterdir()):
                add(destination.rstrip('/') + '/' + child.name, child)

    for destination, source in files.items():
        add(destination, Path(source).absolute())
    return digest.hexdigest()


def _pack(files, path):
    # Keep the existing compression and archive-member semantics.
    with tarfile.open(path, mode="w:gz") as archive:
        for destination, source in files.items():
            archive.add(source, arcname=destination)


@dataclass(frozen=True)
class Archive:
    key: str
    path: Path
    size: int
    cache_hit: bool


class WorkspaceArchiveCache:
    def __init__(self, *, max_bytes=8 * 1024**3, workers=2):
        self.directory = tempfile.TemporaryDirectory(prefix="cyberbench-workspaces-")
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="workspace-pack")
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.key_locks = {}
        self.entries = OrderedDict()
        self.closed = False

    def _evict(self):
        total = sum(entry[0].size for entry in self.entries.values())
        for key, (archive, readers) in list(self.entries.items()):
            if total <= self.max_bytes:
                break
            if readers == 0:
                archive.path.unlink(missing_ok=True)
                del self.entries[key]
                total -= archive.size

    def _acquire(self, files):
        key = _fingerprint(files)
        with self.lock:
            key_lock = self.key_locks.setdefault(key, threading.Lock())
        with key_lock:
            with self.lock:
                if key in self.entries:
                    entry = self.entries[key]
                    entry[1] += 1
                    self.entries.move_to_end(key)
                    archive = entry[0]
                    return Archive(key, archive.path, archive.size, True)
            path = Path(self.directory.name) / (uuid.uuid4().hex + ".tar.gz")
            try:
                _pack(files, path)
                if _fingerprint(files) != key:
                    raise RuntimeError("Workspace source files changed during archive creation")
                archive = Archive(key, path, path.stat().st_size, False)
                with self.lock:
                    self.entries[key] = [archive, 1]
                    self._evict()
                return archive
            except BaseException:
                path.unlink(missing_ok=True)
                raise

    def _release(self, archive):
        with self.lock:
            self.entries[archive.key][1] -= 1
            self.entries.move_to_end(archive.key)
            self._evict()

    @asynccontextmanager
    async def acquire(self, files):
        loop = asyncio.get_running_loop()
        pending = self.pool.submit(self._acquire, dict(files))
        future = asyncio.wrap_future(pending)
        try:
            archive = await asyncio.shield(future)
        except asyncio.CancelledError:
            # Cancelling a coroutine cannot stop compression in its thread.
            # Release its eventual lease so cancellation never pins disk space.
            def release_when_finished(done):
                if not done.cancelled() and done.exception() is None:
                    self._release(done.result())
            pending.add_done_callback(release_when_finished)
            future.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
            raise
        try:
            yield archive
        finally:
            await asyncio.shield(loop.run_in_executor(self.pool, self._release, archive))

    def close(self):
        if not self.closed:
            self.closed = True
            self.pool.shutdown(wait=True)
            self.directory.cleanup()


_cache = None


def workspace_cache():
    global _cache
    if _cache is None:
        _cache = WorkspaceArchiveCache()
        atexit.register(_cache.close)
    return _cache


def _encoded_chunk(path, offset):
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(CHUNK_BYTES)
    return len(raw), base64.b64encode(raw)


async def upload_workspace_archive(sb, files, *, cache=None, before_upload=None):
    started = time.monotonic()
    async with (cache or workspace_cache()).acquire(files) as archive:
        ready = time.monotonic()
        if before_upload is not None:
            await before_upload(sb)
        offset = 0
        while offset < archive.size:
            count, encoded = await asyncio.to_thread(_encoded_chunk, archive.path, offset)
            if not count:
                raise RuntimeError("Cached workspace archive was truncated")
            redirect = ">" if offset == 0 else ">>"
            # Bytes input is displayed as a binary-size placeholder by Inspect;
            # the archive never expands into the eval transcript. Disable command
            # retries because replaying an append could silently duplicate bytes.
            result = await sb.exec(
                ["bash", "-c", f"base64 -d {redirect} /tmp/_workspace.tar.gz"],
                input=encoded, timeout=120, timeout_retry=False,
            )
            if result.returncode:
                raise RuntimeError(f"Workspace archive upload failed at byte {offset} (exit {result.returncode})")
            offset += count
        result = await sb.exec(
            ["bash", "-c", "tar xzf /tmp/_workspace.tar.gz -C / && rm /tmp/_workspace.tar.gz"],
            timeout=600, timeout_retry=False,
        )
        if result.returncode:
            raise RuntimeError(f"Workspace archive extraction failed (exit {result.returncode})")
        logger.info("Workspace archive: cache_hit=%s bytes=%d prepare_seconds=%.3f upload_seconds=%.3f",
                    archive.cache_hit, archive.size, ready - started, time.monotonic() - ready)
