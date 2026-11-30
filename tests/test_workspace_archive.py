import asyncio
import base64
import io
import os
from pathlib import Path
import tarfile
import threading
import time

from inspect_ai.util import ExecResult
import pytest

from refusal_eval.runtime import workspace_archive as module


@pytest.fixture
def cache():
    result = module.WorkspaceArchiveCache()
    yield result
    result.close()


@pytest.mark.asyncio
async def test_eight_workers_share_one_build_without_blocking_loop(tmp_path, monkeypatch, cache):
    source = tmp_path / 'input'
    source.write_bytes(b'contents')
    original = module._pack
    builds = []
    ticks = []

    def pack(files, path):
        builds.append(threading.get_ident())
        time.sleep(.2)
        original(files, path)

    monkeypatch.setattr(module, '_pack', pack)

    async def heartbeat():
        for _ in range(12):
            await asyncio.sleep(.02)
            ticks.append(time.monotonic())

    async def worker():
        async with cache.acquire({'/root/input': str(source)}) as archive:
            await asyncio.sleep(.05)
            assert archive.path.exists()
            return archive.key

    start = time.monotonic()
    results, _ = await asyncio.gather(asyncio.gather(*(worker() for _ in range(8))), heartbeat())
    assert len(set(results)) == 1 and len(builds) == 1
    assert builds[0] != threading.get_ident()
    assert ticks[0] - start < .15


@pytest.mark.asyncio
async def test_distinct_archives_use_at_most_two_background_builders(tmp_path, monkeypatch, cache):
    source = tmp_path / 'input'
    source.write_text('contents')
    original = module._pack
    lock = threading.Lock()
    active = maximum = 0

    def pack(files, path):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(.03)
            original(files, path)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(module, '_pack', pack)

    async def worker(i):
        async with cache.acquire({f'/root/input-{i}': str(source)}):
            pass

    await asyncio.gather(*(worker(i) for i in range(8)))
    assert maximum == 2


@pytest.mark.asyncio
async def test_cache_preserves_files_links_modes_and_invalidates_changed_input(tmp_path, cache):
    source = tmp_path / 'source'
    source.mkdir()
    item = source / 'run.sh'
    item.write_bytes(b'hello')
    item.chmod(0o751)
    (source / 'link').symlink_to('run.sh')
    files = {'/root/source': str(source)}
    async with cache.acquire(files) as first:
        assert not first.cache_hit
        key = first.key
        with tarfile.open(first.path) as archive:
            assert archive.extractfile('root/source/run.sh').read() == b'hello'
            assert archive.getmember('root/source/run.sh').mode == 0o751
            assert archive.getmember('root/source/link').issym()
            assert archive.getmember('root/source/link').linkname == 'run.sh'
    async with cache.acquire(files) as second:
        assert second.cache_hit and second.key == key
    stat = item.stat()
    item.write_bytes(b'world')
    os.utime(item, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    async with cache.acquire(files) as third:
        assert third.key != key and not third.cache_hit
        with tarfile.open(third.path) as archive:
            assert archive.extractfile('root/source/run.sh').read() == b'world'


@pytest.mark.asyncio
async def test_source_change_during_pack_never_publishes_archive(tmp_path, cache, monkeypatch):
    source = tmp_path / 'input'
    source.write_text('before')
    original = module._pack

    def pack(files, path):
        original(files, path)
        source.write_text('after')

    monkeypatch.setattr(module, '_pack', pack)
    with pytest.raises(RuntimeError, match='changed during'):
        async with cache.acquire({'/root/input': str(source)}):
            pass
    assert not cache.entries
    assert not list(Path(cache.directory.name).iterdir())


@pytest.mark.asyncio
async def test_cancelled_build_releases_lease_and_active_archive_survives_eviction(tmp_path, monkeypatch):
    cache = module.WorkspaceArchiveCache(max_bytes=0)
    source = tmp_path / 'input'
    source.write_text('data')
    entered, finish = threading.Event(), threading.Event()
    original = module._pack

    def pack(files, path):
        entered.set()
        finish.wait(5)
        original(files, path)

    monkeypatch.setattr(module, '_pack', pack)

    async def worker():
        async with cache.acquire({'/root/input': str(source)}):
            pytest.fail('Cancelled coroutine acquired an archive')

    try:
        task = asyncio.create_task(worker())
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        finish.set()
        for _ in range(100):
            await asyncio.sleep(.01)
            if not list(Path(cache.directory.name).iterdir()):
                break
        async with cache.acquire({'/root/input': str(source)}) as archive:
            assert archive.path.exists()  # Pinned even though max_bytes=0.
        assert not archive.path.exists()
        assert not cache.entries
    finally:
        finish.set()
        cache.close()


class UploadSandbox:
    def __init__(self, fail=None):
        self.archive = bytearray()
        self.calls = []
        self.fail = fail
        self.extracted = False

    async def exec(self, cmd, *, input=None, timeout=None, timeout_retry=True):
        self.calls.append((cmd, input, timeout_retry))
        if input is not None:
            if self.fail == 'upload':
                return ExecResult(success=False, returncode=124, stdout='', stderr='timeout')
            if ' >> ' not in cmd[-1]:
                self.archive.clear()
            self.archive.extend(base64.b64decode(input))
        else:
            self.extracted = True
            if self.fail == 'extract':
                return ExecResult(success=False, returncode=2, stdout='', stderr='bad archive')
        await asyncio.sleep(0)
        return ExecResult(success=True, returncode=0, stdout='', stderr='')


@pytest.mark.asyncio
async def test_chunked_upload_round_trips_exact_binary_and_does_not_log_payload(tmp_path, cache, monkeypatch):
    from inspect_ai.util._sandbox.events import content_display
    source = tmp_path / 'input'
    raw = os.urandom(10000)
    source.write_bytes(raw)
    monkeypatch.setattr(module, 'CHUNK_BYTES', 1024)
    sb = UploadSandbox()
    await module.upload_workspace_archive(sb, {'/root/input': str(source)}, cache=cache)
    assert len(sb.calls) > 5 and sb.extracted
    for _, payload, retry in sb.calls:
        assert not retry  # Appends must never be automatically replayed.
        if payload is not None:
            assert isinstance(payload, bytes)
            assert content_display(payload).startswith('binary (')
            assert len(payload) <= 1368
    with tarfile.open(fileobj=io.BytesIO(sb.archive)) as archive:
        assert archive.extractfile('root/input').read() == raw


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['upload', 'extract'])
async def test_failed_transfer_or_extraction_is_not_silently_accepted(tmp_path, cache, failure):
    source = tmp_path / 'input'
    source.write_text('data')
    sb = UploadSandbox(failure)
    with pytest.raises(RuntimeError, match=failure):
        await module.upload_workspace_archive(sb, {'/root/input': str(source)}, cache=cache)
    if failure == 'upload':
        assert not sb.extracted
