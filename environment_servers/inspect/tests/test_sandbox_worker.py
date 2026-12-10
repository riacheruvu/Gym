# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic transport tests: no sandbox or model is launched."""

import asyncio
import json

import pytest

from environment_servers.inspect.sandbox_worker import SandboxWorkerLauncher
from environment_servers.inspect.workers import Worker, WorkerFailed, WorkerPool
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxSpec
from nemo_gym.sandbox.testing import FakeSandboxProvider


class Session:
    def __init__(self, chunks=()):
        self.chunks = list(chunks)
        self.writes = []
        self.closed = False

    async def write(self, data):
        self.writes.append(data)

    async def read(self):
        await asyncio.sleep(0)
        return self.chunks.pop(0) if self.chunks else b""

    async def read_stderr(self):
        await asyncio.sleep(0)
        return b""

    async def close(self):
        self.closed = True

    async def wait_exit(self, *, timeout_s):
        return 0


class Pty:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.created = None

    async def create(self, **kwargs):
        self.created = kwargs
        if self.sandbox.fail_session:
            raise RuntimeError("session failed")
        if kwargs["command"].startswith("cat < "):
            self.sandbox.events.append("artifact_stream")
            return Session([self.sandbox.artifact_bytes])
        return self.sandbox.session


class Sandbox:
    def __init__(self, session=None, *, fail_start=False, fail_session=False, fail_stop=False, identity="owned-1"):
        self.session = session or Session()
        self.sandbox_id = identity
        self.fail_start = fail_start
        self.fail_session = fail_session
        self.fail_stop = fail_stop
        self.pty = Pty(self)
        self.events = []
        self.artifact_bytes = b"retained artifact"

    async def start(self):
        self.events.append("start")
        if self.fail_start:
            raise RuntimeError("create uncertain")

    async def stop(self, *, timeout_s):
        self.events.append("stop")
        if self.fail_stop:
            raise RuntimeError("release uncertain")


def launcher(tmp_path, sandbox, artifacts=None):
    return SandboxWorkerLauncher(
        lambda _: sandbox, "python -m inspect_worker serve", evidence_dir=tmp_path, artifacts=artifacts
    )


@pytest.mark.asyncio
async def test_streaming_jsonl_and_worker_ready_result(tmp_path):
    session = Session([b'{"type":"rea', b'dy"}\n{"type":"result","episode":"e",', b'"value":1}\n'])
    sandbox = Sandbox(session)
    channel = await launcher(tmp_path, sandbox, {"eval": "/remote/one.eval"}).start("w1", {"MODEL": "relay"})
    assert sandbox.pty.created == {
        "command": "python -m inspect_worker serve",
        "env": {"MODEL": "relay"},
        "pty": False,
    }
    worker = Worker("w1", channel, capacity=1, on_message=lambda *_: None)
    await worker.start({"settings": 1}, timeout_s=1)
    assert await worker.run("e", "sample", "hash") == {"type": "result", "episode": "e", "value": 1}
    assert json.loads(session.writes[1]) == {
        "cmd": "run",
        "episode": "e",
        "sample_id": "sample",
        "sample_hash": "hash",
    }
    await worker.close()
    await channel.stop()
    assert json.loads(session.writes[-1]) == {"cmd": "stop"}
    assert sandbox.events == ["start", "artifact_stream", "stop"]
    assert (tmp_path / "w1" / "eval").read_bytes() == b"retained artifact"


@pytest.mark.asyncio
async def test_partial_json_crash_and_evidence_before_stop(tmp_path):
    session = Session([b'{"type":"ready"}\n', b'{"type":"result"'])
    sandbox = Sandbox(session)
    channel = await launcher(tmp_path, sandbox, {"partial": "/remote/partial"}).start("w1", {})
    assert await channel.receive() == {"type": "ready"}
    with pytest.raises(WorkerFailed, match="partial JSONL"):
        await channel.receive()
    await channel.stop()
    assert sandbox.events.index("artifact_stream") < sandbox.events.index("stop")


@pytest.mark.asyncio
async def test_start_and_session_failures_are_reconciled(tmp_path):
    unknown = Sandbox(fail_start=True, identity="")
    candidate = launcher(tmp_path, unknown)
    with pytest.raises(RuntimeError, match="create uncertain"):
        await candidate.start("w1", {})
    assert candidate.uncertain_starts == ["w1"] and unknown.events == ["start"]
    known = Sandbox(fail_start=True)
    with pytest.raises(RuntimeError):
        await launcher(tmp_path, known).start("w1", {})
    assert known.events == ["start", "stop"]
    session_fail = Sandbox(fail_session=True)
    with pytest.raises(RuntimeError, match="session failed"):
        await launcher(tmp_path, session_fail).start("w1", {})
    assert session_fail.events == ["start", "stop"]


@pytest.mark.asyncio
async def test_session_failure_with_failed_release_records_uncertain_resource(tmp_path):
    sandbox = Sandbox(fail_session=True, fail_stop=True)
    candidate = launcher(tmp_path, sandbox)
    with pytest.raises(RuntimeError, match="session failed"):
        await candidate.start("w1", {})
    assert candidate.uncertain_starts == ["w1"]
    assert sandbox.events == ["start", "stop"]


@pytest.mark.asyncio
async def test_cancelled_session_start_waits_for_owned_sandbox_release(tmp_path):
    creating = asyncio.Event()
    releasing = asyncio.Event()
    released = asyncio.Event()

    class BlockingPty(Pty):
        async def create(self, **kwargs):
            creating.set()
            await asyncio.Event().wait()

    class BlockingSandbox(Sandbox):
        async def stop(self, *, timeout_s):
            releasing.set()
            await released.wait()
            await super().stop(timeout_s=timeout_s)

    sandbox = BlockingSandbox()
    sandbox.pty = BlockingPty(sandbox)
    candidate = launcher(tmp_path, sandbox)
    starting = asyncio.create_task(candidate.start("w1", {}))
    await creating.wait()
    starting.cancel()
    await asyncio.wait_for(releasing.wait(), timeout=1)
    assert not starting.done()
    released.set()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert sandbox.events == ["start", "stop"]
    assert candidate.uncertain_starts == []


@pytest.mark.asyncio
async def test_id_change_blocks_cross_owner_stop(tmp_path):
    sandbox = Sandbox()
    channel = await launcher(tmp_path, sandbox).start("w1", {})
    sandbox.sandbox_id = "someone-else"
    with pytest.raises(WorkerFailed, match="teardown incomplete"):
        await channel.stop()
    assert sandbox.events == ["start"]
    assert "identity changed" in channel.cleanup_errors[0]


@pytest.mark.asyncio
async def test_cancelled_stop_still_captures_and_releases(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowSession(Session):
        async def read(self):
            entered.set()
            await release.wait()
            return await super().read()

    class SlowPty(Pty):
        async def create(self, **kwargs):
            if kwargs["command"].startswith("cat < "):
                self.sandbox.events.append("artifact_stream")
                return SlowSession([b"retained artifact"])
            return await super().create(**kwargs)

    sandbox = Sandbox()
    sandbox.pty = SlowPty(sandbox)
    channel = await launcher(tmp_path, sandbox, {"eval": "/remote/eval"}).start("w1", {})
    stopping = asyncio.create_task(channel.stop())
    await entered.wait()
    stopping.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert sandbox.events == ["start", "artifact_stream", "stop"]
    assert (tmp_path / "w1" / "eval").exists()


@pytest.mark.asyncio
async def test_worker_startup_timeout_is_a_worker_failure(tmp_path):
    class WaitingSession(Session):
        async def read(self):
            await asyncio.Event().wait()

    channel = await launcher(tmp_path, Sandbox(WaitingSession())).start("w1", {})
    worker = Worker("w1", channel, capacity=1, on_message=lambda *_: None)
    with pytest.raises(WorkerFailed, match="not ready"):
        await worker.start({}, timeout_s=0.01)
    await worker.close()


@pytest.mark.asyncio
async def test_artifact_byte_cap_removes_partial_file_and_still_releases(tmp_path):
    sandbox = Sandbox()
    sandbox.artifact_bytes = b"too many bytes"
    candidate = SandboxWorkerLauncher(
        lambda _: sandbox,
        "python -m inspect_worker serve",
        evidence_dir=tmp_path,
        artifacts={"eval": "/remote/one.eval"},
        max_artifact_bytes=4,
    )
    channel = await candidate.start("w1", {})
    with pytest.raises(WorkerFailed, match="exceeds 4 bytes"):
        await channel.stop()
    assert sandbox.events == ["start", "artifact_stream", "stop"]
    assert not (tmp_path / "w1" / "eval").exists()
    assert "exceeds 4 bytes" in channel.evidence_errors[0]
    with pytest.raises(WorkerFailed, match="exceeds 4 bytes"):
        await channel.stop()


@pytest.mark.asyncio
async def test_inspect_eval_logs_are_copied_before_sandbox_release(tmp_path):
    class LogPty(Pty):
        async def create(self, **kwargs):
            command = kwargs["command"]
            if command.startswith("find "):
                self.sandbox.events.append("list_logs")
                return Session([b"/remote/logs/one.eval\x00/remote/logs/two.eval\x00"])
            if command.startswith("cat < "):
                self.sandbox.events.append("copy_log")
                return Session([b"native log"])
            return await super().create(**kwargs)

    sandbox = Sandbox()
    sandbox.pty = LogPty(sandbox)
    candidate = SandboxWorkerLauncher(
        lambda _: sandbox,
        "python -m inspect_worker serve",
        evidence_dir=tmp_path,
        inspect_log_dir="/remote/logs",
        max_artifact_bytes=20,
    )
    channel = await candidate.start("w1", {})
    await channel.stop()
    assert sandbox.events == ["start", "list_logs", "copy_log", "copy_log", "stop"]
    assert sorted(path.name for path in (tmp_path / "w1" / "inspect_logs").glob("*.eval")) == [
        "one.eval",
        "two.eval",
    ]


@pytest.mark.asyncio
async def test_inspect_log_capture_rejects_outside_path_and_releases_sandbox(tmp_path):
    class BadListingPty(Pty):
        async def create(self, **kwargs):
            if kwargs["command"].startswith("find "):
                return Session([b"/remote/other/one.eval\x00"])
            return await super().create(**kwargs)

    sandbox = Sandbox()
    sandbox.pty = BadListingPty(sandbox)
    candidate = SandboxWorkerLauncher(
        lambda _: sandbox, "python -m inspect_worker serve", evidence_dir=tmp_path, inspect_log_dir="/remote/logs"
    )
    channel = await candidate.start("w1", {})
    with pytest.raises(WorkerFailed, match="outside its directory"):
        await channel.stop()
    assert sandbox.events == ["start", "stop"]


@pytest.mark.asyncio
async def test_inspect_log_capture_has_one_total_byte_cap(tmp_path):
    class LimitedLogPty(Pty):
        async def create(self, **kwargs):
            command = kwargs["command"]
            if command.startswith("find "):
                return Session([b"/remote/logs/one.eval\x00/remote/logs/two.eval\x00"])
            if command.startswith("cat < "):
                return Session([b"ninebytes"])
            return await super().create(**kwargs)

    sandbox = Sandbox()
    sandbox.pty = LimitedLogPty(sandbox)
    candidate = SandboxWorkerLauncher(
        lambda _: sandbox,
        "python -m inspect_worker serve",
        evidence_dir=tmp_path,
        inspect_log_dir="/remote/logs",
        max_artifact_bytes=12,
    )
    channel = await candidate.start("w1", {})
    with pytest.raises(WorkerFailed, match="exceeds 3 bytes"):
        await channel.stop()
    assert (tmp_path / "w1" / "inspect_logs" / "one.eval").read_bytes() == b"ninebytes"
    assert not (tmp_path / "w1" / "inspect_logs" / "two.eval").exists()
    assert sandbox.events[-1] == "stop"


@pytest.mark.asyncio
async def test_launcher_uses_actual_async_sandbox_and_pty_contract(tmp_path):
    class PtyProvider(FakeSandboxProvider):
        def __init__(self):
            super().__init__()
            self.sessions = []
            self.specs = []

        async def create_pty(self, handle, spec):
            self.specs.append(spec)
            session = Session([b'{"type":"ready"}\n'] if len(self.specs) == 1 else [b"saved"])
            self.sessions.append(session)
            return session

    provider = PtyProvider()
    sandbox = AsyncSandbox(provider, SandboxSpec(), owns_provider=False)
    candidate = SandboxWorkerLauncher(
        lambda _: sandbox,
        "python -m environment_servers.inspect.inspect_worker serve",
        evidence_dir=tmp_path,
        artifacts={"eval": "/artifacts/sample.eval"},
    )
    channel = await candidate.start("w1", {"MODEL": "http://relay"})
    assert channel.identity == "fake-1"
    assert provider.specs[0].env == {"MODEL": "http://relay"}
    assert provider.specs[0].pty is False
    assert await channel.receive() == {"type": "ready"}
    await channel.send({"cmd": "run", "episode": "e", "sample_id": "s", "sample_hash": "h"})
    assert json.loads(provider.sessions[0].writes[0])["cmd"] == "run"
    await channel.stop()
    assert provider.specs[1].command == "cat < /artifacts/sample.eval"
    assert (tmp_path / "w1" / "eval").read_bytes() == b"saved"
    assert provider.closed == ["fake-1"]
    assert sandbox.teardown_confirmed is True


@pytest.mark.asyncio
async def test_concurrent_stop_calls_share_capture_and_release(tmp_path):
    sandbox = Sandbox()
    channel = await launcher(tmp_path, sandbox, {"eval": "/remote/one.eval"}).start("w1", {})
    await asyncio.gather(channel.stop(), channel.stop())
    assert sandbox.events == ["start", "artifact_stream", "stop"]


@pytest.mark.asyncio
async def test_worker_exit_timeout_still_captures_and_releases(tmp_path):
    class TimedOutSession(Session):
        async def wait_exit(self, *, timeout_s):
            raise TimeoutError("worker did not exit")

    sandbox = Sandbox(TimedOutSession())
    channel = await launcher(tmp_path, sandbox, {"eval": "/remote/one.eval"}).start("w1", {})
    with pytest.raises(WorkerFailed, match="worker exit: TimeoutError"):
        await channel.stop()
    assert sandbox.events == ["start", "artifact_stream", "stop"]
    assert (tmp_path / "w1" / "eval").read_bytes() == b"retained artifact"


@pytest.mark.asyncio
async def test_current_admission_still_rejects_sandbox_worker_and_task_sandbox():
    from environment_servers.inspect.inspect_worker.precheck import check_settings, check_task

    settings_stops = check_settings(
        {"kind": "package", "package": "inspect_evals"}, worker_location="sandbox", trusted=False
    )
    task_stops, _ = check_task(
        {"kind": "package", "package": "inspect_evals"},
        {"name": "fixture", "sandbox": {"type": "docker"}},
        mapped_roles=[],
        has_judge_model_server=False,
    )
    assert {finding.code for finding in settings_stops} == {"sandbox_worker_unavailable"}
    assert {finding.code for finding in task_stops} == {"sandbox_required"}


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/v1", "http://[::1]:8000/v1", "http://localhost:8000/v1"])
async def test_loopback_model_relay_is_rejected_before_sandbox_creation(tmp_path, url):
    created = []
    candidate = SandboxWorkerLauncher(
        lambda _: created.append(Sandbox()), "python -m inspect_worker serve", evidence_dir=tmp_path
    )
    with pytest.raises(WorkerFailed, match="cannot reach"):
        await candidate.start("w1", {"GYM_BASE_URL": url})
    assert created == []


@pytest.mark.asyncio
async def test_worker_id_cannot_escape_evidence_directory(tmp_path):
    candidate = SandboxWorkerLauncher(lambda _: Sandbox(), "python -m inspect_worker serve", evidence_dir=tmp_path)
    with pytest.raises(WorkerFailed, match="Invalid sandbox worker id"):
        await candidate.start("../other", {})


@pytest.mark.asyncio
async def test_provider_without_pty_is_rejected_before_allocation(tmp_path):
    provider = FakeSandboxProvider()
    sandbox = AsyncSandbox(provider, SandboxSpec(), owns_provider=False)
    candidate = SandboxWorkerLauncher(lambda _: sandbox, "python -m inspect_worker serve", evidence_dir=tmp_path)
    with pytest.raises(WorkerFailed, match="no interactive worker sessions"):
        await candidate.start("w1", {})
    assert provider._created == 0


@pytest.mark.asyncio
async def test_actual_worker_pool_uses_async_sandbox_channel(tmp_path):
    class ProtocolSession(Session):
        def __init__(self):
            super().__init__()
            self.outbox = asyncio.Queue()

        async def write(self, data):
            await super().write(data)
            message = json.loads(data)
            if message.get("cmd") == "run":
                self.outbox.put_nowait(
                    json.dumps({"type": "result", "episode": message["episode"], "epochs": []}).encode() + b"\n"
                )
            elif message.get("cmd") == "stop":
                self.outbox.put_nowait(b"")
            else:
                self.outbox.put_nowait(b'{"type":"ready"}\n')

        async def read(self):
            return await self.outbox.get()

    class PtyProvider(FakeSandboxProvider):
        def __init__(self):
            super().__init__()
            self.worker = ProtocolSession()
            self.created_sessions = 0

        async def create_pty(self, handle, spec):
            self.created_sessions += 1
            return self.worker if self.created_sessions == 1 else Session([b"saved"])

    provider = PtyProvider()
    launcher = SandboxWorkerLauncher(
        lambda _: AsyncSandbox(provider, SandboxSpec(), owns_provider=False),
        "python -m inspect_worker serve",
        evidence_dir=tmp_path,
        artifacts={"eval": "/remote/sample.eval"},
    )
    pool = WorkerPool(
        launcher,
        samples_per_worker=1,
        max_workers=1,
        max_samples=1,
        start_timeout_s=1,
        environment=lambda _: {"GYM_BASE_URL": "http://relay.example/v1"},
        on_message=lambda *_: None,
        on_assigned=lambda *_: None,
    )
    try:
        reply = await asyncio.wait_for(
            pool.run("group", {"task": {}}, episode="e", sample_id="s", sample_hash="h"), timeout=2
        )
        assert reply == {"type": "result", "episode": "e", "epochs": []}
    finally:
        await pool.close()
    assert provider.closed == ["fake-1"]
    assert json.loads(provider.worker.writes[1])["sample_id"] == "s"
    assert len(list(tmp_path.glob("*/eval"))) == 1
