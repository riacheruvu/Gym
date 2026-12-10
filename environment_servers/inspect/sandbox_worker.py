# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline prototype of a Gym sandbox transport for the Inspect worker protocol.

The factory must supply an already configured AsyncSandbox with the worker image,
Python environment, source, model relay reachability, and artifact paths. This
module does not change Inspect task admission or enable a production launcher.
"""

import asyncio
import ipaddress
import json
import shlex
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from environment_servers.inspect.workers import WorkerFailed
from nemo_gym.sandbox import SupportsSandboxPty


class SandboxWorkerChannel:
    def __init__(
        self,
        sandbox: Any,
        session: Any,
        identity: str,
        evidence_dir: Path,
        artifacts: Mapping[str, str],
        inspect_log_dir: str | None,
        max_artifact_bytes: int,
    ) -> None:
        self.sandbox = sandbox
        self.session = session
        self.identity = identity
        self.evidence_dir = evidence_dir
        self.artifacts = dict(artifacts)
        self.inspect_log_dir = inspect_log_dir
        self.max_artifact_bytes = max_artifact_bytes
        self._stdout = bytearray()
        self._stderr = deque(maxlen=32)
        self._stderr_task = asyncio.create_task(self._read_stderr())
        self._stop_lock = asyncio.Lock()
        self._stop_task: asyncio.Task[None] | None = None
        self._stopped = False
        self.cleanup_errors: list[str] = []
        self.evidence_errors: list[str] = []
        self._stop_failure: WorkerFailed | None = None

    async def send(self, message: Mapping[str, Any]) -> None:
        if self._stopped:
            raise WorkerFailed("Sandbox worker has stopped")
        try:
            await self.session.write((json.dumps(message) + "\n").encode())
        except (OSError, RuntimeError) as error:
            raise WorkerFailed(f"Sandbox worker command failed: {type(error).__name__}: {error}") from error

    async def receive(self) -> dict[str, Any] | None:
        while True:
            line, separator, remaining = self._stdout.partition(b"\n")
            if separator:
                self._stdout = bytearray(remaining)
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except (ValueError, UnicodeDecodeError) as error:
                    raise WorkerFailed("Sandbox worker wrote invalid JSONL") from error
                if not isinstance(value, dict):
                    raise WorkerFailed("Sandbox worker wrote a non-object JSONL message")
                return value
            chunk = await self.session.read()
            if not chunk:
                if self._stdout.strip():
                    raise WorkerFailed("Sandbox worker ended with a partial JSONL message")
                return None
            self._stdout.extend(chunk)
            if len(self._stdout) > 256 * 1024 * 1024:
                raise WorkerFailed("Sandbox worker message exceeded 256 MiB")

    async def _capture(self) -> None:
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        for name, remote in self.artifacts.items():
            if Path(name).name != name or name in ("", ".", ".."):
                self.evidence_errors.append(f"invalid artifact name: {name!r}")
                continue
            target = self.evidence_dir / name
            try:
                async with asyncio.timeout(30):
                    await self._download_capped(remote, target)
            except Exception as error:
                target.unlink(missing_ok=True)
                self.evidence_errors.append(f"{name}: {type(error).__name__}: {error}")
        if self.inspect_log_dir is not None:
            try:
                async with asyncio.timeout(30):
                    await self._capture_inspect_logs(self.inspect_log_dir)
            except Exception as error:
                self.evidence_errors.append(f"inspect logs: {type(error).__name__}: {error}")

    async def _capture_inspect_logs(self, remote_dir: str) -> None:
        """Copy only regular .eval files from one configured directory before sandbox release."""
        if not remote_dir.startswith("/") or "\x00" in remote_dir:
            raise ValueError("Inspect log directory must be an absolute path")
        command = f"find {shlex.quote(remote_dir)} -maxdepth 1 -type f -name '*.eval' -print0"
        listing = await self.sandbox.pty.create(command=command, pty=False)
        paths = bytearray()
        try:
            while chunk := await listing.read():
                paths.extend(chunk)
                if len(paths) > 1024 * 1024:
                    raise ValueError("Inspect log listing exceeds 1 MiB")
            if await listing.wait_exit(timeout_s=10) != 0:
                raise WorkerFailed("Inspect log listing exited unsuccessfully")
        finally:
            await listing.close()
        names = [item.decode("utf-8") for item in paths.split(b"\x00") if item]
        if len(names) > 1000:
            raise ValueError("Inspect log listing exceeds 1000 files")
        target_dir = self.evidence_dir / "inspect_logs"
        target_dir.mkdir(exist_ok=True)
        remaining = self.max_artifact_bytes
        for remote in names:
            name = remote.rsplit("/", 1)[-1]
            if remote != f"{remote_dir.rstrip('/')}/{name}" or not name.endswith(".eval"):
                raise ValueError("Inspect log listing contained a path outside its directory")
            target = target_dir / name
            try:
                remaining -= await self._download_capped(remote, target, max_bytes=remaining)
            except Exception:
                target.unlink(missing_ok=True)
                raise

    async def _download_capped(self, remote: str, target: Path, *, max_bytes: int | None = None) -> int:
        """Read a file through the pinned pipe-mode session API with a hard local byte cap."""
        if not remote.startswith("/") or "\x00" in remote:
            raise ValueError("artifact source must be an absolute path")
        stream = await self.sandbox.pty.create(command=f"cat < {shlex.quote(remote)}", pty=False)
        try:
            count = 0
            with target.open("wb") as output:
                while chunk := await stream.read():
                    count += len(chunk)
                    limit = self.max_artifact_bytes if max_bytes is None else max_bytes
                    if count > limit:
                        raise ValueError(f"artifact exceeds {limit} bytes")
                    output.write(chunk)
            if await stream.wait_exit(timeout_s=10) != 0:
                raise WorkerFailed("artifact stream exited unsuccessfully")
            return count
        finally:
            await stream.close()

    async def _read_stderr(self) -> None:
        try:
            while chunk := await self.session.read_stderr():
                self._stderr.append(chunk.decode("utf-8", errors="replace")[-1500:])
        except Exception as error:
            self._stderr.append(f"stderr unavailable: {type(error).__name__}: {error}")

    async def stop(self) -> None:
        # Concurrent callers must await one cleanup task. A cancelled caller cannot
        # abandon capture and release while another caller observes completion.
        if self._stop_task is None:
            self._stop_task = asyncio.create_task(self._stop_impl())
        try:
            await asyncio.shield(self._stop_task)
        except asyncio.CancelledError:
            # The pool may cancel a worker while it is closing; finish capture
            # and release before allowing that cancellation to escape.
            await asyncio.shield(self._stop_task)
            raise

    async def _stop_impl(self) -> None:
        async with self._stop_lock:
            if self._stopped:
                if self._stop_failure is not None:
                    raise self._stop_failure
                return
            self._stopped = True
            try:
                # Let Inspect finish its log before copying artifacts out.
                try:
                    await asyncio.wait_for(self.session.write(b'{"cmd":"stop"}\n'), timeout=3)
                    if await self.session.wait_exit(timeout_s=10) != 0:
                        self.cleanup_errors.append("worker exited unsuccessfully")
                except Exception as error:
                    self.cleanup_errors.append(f"worker exit: {type(error).__name__}: {error}")
                await self._capture()
            except Exception as error:
                self.evidence_errors.append(f"capture: {type(error).__name__}: {error}")
            finally:
                try:
                    await self.session.close()
                except Exception as error:
                    self.cleanup_errors.append(f"session: {type(error).__name__}: {error}")
                self._stderr_task.cancel()
                await asyncio.gather(self._stderr_task, return_exceptions=True)
                try:
                    self.evidence_dir.mkdir(parents=True, exist_ok=True)
                    (self.evidence_dir / "stderr.tail").write_text(self.log_tail(), encoding="utf-8")
                except OSError as error:
                    self.evidence_errors.append(f"stderr.tail: {type(error).__name__}: {error}")
                # An absent or changed id is ambiguous ownership: never delete it.
                if self.identity and self.sandbox.sandbox_id == self.identity:
                    try:
                        await self.sandbox.stop(timeout_s=30)
                    except Exception as error:
                        self.cleanup_errors.append(f"sandbox: {type(error).__name__}: {error}")
                else:
                    self.cleanup_errors.append("sandbox identity changed; cleanup requires reconciliation")
            if self.evidence_errors or self.cleanup_errors:
                self._stop_failure = WorkerFailed(
                    "Sandbox worker teardown incomplete: "
                    + "; ".join((self.evidence_errors + self.cleanup_errors)[:3])
                )
                raise self._stop_failure

    def log_tail(self) -> str:
        return "".join(self._stderr)[-1500:]


class SandboxWorkerLauncher:
    """Starts a configured sandbox and a pipe-mode native Inspect worker session."""

    def __init__(
        self,
        factory: Callable[[str], Any],
        command: str,
        *,
        evidence_dir: Path,
        artifacts: Mapping[str, str] | None = None,
        inspect_log_dir: str | None = None,
        max_artifact_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.factory = factory
        self.command = command
        self.evidence_dir = evidence_dir
        self.artifacts = dict(artifacts or {})
        self.inspect_log_dir = inspect_log_dir
        self.max_artifact_bytes = max_artifact_bytes
        self.uncertain_starts: list[str] = []

    async def _release_after_failed_start(self, sandbox: Any, worker_id: str, identity: str | None) -> None:
        if not identity or sandbox.sandbox_id != identity:
            self.uncertain_starts.append(worker_id)
            return
        release = asyncio.create_task(sandbox.stop(timeout_s=30))
        try:
            await asyncio.shield(release)
        except asyncio.CancelledError:
            # A cancelled start must still wait for the resource it created to be released.
            try:
                await asyncio.shield(release)
            except BaseException:
                self.uncertain_starts.append(worker_id)
        except BaseException:
            self.uncertain_starts.append(worker_id)

    async def start(self, worker_id: str, environment: Mapping[str, str]) -> SandboxWorkerChannel:
        if not worker_id or Path(worker_id).name != worker_id or worker_id in (".", ".."):
            raise WorkerFailed("Invalid sandbox worker id")
        for name, value in environment.items():
            if not name.endswith("_BASE_URL"):
                continue
            host = urlsplit(value).hostname
            if host is None:
                raise WorkerFailed(f"Sandbox worker has no reachable {name} host")
            if host == "localhost":
                raise WorkerFailed(f"Sandbox worker cannot reach the Gym relay at {name}=localhost")
            try:
                if ipaddress.ip_address(host).is_loopback:
                    raise WorkerFailed(f"Sandbox worker cannot reach the Gym relay at loopback {name}")
            except ValueError:
                pass
        sandbox = self.factory(worker_id)
        if hasattr(sandbox, "provider") and not isinstance(sandbox.provider, SupportsSandboxPty):
            raise WorkerFailed(f"Sandbox provider {sandbox.provider_name!r} has no interactive worker sessions")
        try:
            await sandbox.start()
        except BaseException:
            # A create transport failure may have made a resource whose id is unknown.
            await self._release_after_failed_start(sandbox, worker_id, sandbox.sandbox_id)
            raise
        identity = sandbox.sandbox_id
        if not identity:
            self.uncertain_starts.append(worker_id)
            raise WorkerFailed("Sandbox started without a verifiable identity")
        try:
            session = await sandbox.pty.create(command=self.command, env=dict(environment), pty=False)
        except BaseException:
            await self._release_after_failed_start(sandbox, worker_id, identity)
            raise
        return SandboxWorkerChannel(
            sandbox,
            session,
            identity,
            self.evidence_dir / worker_id,
            self.artifacts,
            self.inspect_log_dir,
            self.max_artifact_bytes,
        )
