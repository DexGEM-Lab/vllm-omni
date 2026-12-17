# SPDX-License-Identifier: Apache-2.0
"""Dependency-free, single-rollout latest-observation protocol.

The adapter's ``retire`` MUST wait for worker/device exit, not merely a frontend
iterator terminal. No replacement is constructed until that barrier succeeds.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol

PROTOCOL = "policy_stream_v1"


class PolicyJob(Protocol):
    request_id: str

    def outputs(self) -> AsyncIterator[Any]: ...
    async def cancel(self) -> None: ...
    async def retire(self) -> None: ...


@dataclass
class Observation:
    epoch: int
    obs_seq: int
    capture_step: int
    capture_age_ticks: float
    obs: dict
    queued_at: float
    resume_token: str | None = None


@dataclass
class Active:
    observation: Observation
    job: PolicyJob
    started_at: float
    status: str | None = None
    abort_at: float | None = None


class PolicyStream:
    def __init__(
        self, start: Callable[[Observation], PolicyJob], send, *, timeout: float = 10.0, writer_limit: int = 32
    ) -> None:
        if writer_limit < 1 or timeout <= 0:
            raise ValueError("writer_limit and timeout must be positive")
        self.start, self.send, self.timeout = start, send, timeout
        self.epoch = 0
        self.last_seq = -1
        self.pending: Observation | None = None
        self.active: Active | None = None
        self.closed = False
        self.failure: BaseException | None = None
        self._reset_acks: list[int] = []
        self._wake = asyncio.Event()
        self._out: asyncio.Queue = asyncio.Queue(writer_limit)
        self._writer = asyncio.create_task(self._write())
        self._coordinator = asyncio.create_task(self._coordinate())

    def _emit(self, message: dict, fence: Active | None = None) -> None:
        if not self.closed:
            self._out.put_nowait((message, fence))

    async def _write(self) -> None:
        try:
            while True:
                message, fence = await self._out.get()
                try:
                    if not self.closed and (
                        fence is None or (fence.status in (None, "completed") and fence.observation.epoch == self.epoch)
                    ):
                        await asyncio.wait_for(self.send(message), self.timeout)
                finally:
                    self._out.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure = exc
            self.closed = True
            self._invalidate("aborted")
            self._wake.set()

    def _invalidate(self, status: str) -> None:
        if self.active is not None and self.active.status is None:
            self.active.status = status
            self.active.abort_at = time.monotonic()

    async def receive(self, message: dict) -> None:
        if self.closed:
            raise RuntimeError("policy stream is closed")
        kind = message.get("type")
        if kind == "observe":
            epoch, seq = message.get("epoch"), message.get("obs_seq")
            if type(epoch) is not int or type(seq) is not int or seq < 0:
                raise ValueError("epoch and obs_seq must be nonnegative integers")
            if epoch != self.epoch or seq <= self.last_seq:
                raise ValueError("stale epoch or non-increasing obs_seq")
            if not isinstance(message.get("obs"), dict):
                raise ValueError("obs must be a map")
            step, age = message.get("capture_step"), message.get("capture_age_ticks")
            if type(step) is not int or step < 0 or type(age) not in (int, float) or not math.isfinite(age) or age < 0:
                raise ValueError("capture_step/age must be nonnegative")
            if type(message.get("urgent", False)) is not bool:
                raise ValueError("urgent must be boolean")
            self.last_seq = seq
            self.pending = Observation(epoch, seq, step, age, message["obs"], time.monotonic())
            if message.get("urgent", False):
                self._invalidate("superseded")
        elif kind == "abort":
            seq = message.get("obs_seq")
            if type(seq) is not int:
                raise ValueError("abort requires obs_seq")
            if self.pending is not None and self.pending.obs_seq == seq:
                self.pending = None
            if self.active is not None and self.active.observation.obs_seq == seq:
                self._invalidate("aborted")
        elif kind == "reset":
            if len(self._reset_acks) >= self._out.maxsize:
                raise ValueError("too many unacknowledged resets")
            self.epoch += 1
            self.last_seq = -1
            self.pending = None
            self._invalidate("aborted")
            self._reset_acks.append(self.epoch)
        else:
            raise ValueError("expected observe, abort or reset")
        self._wake.set()

    async def _consume(self, active: Active) -> Any:
        result = None
        async for output in active.job.outputs():
            result = output
        return result

    async def _retire(self, active: Active, task: asyncio.Task) -> Any:
        try:
            if active.abort_at is not None:
                await active.job.cancel()
            return await task
        finally:
            # An orchestrator terminal can be synthetic; always use the barrier.
            await active.job.retire()

    async def _coordinate(self) -> None:
        task = None
        try:
            while not self.closed:
                if self.active is None:
                    for epoch in self._reset_acks:
                        self._emit({"type": "reset", "epoch": epoch})
                    self._reset_acks.clear()
                    if self.pending is None:
                        self._wake.clear()
                        await self._wake.wait()
                        continue
                    obs, self.pending = self.pending, None
                    job = self.start(obs)
                    active = self.active = Active(obs, job, time.monotonic())
                    self._emit(
                        {"type": "accepted", "request_id": job.request_id, "epoch": obs.epoch, "obs_seq": obs.obs_seq}
                    )
                    task = asyncio.create_task(self._consume(active))
                active = self.active
                if not task.done() and active.status is None:
                    self._wake.clear()
                    wake = asyncio.create_task(self._wake.wait())
                    try:
                        await asyncio.wait((task, wake), return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        wake.cancel()
                        await asyncio.gather(wake, return_exceptions=True)
                    if not task.done() and active.status is None:
                        continue
                result = None
                try:
                    result = await asyncio.wait_for(self._retire(active, task), self.timeout)
                    status = active.status or "completed"
                except Exception as exc:
                    status = "error"
                    # A failed cancellation/retirement cannot admit another job.
                    self.failure = exc
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                timing = {
                    "worker_gpu_ms": getattr(active.job, "worker_gpu_ms", None),
                    "queue_wait_ms": (active.started_at - active.observation.queued_at) * 1000,
                    "inference_ms": (time.monotonic() - active.started_at) * 1000,
                    "abort_to_worker_exit_ms": (
                        (time.monotonic() - active.abort_at) * 1000
                        if active.abort_at is not None and status != "error"
                        else None
                    ),
                }
                active.status = status
                obs = active.observation
                identity = {"request_id": active.job.request_id, "epoch": obs.epoch, "obs_seq": obs.obs_seq}
                if status == "completed":
                    if result is None:
                        status = active.status = "error"
                    else:
                        self._emit(
                            {
                                "type": "actions",
                                **identity,
                                "capture_step": obs.capture_step,
                                "capture_age_ticks": obs.capture_age_ticks,
                                "actions": result,
                                "timing": timing,
                            },
                            active,
                        )
                self._emit({"type": "done", **identity, "status": status, "timing": timing})
                if (
                    status == "superseded"
                    and self.pending is not None
                    and self.pending.epoch == obs.epoch
                    and self.pending.obs.get("prompt") == obs.obs.get("prompt")
                ):
                    self.pending.resume_token = getattr(active.job, "continuation_token", None)
                self.active = None
                task = None
                if self.failure is not None:
                    await asyncio.wait_for(self._out.join(), self.timeout)
                    self.closed = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure = exc
            self.closed = True
        finally:
            if self.active is not None and task is not None:
                self._invalidate("aborted")
                try:
                    await asyncio.wait_for(self._retire(self.active, task), self.timeout)
                except Exception as exc:
                    self.failure = exc
                self.active = None
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def close(self) -> None:
        self.closed = True
        self.pending = None
        self._invalidate("aborted")
        self._wake.set()
        await self._coordinator
        self._writer.cancel()
        await asyncio.gather(self._writer, return_exceptions=True)
