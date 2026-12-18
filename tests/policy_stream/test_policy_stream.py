import asyncio
import subprocess
import sys

import pytest

from vllm_omni.entrypoints.openpi.policy_stream import PolicyStream

pytestmark = pytest.mark.asyncio


class FakeJob:
    def __init__(self, obs, jobs):
        self.request_id = f"job-{obs.epoch}-{obs.obs_seq}"
        self.release = asyncio.Event()
        self.exited = asyncio.Event()
        self.cancelled = False
        self.value = obs.obs_seq
        jobs.append(self)

    async def outputs(self):
        await self.release.wait()
        # Deliberately yield a late output even after cancellation.
        yield [[self.value]]

    async def cancel(self):
        self.cancelled = True
        self.release.set()

    async def retire(self):
        await self.exited.wait()


async def spin(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(0)


def observe(seq, **kwargs):
    return dict(type="observe", epoch=0, obs_seq=seq, capture_step=seq, capture_age_ticks=0, obs={}, **kwargs)


def setup(**kwargs):
    jobs, messages = [], []

    async def send(message):
        messages.append(message)

    stream = PolicyStream(lambda obs: FakeJob(obs, jobs), send, **kwargs)
    return stream, jobs, messages


async def finish(job):
    job.release.set()
    job.exited.set()


async def test_dependency_light_import():
    from importlib.util import find_spec

    if find_spec("vllm") is not None:
        pytest.skip("runtime installed; dependency-free import is exercised in the lightweight venv")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import vllm_omni.entrypoints.openpi.policy_stream; "
                "assert 'torch' not in sys.modules and 'vllm' not in sys.modules"
            ),
        ],
        check=True,
    )


async def test_coalescing_and_exactly_one_done():
    stream, jobs, messages = setup()
    try:
        for seq in range(4):
            await stream.receive(observe(seq))
        await spin(lambda: len(jobs) == 1)
        assert jobs[0].value == 3
        await finish(jobs[0])
        await spin(lambda: any(m["type"] == "done" for m in messages))
        assert [m["type"] for m in messages] == ["accepted", "actions", "done"]
        assert messages[-1]["status"] == "completed"
    finally:
        await stream.close()


async def test_urgent_waits_for_worker_exit_and_fences_late_output():
    stream, jobs, messages = setup()
    try:
        await stream.receive(observe(1))
        await spin(lambda: len(jobs) == 1)
        await stream.receive(observe(2, urgent=True))
        await spin(lambda: jobs[0].cancelled)
        await asyncio.sleep(0.005)
        assert len(jobs) == 1  # iterator ended, but worker has not retired
        jobs[0].exited.set()
        await spin(lambda: len(jobs) == 2)
        await finish(jobs[1])
        await spin(lambda: sum(m["type"] == "done" for m in messages) == 2)
        assert [m["obs_seq"] for m in messages if m["type"] == "actions"] == [2]
        assert [m["status"] for m in messages if m["type"] == "done"] == ["superseded", "completed"]
        assert messages[1]["timing"]["abort_to_worker_exit_ms"] >= 0
    finally:
        for job in jobs:
            job.exited.set()
        await stream.close()


async def test_ordinary_observation_does_not_cancel():
    stream, jobs, messages = setup()
    try:
        await stream.receive(observe(1))
        await spin(lambda: len(jobs) == 1)
        await stream.receive(observe(2))
        await stream.receive(observe(3))
        assert not jobs[0].cancelled
        await finish(jobs[0])
        await spin(lambda: len(jobs) == 2)
        assert jobs[1].value == 3
        await finish(jobs[1])
    finally:
        await stream.close()


async def test_abort_active_and_pending():
    stream, jobs, messages = setup()
    try:
        await stream.receive(observe(1))
        await spin(lambda: len(jobs) == 1)
        await stream.receive(observe(2))
        await stream.receive(dict(type="abort", obs_seq=2))
        await stream.receive(dict(type="abort", obs_seq=1))
        jobs[0].exited.set()
        await spin(lambda: any(m["type"] == "done" for m in messages))
        assert messages[-1]["status"] == "aborted"
        assert len(jobs) == 1
    finally:
        await stream.close()


async def test_reset_epoch_fence_and_ack_after_retirement():
    stream, jobs, messages = setup()
    try:
        await stream.receive(observe(1))
        await spin(lambda: len(jobs) == 1)
        await stream.receive(observe(2))
        await stream.receive(dict(type="reset"))
        with pytest.raises(ValueError):
            await stream.receive(observe(3))
        await stream.receive({**observe(0), "epoch": 1})
        await spin(lambda: jobs[0].cancelled)
        assert not any(m["type"] == "reset" for m in messages)
        jobs[0].exited.set()
        await spin(lambda: len(jobs) == 2)
        await finish(jobs[1])
        await spin(lambda: any(m["type"] == "actions" for m in messages))
        assert all(m["epoch"] == 1 for m in messages if m["type"] == "actions")
        assert next(m for m in messages if m["type"] == "reset")["epoch"] == 1
    finally:
        for job in jobs:
            job.exited.set()
        await stream.close()


async def test_disconnect_cleans_up_without_reply():
    stream, jobs, messages = setup()
    await stream.receive(observe(1))
    await spin(lambda: any(m["type"] == "accepted" for m in messages))
    before = list(messages)
    jobs[0].exited.set()
    await stream.close()
    assert jobs[0].cancelled
    assert messages == before
    assert stream.active is None


async def test_retirement_timeout_fails_closed():
    stream, jobs, messages = setup(timeout=0.02)
    await stream.receive(observe(1))
    await spin(lambda: len(jobs) == 1)
    await stream.receive(observe(2, urgent=True))
    await spin(lambda: stream.closed)
    assert len(jobs) == 1
    assert [m["status"] for m in messages if m["type"] == "done"] == ["error"]
    assert isinstance(stream.failure, TimeoutError)
    await stream.close()


async def test_reject_duplicate_sequences():
    stream, jobs, messages = setup()
    await stream.receive(observe(1))
    with pytest.raises(ValueError):
        await stream.receive(observe(1))
    await stream.close()


async def test_fake_denoiser_polls_at_next_boundary():
    entered, next_boundary = asyncio.Event(), asyncio.Event()
    jobs, messages = [], []

    class Denoiser(FakeJob):
        def check_cancellation(self):
            if self.cancelled:
                raise RuntimeError("cancelled at denoising boundary")

        async def outputs(self):
            try:
                self.check_cancellation()  # before prepare/prefix
                for step in range(4):
                    self.check_cancellation()  # before expensive step
                    entered.set()
                    await next_boundary.wait()
                    next_boundary.clear()
                    self.check_cancellation()  # after scheduler/mask update
                yield [[self.value]]
            except RuntimeError:
                if not self.cancelled:
                    raise
                # Model runner translates its cancellation exception to a
                # terminal aborted output, consumed by the engine adapter.
                return
            finally:
                self.exited.set()

        async def cancel(self):
            self.cancelled = True

    async def send(message):
        messages.append(message)

    stream = PolicyStream(lambda obs: Denoiser(obs, jobs), send)
    await stream.receive(observe(1))
    await entered.wait()
    await stream.receive(dict(type="abort", obs_seq=1))
    await spin(lambda: jobs[0].cancelled)
    assert not jobs[0].exited.is_set()
    next_boundary.set()
    await spin(lambda: any(m["type"] == "done" for m in messages))
    assert messages[-1]["status"] == "aborted"
    assert jobs[0].exited.is_set()
    await stream.close()


async def test_reset_fences_actions_already_waiting_in_writer():
    jobs, messages = [], []
    blocked, release_writer = asyncio.Event(), asyncio.Event()

    async def send(message):
        if message["type"] == "accepted":
            blocked.set()
            await release_writer.wait()
        messages.append(message)

    stream = PolicyStream(lambda obs: FakeJob(obs, jobs), send)
    try:
        await stream.receive(observe(1))
        await blocked.wait()
        await finish(jobs[0])
        await spin(lambda: stream.active is None)
        await stream.receive(dict(type="reset"))
        release_writer.set()
        await spin(lambda: any(m["type"] == "reset" for m in messages))
        assert not any(m["type"] == "actions" for m in messages)
        assert sum(m["type"] == "done" for m in messages) == 1
    finally:
        release_writer.set()
        await stream.close()


async def test_bounded_writer_overflow_fails_closed_without_replacement():
    jobs = []
    blocked = asyncio.Event()

    async def send(message):
        blocked.set()
        await asyncio.Event().wait()

    stream = PolicyStream(lambda obs: FakeJob(obs, jobs), send, writer_limit=1)
    await stream.receive(observe(1))
    await blocked.wait()
    await stream.receive(observe(2))
    await finish(jobs[0])
    await spin(lambda: stream.closed)
    assert isinstance(stream.failure, asyncio.QueueFull)
    assert len(jobs) == 1
    await stream.close()


@pytest.mark.parametrize("age", [float("nan"), float("inf"), -1, True])
async def test_reject_invalid_capture_age(age):
    stream, jobs, messages = setup()
    with pytest.raises(ValueError):
        await stream.receive({**observe(1), "capture_age_ticks": age})
    await stream.close()


@pytest.mark.parametrize(
    "same_prompt,reset,expected", [(True, False, True), (False, False, False), (True, True, False)]
)
async def test_snapshot_handoff_is_only_to_same_task_and_epoch(same_prompt, reset, expected):
    jobs, received = [], []

    def start(obs):
        received.append(obs.resume_token)
        job = FakeJob(obs, jobs)
        job.continuation_token = "private-token"
        return job

    async def send(_):
        pass

    stream = PolicyStream(start, send)
    try:
        await stream.receive({**observe(1), "obs": {"prompt": "a"}})
        await spin(lambda: len(jobs) == 1)
        await stream.receive({**observe(2, urgent=True), "obs": {"prompt": "a" if same_prompt else "b"}})
        await spin(lambda: jobs[0].cancelled)
        if reset:
            await stream.receive({"type": "reset"})
            await stream.receive({**observe(0), "epoch": 1, "obs": {"prompt": "a"}})
        jobs[0].exited.set()
        await spin(lambda: len(jobs) == 2)
        assert received == [None, "private-token" if expected else None]
        await finish(jobs[1])
    finally:
        for job in jobs:
            await finish(job)
        await stream.close()
