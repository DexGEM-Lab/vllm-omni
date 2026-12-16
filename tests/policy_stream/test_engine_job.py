import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openpi.stream_job import EnginePolicyJob

pytestmark = pytest.mark.asyncio


async def test_abort_waits_for_submission_then_explicit_worker_barrier():
    submitted_gate, worker_exit = asyncio.Event(), asyncio.Event()
    calls = []

    class Engine:
        async def generate(self, *, submitted, **kwargs):
            await submitted_gate.wait()
            submitted.set_result(None)
            await worker_exit.wait()
            yield SimpleNamespace(multimodal_output={"actions": [[1]]})

        async def abort(self, request_id, **kwargs):
            calls.append(("abort", request_id))
            # Synthetic terminal is distinct from real worker exit.

        async def _engine_core_rpc(self, method, **kwargs):
            calls.append(("barrier", method))
            await worker_exit.wait()

    serving = SimpleNamespace(engine_client=Engine(), _extract_actions=lambda result: result.multimodal_output["actions"])
    request = SimpleNamespace(request_id="unique-engine-id", prompt="x", sampling_params=object())
    job = EnginePolicyJob(serving, request)
    async def consume():
        return [value async for value in job.outputs()]
    run = asyncio.create_task(consume())
    cancel = asyncio.create_task(job.cancel())
    await asyncio.sleep(0)
    assert calls == []
    submitted_gate.set()
    await cancel
    barrier = asyncio.create_task(job.retire())
    await asyncio.sleep(0)
    assert not barrier.done()
    worker_exit.set()
    await barrier
    assert await run == [[[1]]]
    assert calls == [("abort", "unique-engine-id"), ("barrier", "synchronize_device")]
