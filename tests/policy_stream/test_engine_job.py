import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openpi.stream_job import EnginePolicyJob

pytestmark = pytest.mark.asyncio


async def test_abort_waits_for_submission_then_explicit_worker_barrier():
    submitted_gate, worker_exit = asyncio.Event(), asyncio.Event()
    calls = []

    class Engine:
        request_states = {
            "internal-id": SimpleNamespace(request_id="internal-id", external_request_id="unique-engine-id")
        }

        async def generate(self, *, submitted, **kwargs):
            await submitted_gate.wait()
            submitted.set_result(None)
            await worker_exit.wait()
            yield SimpleNamespace(multimodal_output={"actions": [[1]]})

        async def abort(self, request_id, **kwargs):
            calls.append(("abort", request_id))
            # Synthetic terminal is distinct from real worker exit.

        async def _engine_core_rpc(self, method, **kwargs):
            assert kwargs["args"] == (["internal-id"],)
            calls.append(("barrier", method))
            await worker_exit.wait()

    serving = SimpleNamespace(
        engine_client=Engine(), _extract_actions=lambda result: result.multimodal_output["actions"]
    )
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
    assert calls == [("abort", "unique-engine-id"), ("barrier", "policy_request_retired")]


async def test_stage_retirement_cannot_overtake_input_preparation():
    from vllm_omni.diffusion.cancellation import wait_request_tasks

    admitted, exited = asyncio.Event(), asyncio.Event()

    async def stage_dispatch():
        await admitted.wait()  # inputs not yet in the engine scheduler
        await exited.wait()

    dispatch = asyncio.create_task(stage_dispatch())
    barrier = asyncio.create_task(wait_request_tasks({"internal-id": dispatch}, ["internal-id"], 1))
    await asyncio.sleep(0)
    assert not barrier.done()
    admitted.set()
    await asyncio.sleep(0)
    assert not barrier.done()
    exited.set()
    await barrier


async def test_retirement_timeout_does_not_cancel_stage_dispatch():
    from vllm_omni.diffusion.cancellation import wait_request_tasks

    exited = asyncio.Event()
    dispatch = asyncio.create_task(exited.wait())
    with pytest.raises(TimeoutError):
        await wait_request_tasks({"id": dispatch}, ["id"], 0.001)
    assert not dispatch.cancelled() and not dispatch.done()
    exited.set()
    await dispatch


@pytest.mark.parametrize("transport", ["inline", "subprocess"])
async def test_runtime_stage_rpc_waits_dispatch_before_device_barrier(transport):
    pytest.importorskip("vllm")
    from concurrent.futures import ThreadPoolExecutor

    if transport == "inline":
        from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient

        cls, method, tasks_attr = InlineStageDiffusionClient, "collective_rpc_async", "_tasks"
    else:
        from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc

        cls, method, tasks_attr = StageDiffusionProc, "_handle_collective_rpc", "_active_tasks"
    client = cls.__new__(cls)
    calls = []
    exited = asyncio.Event()
    dispatch = asyncio.create_task(exited.wait())
    setattr(client, tasks_attr, {"internal-id": dispatch})
    client._engine = SimpleNamespace(collective_rpc=lambda *args: calls.append(args))
    client._executor = ThreadPoolExecutor(max_workers=1)
    try:
        barrier = asyncio.create_task(getattr(client, method)("policy_request_retired", 1, (["internal-id"],), {}))
        await asyncio.sleep(0)
        assert not barrier.done() and calls == []
        exited.set()
        await barrier
        assert calls[0][0] == "policy_request_metrics"
        assert calls[0][2] == (["internal-id"],)
    finally:
        exited.set()
        await dispatch
        client._executor.shutdown()
