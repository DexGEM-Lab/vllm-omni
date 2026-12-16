# SPDX-License-Identifier: Apache-2.0
"""AsyncOmni adapter; intentionally separate from the dependency-free reducer."""
import asyncio


class EnginePolicyJob:
    def __init__(self, serving, request):
        self.serving, self.request = serving, request
        self.request_id = request.request_id
        self.submitted = asyncio.get_running_loop().create_future()
        self.terminal = asyncio.Event()

    async def outputs(self):
        result = None
        try:
            async for output in self.serving.engine_client.generate(
                prompt=self.request.prompt,
                request_id=self.request_id,
                sampling_params_list=[self.request.sampling_params],
                submitted=self.submitted,
            ):
                multimodal = getattr(output, "multimodal_output", None) or {}
                if multimodal.get("actions") is not None:
                    result = output
            if result is not None:
                yield self.serving._extract_actions(result)
        finally:
            self.terminal.set()

    async def cancel(self):
        # Do not abort before the stage sender cache has observed submission.
        done = asyncio.create_task(self.terminal.wait())
        try:
            await asyncio.wait((self.submitted, done), return_when=asyncio.FIRST_COMPLETED)
            if self.submitted.done():
                self.submitted.result()
                await self.serving.engine_client.abort(self.request_id, timeout=10.0)
        finally:
            done.cancel()
            await asyncio.gather(done, return_exceptions=True)

    async def retire(self):
        # This RPC traverses the stage channel after abort and is executed by
        # DiffusionEngine's busy loop AFTER execute_batch returns. The worker
        # additionally drains device work. A frontend terminal is insufficient.
        await self.serving.engine_client._engine_core_rpc(
            "synchronize_device", stage_ids=[0], timeout=10.0, kwargs={"timeout": 10.0}
        )
