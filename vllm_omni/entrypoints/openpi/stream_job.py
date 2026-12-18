# SPDX-License-Identifier: Apache-2.0
"""AsyncOmni adapter; intentionally separate from the dependency-free reducer."""

import asyncio


class EnginePolicyJob:
    def __init__(self, serving, request):
        self.serving, self.request = serving, request
        self.request_id = request.request_id
        self.submitted = asyncio.get_running_loop().create_future()
        self.terminal = asyncio.Event()
        self.internal_ids = []
        self.worker_gpu_ms = None

    def _capture_internal_ids(self):
        self.internal_ids = [
            state.request_id
            for state in self.serving.engine_client.request_states.values()
            if state.external_request_id == self.request_id
        ]

    async def outputs(self):
        result = None
        try:
            async for output in self.serving.engine_client.generate(
                prompt=self.request.prompt,
                request_id=self.request_id,
                sampling_params_list=[self.request.sampling_params],
                submitted=self.submitted,
            ):
                self._capture_internal_ids()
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
                self._capture_internal_ids()
                if not self.internal_ids and not self.terminal.is_set():
                    raise RuntimeError("Cannot establish policy request retirement identity")
                await self.serving.engine_client.abort(self.request_id, timeout=10.0)
        finally:
            done.cancel()
            await asyncio.gather(done, return_exceptions=True)

    async def retire(self):
        # Wait for the exact stage task, including input preparation/admission,
        # then a busy-loop worker/device barrier. Frontend terminals can be
        # synthetic and an executor-only barrier could overtake preprocessing.
        results = await self.serving.engine_client._engine_core_rpc(
            "policy_request_retired", stage_ids=[0], args=(self.internal_ids,), timeout=10.0
        )

        def collect(value):
            if isinstance(value, (list, tuple)):
                return [item for child in value for item in collect(child)]
            if isinstance(value, dict):
                return [value[rid] for rid in self.internal_ids if rid in value]
            return []

        values = collect(results)
        if values:
            self.worker_gpu_ms = max(values)
