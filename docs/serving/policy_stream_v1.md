# OpenPI policy_stream_v1 (experimental)

This branch is based on v0.34.0. Legacy OpenPI is still the default. No sampler,
solver, noise schedule, or action postprocessing changes are made.

Enable `model_config.policy_server_config.policy_stream: true` in the diffusion
stage deploy config. PR1 supports one diffusion stage, `max_num_seqs: 1`, one
worker, and `Cosmos3OmniDiffusersPipeline` (CFG=1) or `Pi05Pipeline`. Cosmos policy
cancellation checkpoints are in its no-CFG action loop, not its video/CFG loops.
No automatic age-based preemption is performed.

## Negotiation and messages

Connect to `/v1/realtime/robot/openpi` offering the WebSocket subprotocol
`policy_stream_v1`. The server selects it only when the deploy flag is true.
Its initial MessagePack config then includes `protocol: policy_stream_v1` and
`epoch: 0`. Send the explicit MessagePack handshake
`{type: handshake, protocol: policy_stream_v1}` before any observations.
Without both opt-ins the server retains the legacy config/ndarray wire path;
the deploy-only `policy_stream` knob is omitted from legacy metadata.

Send MessagePack maps:

- `{type: observe, epoch, obs_seq, capture_step, capture_age_ticks, urgent: false, obs}`.
  `obs_seq` strictly increases within the current epoch. `obs` is the ordinary
  model observation map. Ordinary observations overwrite one pending slot.
  `urgent: true` immediately fences active output and requests cancellation.
- `{type: abort, obs_seq}` targets the current epoch's matching active/pending observation.
- `{type: reset}` advances the epoch, drops pending input and fences active output.

Only admitted requests receive `accepted{request_id,epoch,obs_seq}`. Overwritten
pending observations receive no messages. Each started request has exactly one
`done{request_id,epoch,obs_seq,status,timing}`, with `status` one of `completed`,
`superseded`, `aborted`, or `error`. A completed request first receives
`actions{request_id,epoch,obs_seq,capture_step,capture_age_ticks,actions,timing}`.
Arrays use the existing OpenPI NumPy marker encoding. Reset acknowledges with
`{type: reset, epoch}` only after active retirement. Disconnect performs the same
cleanup without replies.

Timing is server-monotonic elapsed milliseconds: `queue_wait_ms`,
`inference_ms` (admission through worker-retirement confirmation, including stage
queue/transport), and nullable `abort_to_worker_exit_ms` (invalidation through
confirmed stage-task/device drain). These are not cross-host timestamps.

## Retirement and bounded work

The coordinator constructs an engine request before admission, retaining its
unique engine ID independently from observation/epoch identity. It waits for
`generate(submitted=...)` before aborting and captures the internal stage IDs
before frontend cleanup. `policy_request_retired` waits the exact stage dispatch
tasks, including pre-admission preprocessing, then executes a worker/device
barrier serialized by the diffusion busy loop. Single-stage serving defaults to
`InlineStageDiffusionClient`; `StageDiffusionProc` is the subprocess alternative.
Both handle this RPC at the dispatch-task owner; it must never be forwarded as a
worker method. Iterator completion alone is not retirement. Timeout or cancellation-send failure fails the connection closed;
no replacement is submitted. The writer has a bounded queue and send timeout.

Streaming policy denoising uses a CUDA stream completion event to permit at most
one enqueued step. Successful boundaries do not synchronize the whole device;
cancellation drains it using the existing cancellation implementation. Temporary
Cosmos K/V and step metadata remain owned by the existing `finally` cleanup.

## CPU tests

In a venv containing `numpy msgpack websockets pytest pytest-asyncio`, from the
checkout root:

```sh
python -m pytest -o addopts='' --confcutdir=tests/policy_stream \
  tests/policy_stream -q --asyncio-mode=auto
```

The reducer and fake-denoiser tests import without torch/vLLM. Tests include
coalescing, ordinary non-preemption, urgent supersession, abort/reset/disconnect,
exactly-one terminals, late output fencing, retirement timeouts, pre-admission
retirement ordering and multiprocess SHM cancellation. The dependency-free-import
test is skipped in a runtime with vLLM installed, where package initialization
intentionally enables the existing vLLM integration.

PR2: profile automatic age-based admission, paired policy quality and executor
hold behavior; exact prefix reuse, RTC and early fragments are independent later
changes, not capabilities of PR1.
