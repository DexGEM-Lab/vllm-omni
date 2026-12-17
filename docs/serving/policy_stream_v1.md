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

## Opt-in action-latent continuation (experimental)

Set `obs.sampling_params.warm_start_ratio` on **both** the interruptible
observation and its replacement, e.g. `{"num_inference_steps": 8,
"warm_start_ratio": 0.75}`. Zero (default) keeps full cold inference. The
ratio caps the fraction of the original steps that may be skipped; it is
not a convex average of two final command chunks. `capture_step` must index
controller ticks in the same units as consecutive action rows. The client
continues to own already-issued commands and elapsed-row selection.

A superseded job may leave one small detached action tensor and clean
estimate on CPU, never its solver or video. Only the next
same-task, same-epoch admission receives its private handoff token, and only
a recent snapshot (<2 s) at a completed, non-final denoise boundary with
matching schedule/shape and overlapping ticks is usable. A miss, including
cancellation during prefill, uses the full noise schedule. No client provides
an old request ID or latent tensor. Another rollout may evict the single slot, not consume it.

* **Cosmos3 Nano LIBERO** uses the official frame-wise incremental 16×10
  action convention. Shift overlap to the new capture tick. Where progress
  exceeds the ratio cap, restore the earlier sigma's flow signal coefficient
  and noise variance using fresh noise. Uncovered action rows start at
  `sigma * noise` (zero clean prior); a newly encoded frame anchors a
  stationary prior for the visual future. Restart a **fresh** Flow-UniPC
  solver at `set_begin_index(k)` with first-order bootstrap. `RTC_RESUME`,
  `RTC_MISS`, and `RTC_DELTA` identify hits, fallbacks, and normalized-XYZ
  deviation from the cancelled clean estimate. This is initialization,
  **not** hard prefix clamping or soft RTC guidance at every model step.
* **π0.5** rebuilds its observation/state prefix and resumes the remaining
  Euler schedule. The staged absolute-action checkpoint is supported;
  state-relative action checkpoints require rebasing and are rejected. No
  cross-observation reuse of bidirectional image/text K/V.

`worker_gpu_ms` for a superseded request measures its entire interrupted
forward span, **not** net waste after continuation; the remaining-step count
and replacement timing must be read alongside it.

`obs.sampling_params.reuse_text_kv` defaults on for eligible Nano RTC handoffs
and can be disabled explicitly. Set it to true without other RTC knobs for
the *same* exact-text optimization on a cold replacement. It retains the exact *trimmed UND
language* K/V (up to 32 MiB, detached contiguous CPU copy) with the one-use
snapshot. Identical token IDs, mask, geometry, device and dtype are required;
LoRA, weight transfer and mixed precision are not supported. After a hit the
new visual conditioning and GEN RoPE still recompute. This is not a long-lived
session cache or reuse of changing vision/action tokens. Keep it off to measure
continuation quality independently of conditioning speed.


## Committed prefix and suffix-only evaluations (experimental, Nano LIBERO)

A streaming client can send `obs.sampling_params.committed_actions`: 1–8
finite normalized 10-component LIBERO command rows aligned to `capture_step`.
They are **already issued**, not the cancelled object's predicted trajectory.
The executor must honor those exact ticks (including across invalidation) and
still skip elapsed rows. Use a zero relative pose and preserve the gripper for
an issued hold, converting via the checkpoint's quantile stats. Never pass
unnormalized `env.step` commands, commands from another action convention, or
unissued rows. Neither these rows nor the sampling knobs apply to legacy
inference. The server caps the absolute normalized input at 32.

At each model evaluation softly project the prefix (`lerp` weight 0.8) onto
`(1-sigma)*target + sigma*initial_prefix_noise`; project toward the target at
sigma zero. Uncommitted rows are never guided or copied from an old plan.
With `warm_start_ratio > 0` and an eligible supersession, the **noise level
only** is carried: new suffix starts at `sigma * fresh_noise` (zero clean
prior), video is anchored to the fresh frame as in warm continuation. With
ratio zero or an ineligible handoff, start from the full schedule.

Optional `rtc_anchors` controls within-request GEN work; default 0 keeps dense
joint evaluation at every step. `-1` caches only the committed action rows'
layer K/V after the first full evaluation and excludes those queries and MLP
rows on subsequent evaluations. A **positive** A computes A evenly spaced
full joint evaluations and runs only the uncommitted suffix through GEN on
other steps. Those suffix queries keep their original rotary positions and
attend to the most recent anchor's visual and committed K/V in addition to
text. This also holds the visual stack output on compact steps, and is
**approximate**, not equivalent to full joint attention. Each step still
performs a real transformer evaluation of the suffix. K/V for these noisy
tokens is never shared across requests. Scope: single-device B=1 CFG=1,
fixed precision, no grouped/cache-DiT acceleration. `RTC_PREFIX` logs executed
full/compact counts and the actual starting index, including cold fallbacks.
