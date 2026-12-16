# T2 PR1 — cancel-and-replace policy streaming

## Delivery

- Fork: https://github.com/DexGEM-Lab/vllm-omni/tree/skydive/policy-stream-v1
- Draft PR: https://github.com/DexGEM-Lab/vllm-omni/pull/1
- Base: v0.34.0 (`06a28821a7f72bdb436c3df656b10f67fded0846`); PR targets `main`, the fork default.
- Fork checkpoints: `7939780`, `ff6bcbe`, `a7fbac3`, `d7fce02`, `4c82479`, `83262a7`, `645c004` (all pushed). GPU-tested code is `83262a7`; final `645c004` adds documentation only.
- Engine branch: `policy-stream-v1`; commits `4268868`, `d96ca6f`, `70713be` (all pushed).

## Implemented

The server requires both deploy `model_config.policy_server_config.policy_stream: true`
and the offered WebSocket subprotocol, followed by an explicit MessagePack
`{type: handshake, protocol: policy_stream_v1}`. Legacy metadata omits the deploy
knob and the legacy infer/reset/ndarray path remains the default.

The dependency-free `entrypoints/openpi/policy_stream.py` owns one latest mailbox,
one active inference, an ordered bounded writer, monotonic observation sequences,
epoch/reset fences, urgent-only supersession and targeted abort. Coalesced pending
observations produce no replies. Admitted requests have accepted/action/terminal
identities; completed, superseded, aborted and error terminals are supported. Reset
waits for active retirement; disconnect performs the same cleanup without replies.
Queued old-epoch actions are checked again at writer dequeue.

Worker retirement does not trust frontend iterator completion. The adapter waits
for submission and captures internal request IDs before abort. The stage RPC
`policy_request_retired` waits those exact dispatch tasks, including preprocessing
before scheduler admission, then performs a busy-loop-serialized worker/device
barrier. This closes a race an executor-only barrier would miss. Cancellation-send
failure or retirement timeout fails closed, without admitting replacement work.

Cosmos3 and Pi05 declare cancellation capability. Checks precede expensive prepare/
prefix and launches, and run after policy denoising scheduler/mask updates. The
Cosmos checkpoints are scoped to the no-CFG action loop. Streaming requests alone
cap GPU launch-ahead with a stream completion event, not a whole-device sync on
every successful step. Existing cancellation drains and Cosmos finally-cleanup
remain authoritative; sampler math and legacy schedules are unchanged.

Timing includes queue wait, admission-through-retirement inference milliseconds,
and invalidation-to-confirmed-worker-exit milliseconds. Admission rejects unsupported
model/topology combinations: one diffusion stage, B=1, one worker, CFG=1 Cosmos.
No automatic age heuristic, prefix reuse, RTC, or early fragments are enabled.

Engine `StreamingOpenPIWSBackend` is opt-in with `--config policy_stream=true
policy_tick_ms=50`; legacy `OpenPIWSBackend` remains default. The streaming session
forwards the latest complete observation independently of inference and ignores
legacy max_inflight admission. Chunks retain the full horizon, original frame/capture
identity, request ID and timing; terminal status becomes `policy.done`. Elapsed-time
alignment is not replaced or pre-truncated. Programmatic clients can urgently
observe, abort and reset; reset waits for the new-epoch acknowledgment. Transport
closure surfaces a terminal session error.

## Tests

Dev box venv `/tmp/skydive-t2-venv`:

- Fork protocol/adapter/SHM tests: **20 passed, 2 skipped** (no torch/vLLM installed; the two skipped transport-adapter tests run in the official image).
- Engine suite: **61 passed** (includes five fake streaming-server tests).
- LIBERO adapter regression suite: **54 passed, 1 skipped**.

Fork command:

```sh
cd /tmp/skydive-t2-impl/vllm-omni
/tmp/skydive-t2-venv/bin/python -m pytest -o addopts='' \
  --confcutdir=tests/policy_stream tests/policy_stream -q --asyncio-mode=auto
```

Coverage includes latest-only coalescing, no ordinary preemption, urgent supersession,
active/pending abort, epoch/reset fencing, disconnect cleanup, one done per admitted
request, late outputs, synthetic terminal versus worker exit, pre-admission retirement,
retirement timeout without cancelling stage dispatch, bounded-writer overload and
writer-dequeue epoch fencing, invalid ages, and cross-process shared cancellation.

## omni3 integration evidence

Runner hostname: `rayjob-20261216230508-84yy-95jdl-h3-worker-worker-f9fjr`, one RTX PRO
5000 (73,415 MiB reported), official vLLM/vLLM-Omni 0.34 environment.

- seq 1: archived fork overlay, editable `--no-deps --no-build-isolation` install,
  `import vllm_omni.entrypoints.openpi.serving` succeeded (`SERVING_IMPORT_OK`). Initial
  test invocation exposed missing pytest-asyncio, subsequently installed.
- seq 2: boto3 verified and downloaded **33 files / 32.93 GB** from
  `s3://dexgemdlc-model-1515209762/skydive/cosmos3NanoLibero10Diffusers/`.
- seq 6: **13 protocol tests passed, 1 skipped**, **50 legacy OpenPI tests passed,
  1 skipped**; serving import and LIBERO adapter installation succeeded. The skipped
  protocol test checks a torch-free package import only in the dependency-light venv.
- seq 7 (fork checkpoint `4c82479`): **19 protocol tests passed, 1 skipped**, **50 legacy
  OpenPI tests passed, 1 skipped**, serving import succeeded, LIBERO adapter installed,
  framework pinned at `4ccd466679487ff2f157af4f4e90eec7971e2921`, server launched as PID 1850.
- seq 8: first real 8-step inference completed, then the new retirement RPC failed in the default inline stage transport. It was correctly fenced as done:error and the connection closed; no replacement was submitted. The missing inline handler was fixed in `83262a7`, with runtime tests for both transports.
- seq 9 (`83262a7`): **21 protocol/transport tests passed, 1 skipped**, **50 legacy OpenPI tests passed, 1 skipped**, serving import and adapter installation succeeded; server PID 2256.
- seq 10: GPU smoke **passed**: one warmup + five completed samples, five urgent replacement trials, **16 accepted IDs / 16 unique done terminals**, all five superseded requests fenced (no actions), replacements completed, reset acknowledged epoch 1. Worker logs independently show all five cancellations stopped at model execution boundaries.
- seq 11: additional GPU checks **passed**: active abort, post-abort completion without cancellation leakage, reset during active inference followed by new-epoch completion, disconnect cancellation followed by successful legacy recovery. One same-seed streaming-versus-legacy normalized action array was **bitwise equal**; legacy metadata contained neither streaming flag nor protocol.

### Measured synthetic Nano smoke (8 steps, B=1, CFG=1, one PRO 5000)

| Metric | Result | Samples |
|---|---:|---:|
| Warm admission-through-retirement inference p50 | **276.8 ms** | 5 |
| Urgent invalidation → confirmed worker-exit p50 | **17.0 ms** | 5 |
| Urgent invalidation → confirmed worker-exit p95 | **19.0 ms** | 5 |

Abort samples: 19.451, 14.214, 14.240, 17.050, 17.040 ms. These are elapsed server spans including control/retirement confirmation, not just WebSocket acknowledgments. Small-sample p95 is smoke evidence, not a tail-latency bound. Full fresh inference remains approximately 277 ms; cancellation improves freshness rather than reducing its denoising cost. No capture-to-first-executed-action latency was measured.

Evidence: local `/tmp/s3sh/omni3/9/t2-launch.log`, `/tmp/s3sh/omni3/10/{t2-serve.log,t2-measure.log,t2-metrics.json}`, `/tmp/s3sh/omni3/11/t2-edges.json`. The same filenames are archived under S3 `skydive/runner/omni3/artifacts/000009/`, `000010/`, and `000011/` respectively.

Two environment issues were isolated rather than attributed to the implementation:
bootstrap's background Git clone failed late (curl 56/early EOF), deleting the source
checkout after our overlay; recovery uses an archive-only checkout with an explicit
SCM package version. Remote GitHub framework downloads were ~20 KB/s and timed out;
the already-pinned local framework checkout was archived and uploaded via S3 instead.

## Remaining / PR2

PR1's requested Nano GPU smoke is complete. Pi05 has boundary polls and capability declaration but its GPU numerical/cancellation validation is still outstanding. The subprocess stage path has an official-image fake adapter test; the measured Nano server used the default inline stage with an MP CUDA worker. Larger cancellation latency distributions, sustained 20 Hz stress and closed-loop policy quality remain unmeasured; no capture-to-executed-action claim follows from this synthetic smoke.

PR2 should profile fixed/prefix versus step time and admission age, then evaluate an
explicitly bounded automatic age-based admission rule against latest-only and urgent
replacement, including starvation/holds. Exact prefix reuse, RTC and early fragments
remain separate experiments; no sampler or schedule reuse is part of PR1.

## Continuation checkpoint

- Local runner scripts and branch tarball: `/tmp/skydive-t2-impl/`.
- The owned GPU server/process group was shut down after the smoke. seq 13 confirms the CUDA worker is gone, no GPU compute applications remain, and FastAPI shutdown completed (the reparented API PID is only a zombie awaiting PID 1 reaping). Shutdown evidence: `runner-stop-result.log` and `runner-stop-inspect-result.log`.
- The owned local tmux monitor was stopped at the final checkpoint. Source/model/framework and logs remain available for continuation.
- Poll command: `python3 /home/yiwen/codoxear-quick/quick-77/skydive/deploy/s3sh.py hb --runner omni3`.
- Remote source/model/framework: `/tmp/skydive/work/{vllm-omni-fork,cosmos3NanoLibero10Diffusers,cosmos-framework}`.
- Remote deploy config: `/tmp/skydive/work/cosmos3_policy_stream.yaml` (8 steps, flag enabled).
- Remote own server PID file: `/tmp/skydive/work/t2-serve.pid`. Stop only that recorded
  process/process group after inspecting it; never use pkill -f.
