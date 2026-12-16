# PR2 — closed-loop cancellation and π0.5 GPU validation

Checkpoint: 2026-12-16T16:38:48.996286+00:00

## Implementation and protocol

Engine branch policy-stream-v1 is rebased on main ded2878 (commits 2c0478d, 4ccd6fa, 6798ba4, 10f38f0; fork CUDA timing 5327c54). Evaluator backend policy-stream uses the opt-in client and forwards every complete camera set. Admission off/urgent/auto preserves elapsed row indexing. Plain urgent has no synthetic invalidations. Auto requires old predicted completion to leave fewer than exec_horizon=8 playable rows out of 16, fresh completion to leave >=8, remaining old runtime > drain, a younger fresh plan, prior eligible actions covering drain+fresh, and no earlier automatic restart since the last publishable plan. At N8 (~6 ticks) slack may prevent any auto restart; at N15 (~10 ticks) a fresh plan itself may not satisfy eight-row usability.

Disturbance arms share seeded injection ticks in [40,150] for each task/init-state pair. One free task object is translated +12cm along x, with velocity reset and no physics step. State trigger threshold is halfway between maximum object-position delta in ten warmup hold ticks and 12cm. Per-episode logs retain actual displacement, threshold, normal max delta, false/missed triggers, disturbance→first post-disturbance-capture action, and executed pre-disturbance actions. Explicit urgent invalidation discards queued old-observation actions; baseline does not.

Fork 5327c54 adds worker_gpu_ms to retirement replies, measured with CUDA events around the policy model forward. Wasted GPU ms sums these stream intervals for superseded requests; rollout-end abort spans are retained separately in rollout_cleanup_gpu_ms; it includes host launch gaps within the assigned forward span, not a sum of individual kernel busy times. Queue/transport and abort→worker-exit remain separately logged. Legacy wire is unchanged, so its engine queue time is null rather than invented.

## Completed episode checkpoints

| Arm | Episodes | Successes | Control Hz | First-action age median/p95 (ticks) | Hold | Supersessions/ep | Wasted GPU ms/ep |
|---|---:|---:|---:|---:|---:|---:|---:|
| control-s8 | 10/10 | 10 | 19.67 | 7.0/9.0 | 4.44% | 0.00 | 0.00 |
| urgent-s8 | 10/10 | 10 | 19.72 | 7.0/9.0 | 5.25% | 0.00 | 0.00 |
| auto-s8 | 10/10 | 8 | 19.70 | 7.0/8.0 | 4.94% | 0.80 | 59.21 |
| disturbance-control-s8 | 10/10 | 3 | 19.65 | 7.0/9.0 | 3.54% | 0.00 | 0.00 |
| disturbance-urgent-s8 | 10/10 | 2 | 19.70 | 7.0/9.0 | 9.07% | 9.40 | 586.26 |
| auto-s15 | 10/10 | 0 | 19.69 | 11.0/13.0 | 52.69% | 0.00 | 0.00 |

## Environment evidence and rejected optimization

The first control cohort was INVALID (2/10): NumPy 2 with the cp312 MuJoCo 2.3.7 wheel exposed copied native arrays, so collision meshes were rendered (yellow table, green/blue robot) despite collision rendering being disabled. It is preserved under invalid-collision-control-s8/ and excluded from every comparison. Pinning only the evaluator venv to NumPy 1.26.4 restored native writes and the expected wood/grey visual scene; corrected control is 10/10. Evidence: control-inspect.png, prior successful clip, and renderer probes in /tmp/s3sh/omni3/{19,24}/. The serving image was unchanged.
A same-task environment-reuse optimization failed an exact fresh-versus-soft reset simulator-state AND image equivalence test before any auto episode. It was reverted in 10f38f0. Remaining arms use fresh environments, not an unverified accelerated simulator path. This consumed budget but prevented invalid comparisons.

## Disturbance response

- disturbance-control-s8: fresh responses 10/10; response ticks/ms [{'ticks': 9, 'ms': 493}, {'ticks': 11, 'ms': 590}, {'ticks': 7, 'ms': 383}, {'ticks': 9, 'ms': 489}, {'ticks': 9, 'ms': 480}, {'ticks': 9, 'ms': 488}, {'ticks': 18, 'ms': 960}, {'ticks': 11, 'ms': 585}, {'ticks': 9, 'ms': 498}, {'ticks': 10, 'ms': 552}]; stale action counts [9, 11, 5, 9, 9, 9, 14, 11, 9, 10]; false triggers 59, missed triggers 0.
- disturbance-urgent-s8: fresh responses 10/10; response ticks/ms [{'ticks': 7, 'ms': 395}, {'ticks': 9, 'ms': 484}, {'ticks': 7, 'ms': 383}, {'ticks': 30, 'ms': 1550}, {'ticks': 12, 'ms': 644}, {'ticks': 7, 'ms': 377}, {'ticks': 6, 'ms': 336}, {'ticks': 11, 'ms': 594}, {'ticks': 7, 'ms': 392}, {'ticks': 8, 'ms': 427}]; stale action counts [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; false triggers 130, missed triggers 0.

## What cancellation buys

Automatic admission did NOT reduce median first-action step age in this N8 comparison. See request reasons and hold/success outcomes before attributing any gain.
Success: auto 8/10 versus control 10/10.

## π0.5

{
  "inference_p50_ms": 259.0312029933557,
  "abort_to_worker_exit_p50_ms": 99.05582596547902,
  "abort_to_worker_exit_p95_ms": 99.19566884636879,
  "inference_samples": [
    259.3239499256015,
    259.3978429213166,
    259.0312029933557,
    257.38241290673614,
    258.30120709724724
  ],
  "abort_samples": [
    99.05582596547902,
    98.82363001815975,
    99.20561406761408,
    98.39306201320142,
    99.15588796138763
  ],
  "accepted": 17,
  "done": 17,
  "supersession_fencing": true,
  "legacy_parity_max_abs": 0.0,
  "legacy_bitwise_equal": true,
  "shape": [
    50,
    32
  ],
  "dtype": "float32"
}

## Artifacts and checkpoints

All per-request/per-tick/episode results: s3://dexgemdlc-dataset-1515209762/skydive/demo2/official/pr2/<arm>/results.json; summaries and run logs alongside. This report is uploaded after each local refresh. Local code/report: /tmp/skydive-t2-impl/PR2-REPORT.md. Local runner dispatch log: /tmp/skydive-t2-impl/pr2-dispatch.log. No work was sent to omni2.

## Durable automation and exact resume commands

The sequence is detached under nohup + setsid, with actual process PID in /tmp/skydive-t2-impl/PR2_SEQUENCE.pid and exclusive lock. It waits for existing omni3 job 29 rather than duplicating auto-s8, then runs disturbance control, disturbance urgent, auto15 and Pi05 in order. Every arm uploads episode checkpoints and gets PR2_ARM_<name>_DONE only after all ten episodes are verified. PR2_DONE is written only after the last arm, Pi05 model upload completion, Pi05 metrics upload, and final report refresh. Failures write PR2_FAILED instead of a false completion marker.
```sh
cat /tmp/skydive-t2-impl/PR2_SEQUENCE_STATE.json
ps -o pid,pgid,sid,etime,args -p "$(cat /tmp/skydive-t2-impl/PR2_SEQUENCE.pid)"
tail -80 /tmp/skydive-t2-impl/PR2_SEQUENCE.log
ls /tmp/skydive-t2-impl/PR2_ARM_*_DONE /tmp/skydive-t2-impl/PR2_DONE /tmp/skydive-t2-impl/PR2_FAILED 2>/dev/null
# Only if the PID is dead: inspect PR2_FAILED and fix its named cause, then resume the exact stored job IDs:
nohup setsid -f sh -c 'echo $$ > /tmp/skydive-t2-impl/PR2_SEQUENCE.pid; exec python3 /tmp/skydive-t2-impl/pr2-owned-sequence.py' >> /tmp/skydive-t2-impl/PR2_SEQUENCE.log 2>&1 < /dev/null
```
Current live evidence is refreshed into this local file and S3 every ~20 seconds. The 45-minute agent checkpoint leaves owned automation running; the final DONE marker is the handoff for result interpretation.

## Remaining limits

Results in this report are paired-initial-state, single-lane smoke measurements, not a statistical success guarantee. N8/N15 cold replacement does not shorten a fresh denoising run. No RTC, warm start, early action fragments, or sampler changes. Persistent model snapshot: s3://dexgemdlc-model-1515209762/skydive/pi05BaseStaged/ once staging completes.
