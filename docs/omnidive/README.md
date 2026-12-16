# Fork measurement reports (internal)

These reports are SkyDive's measurements of the `policy_stream_v1` branch on
`DexGEM-Lab/vllm-omni`. They are fork-local evidence, not upstream vLLM-Omni
documentation; the wire contract itself lives in `docs/serving/policy_stream_v1.md`.

- `50-phase2-T2-PR1-cancel-and-replace.md` — protocol/engine delivery, the
  exactly-one-`done` retirement fencing, and the Nano 8-step synthetic smoke
  (abort → confirmed worker exit 17 ms p50 / 19 ms p95 against 277 ms inference).
- `51-phase2-T2-PR2-closed-loop.md` — closed-loop admission arms (legacy,
  urgent-only, auto-admission) at 8 and 15 steps, scripted mid-episode
  disturbance response, π0.5 (259 ms inference / 99 ms abort → exit), and the two
  invalidated cohorts (NumPy 2 / MuJoCo wheel mismatch, environment reuse).
- `../../../docs/RESULTS.md` §5bis of the SkyDive repository carries the
  condensed table; per-episode traces are under
  `s3://dexgemdlc-dataset-1515209762/skydive/demo2/official/pr2/<arm>/results.json`.
