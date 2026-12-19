# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""In-process Gen-2 ManoVLA HTTP /act & /healthz handler mounted on vLLM-Omni FastAPI.

Eliminates the external shim uvicorn hop, WebSocket framing, RFC 7692
permessage-deflate zlib compression (~10-15 ms on 452 KiB raw RGB), msgpack
encode/decode, and the synchronous policy_request_retired RPC barrier by calling
``ServingRealtimeRobotOpenPI`` directly inside the API server process.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CAMERA_SLOTS = ("base_0_rgb", "right_wrist_0_rgb", "left_wrist_0_rgb")
GEN2_CAMERA_CONTRACT = os.environ.get("GEN2_CAMERA_CONTRACT_ID", "bimanual-h1-c3-224x224-1x1")
GEN2_HAND_STYLE_ID = "A1a_open_uncapped_orig"
GEN2_NORM_VERSION = "V1"

_Q_INDICES = np.r_[0:28, 43:71]
_HAND_DELTA = np.r_[np.ones(3, bool), np.zeros(3, bool), np.ones(22, bool)]
_DELTA_MASK = np.tile(_HAND_DELTA, 2)
_EPS = np.float32(1e-6)


class Gen2NormTransform:
    """Exact Gen-2 per-hand V1 quantile normalization + physical_actions inverse."""

    def __init__(self, norm_stats_path: Path):
        raw = json.loads(norm_stats_path.read_text(encoding="utf-8"))["norm_stats"]
        self.state_lo = np.asarray(raw["state"]["q01"], dtype=np.float32)
        self.state_hi = np.asarray(raw["state"]["q99"], dtype=np.float32)
        self.act_lo = np.asarray(raw["actions"]["q01"], dtype=np.float32)
        self.act_hi = np.asarray(raw["actions"]["q99"], dtype=np.float32)
        if self.state_lo.shape != (86,) or self.act_lo.shape != (56,):
            raise ValueError(f"Unexpected norm_stats shapes: {self.state_lo.shape}, {self.act_lo.shape}")

    def normalize_state(self, raw_state: np.ndarray) -> np.ndarray:
        out = (raw_state.astype(np.float32) - self.state_lo) / (self.state_hi - self.state_lo + _EPS) * 2.0 - 1.0
        if not np.isfinite(out).all():
            raise ValueError("Non-finite normalized state")
        return out.astype(np.float32)

    def physical_actions(self, normalized: np.ndarray, raw_state: np.ndarray) -> np.ndarray:
        unnorm = (
            (np.asarray(normalized, dtype=np.float64) + 1.0)
            * 0.5
            * (self.act_hi - self.act_lo + _EPS)
            + self.act_lo
        )
        q = np.asarray(raw_state, dtype=np.float64)[_Q_INDICES]
        offset = np.where(_DELTA_MASK, q, 0.0)[None, :]
        return (unnorm + offset).astype(np.float32)


def decode_jpeg_224(value: Any) -> np.ndarray:
    if not isinstance(value, str) or not (0 < len(value) <= 1024 * 1024):
        raise ValueError("images must contain base64 JPEG strings (<= 1 MiB each)")
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "JPEG" or img.mode != "RGB" or img.size != (224, 224):
                raise ValueError(f"images must be JPEG (224,224,3) RGB, got {img.format} {img.mode} {img.size}")
            img.load()
            arr = np.asarray(img).copy()
    except (ValueError, OSError, binascii.Error) as exc:
        raise ValueError(f"Invalid base64 RGB JPEG: {exc}") from exc
    return arr


def validate_act_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object")
    unknown = set(payload) - {"prompt", "state", "images", "hand_valid", "view_valid", "zero_noise"}
    if unknown:
        raise ValueError(f"Unknown request field(s): {sorted(unknown)}")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    state = payload.get("state")
    if not isinstance(state, list) or len(state) != 86:
        raise ValueError("state must contain 86 finite numbers")
    fmax = float(np.finfo(np.float32).max)
    if not all(type(v) in (float, int) and math.isfinite(v) and abs(v) <= fmax for v in state):
        raise ValueError("state must contain finite float32 numbers")
    images = payload.get("images")
    if not isinstance(images, dict) or set(images) != set(CAMERA_SLOTS):
        raise ValueError("images must contain base_0_rgb, right_wrist_0_rgb, left_wrist_0_rgb")
    decoded = {slot: decode_jpeg_224(images[slot]) for slot in CAMERA_SLOTS}
    hand_valid = payload.get("hand_valid", [True, True])
    view_valid = payload.get("view_valid", [True, True, True])
    if not (isinstance(hand_valid, list) and len(hand_valid) == 2 and all(type(v) is bool for v in hand_valid)):
        raise ValueError("hand_valid must contain 2 bools")
    if not (isinstance(view_valid, list) and len(view_valid) == 3 and all(type(v) is bool for v in view_valid)):
        raise ValueError("view_valid must contain 3 bools")
    zero_noise = payload.get("zero_noise", True)
    if type(zero_noise) is not bool:
        raise ValueError("zero_noise must be bool")
    return {
        "prompt": prompt,
        "raw_state": np.asarray(state, dtype=np.float32),
        "images": decoded,
        "hand_valid": hand_valid,
        "view_valid": view_valid,
        "zero_noise": zero_noise,
    }


class ActCancelledError(Exception):
    """Raised when an in-flight /act denoise request is preempted at a step boundary."""

    def __init__(self, request_id: str, cancel_ms: float | None = None):
        super().__init__(f"Request {request_id} cancelled at denoising step boundary")
        self.request_id = request_id
        self.cancel_ms = cancel_ms


class InProcessGen2ActHandler:
    """In-process Gen-2 /act adapter bound to ``ServingRealtimeRobotOpenPI``.

    Supports step-boundary preemption via ``POST /act/cancel`` using vLLM-Omni's
    existing POSIX SHM cancellation signal + ``PolicyDenoisingBoundary``
    (activated by ``extra_args['policy_stream'] = True``).
    """

    def __init__(self, serving: Any, norm_stats_path: Path, num_steps: int, checkpoint_step: int):
        self.serving = serving
        self.transform = Gen2NormTransform(norm_stats_path)
        self.num_steps = num_steps
        self.checkpoint_step = checkpoint_step
        self._lock = asyncio.Lock()
        self._warmup_task: asyncio.Task | None = None
        self._ready = False
        self._error: str | None = None
        self._total_requests = 0
        self._total_cancelled = 0
        self._started_at = time.monotonic()
        self._last_latency_ms: float | None = None
        self._last_infer_ms: float | None = None
        self._active_job: Any = None
        self._active_aborted = False
        self._active_done_ev: asyncio.Event | None = None

    def ensure_warmup_started(self) -> None:
        if not self._ready and self._error is None and self._warmup_task is None:
            self._warmup_task = asyncio.create_task(self._warmup())

    async def _warmup(self) -> None:
        try:
            buf = io.BytesIO()
            Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=95)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            dummy = {
                "prompt": "Pick up the red mug with the right hand.",
                "state": [0.0] * 86,
                "images": {s: b64 for s in CAMERA_SLOTS},
                "hand_valid": [True, True],
                "view_valid": [True, True, True],
                "zero_noise": True,
            }
            # Run 2 warmup passes so torch.compile / CUDAGraphTrees finishes capture before jit_warmed=True
            for _ in range(2):
                await self.act(dummy, count_request=False)
            self._ready = True
            self._error = None
        except Exception as exc:
            self._error = f"Warmup failed: {type(exc).__name__}: {exc}"

    async def act(self, payload: dict[str, Any], *, count_request: bool = True) -> dict[str, Any]:
        req = validate_act_payload(payload)
        t0 = time.perf_counter()
        norm_state = self.transform.normalize_state(req["raw_state"])
        obs: dict[str, Any] = {
            "state": norm_state,
            "prompt": req["prompt"],
            "hand_valid": req["hand_valid"],
            "zero_noise": req["zero_noise"],
            "sampling_params": {"num_inference_steps": self.num_steps},
        }
        for slot, valid in zip(CAMERA_SLOTS, req["view_valid"], strict=True):
            if valid:
                obs[f"observation.images.{slot}"] = req["images"][slot]

        async with self._lock:
            from vllm_omni.entrypoints.openpi.stream_job import EnginePolicyJob

            t_inf0 = time.perf_counter()
            request = self.serving.build_request(obs, session_id="gen2-act", reset=False)
            request.sampling_params.extra_args["policy_stream"] = True
            job = EnginePolicyJob(self.serving, request)
            done_ev = asyncio.Event()
            self._active_job = job
            self._active_aborted = False
            self._active_done_ev = done_ev
            actions_norm = None
            try:
                async for out in job.outputs():
                    actions_norm = out
            except asyncio.CancelledError:
                self._active_aborted = True
                raise
            finally:
                was_aborted = self._active_aborted
                if was_aborted:
                    try:
                        await job.retire()
                    except Exception:
                        pass
                self._active_job = None
                self._active_done_ev = None
                done_ev.set()
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
            if was_aborted or actions_norm is None:
                self._total_cancelled += 1
                raise ActCancelledError(job.request_id, cancel_ms=infer_ms)

        actions_norm = np.asarray(actions_norm, dtype=np.float32)
        if actions_norm.shape != (50, 56):
            raise RuntimeError(f"Bad action chunk shape: {actions_norm.shape}")
        phys = self.transform.physical_actions(actions_norm, req["raw_state"])
        if not np.isfinite(phys).all():
            raise RuntimeError("Non-finite physical actions")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._last_latency_ms = latency_ms
        self._last_infer_ms = infer_ms
        if count_request:
            self._total_requests += 1
        return {
            "actions": phys.tolist(),
            "dt_s": round(1.0 / 60.0, 6),
            "replan_steps": 25,
            "checkpoint_step": self.checkpoint_step,
            "generation": "gen2",
            "latency_ms": latency_ms,
            "inference_ms": infer_ms,
            "batch_size": 1,
            "backend": "vllm-omni:inprocess",
        }

    async def cancel_inflight(self) -> dict[str, Any]:
        """Preempt the currently executing /act denoise loop at the next step boundary."""
        job = self._active_job
        done_ev = self._active_done_ev
        if job is None:
            return {"cancelled": False, "reason": "no_inflight_request", "cancel_ms": 0.0}
        t0 = time.perf_counter()
        self._active_aborted = True
        await job.cancel()
        if done_ev is not None:
            await asyncio.wait_for(done_ev.wait(), timeout=10.0)
        cancel_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "cancelled": True,
            "request_id": job.request_id,
            "cancel_ms": round(cancel_ms, 2),
            "worker_gpu_ms": getattr(job, "worker_gpu_ms", None),
        }

    def health_dict(self) -> tuple[dict[str, Any], int]:
        self.ensure_warmup_started()
        ready = self._ready and self._error is None
        out: dict[str, Any] = {
            "status": "error" if self._error else ("ok" if ready else "warming"),
            "jit_warmed": ready,
            "generation": "gen2",
            "backend": "vllm-omni",
            "protocol": "inprocess-http-act",
            "checkpoint_step": self.checkpoint_step,
            "num_steps": self.num_steps,
            "camera_contract_id": GEN2_CAMERA_CONTRACT,
            "hand_style_id": GEN2_HAND_STYLE_ID,
            "norm_version": GEN2_NORM_VERSION,
            "control_hz": 60,
            "replan_steps": 25,
            "max_batch": 1,
            "total_requests": self._total_requests,
            "total_cancelled": self._total_cancelled,
            "step_boundary_preemption": True,
            "last_latency_ms": self._last_latency_ms,
            "last_infer_ms": self._last_infer_ms,
            "uptime_s": round(time.monotonic() - self._started_at, 1),
        }
        if self._error:
            out["error"] = self._error
        return out, (503 if self._error else 200)


def get_or_create_handler(app_state: Any) -> InProcessGen2ActHandler | None:
    handler = getattr(app_state, "gen2_inprocess_act_handler", None)
    if handler is not None:
        return handler
    norm_path_raw = os.environ.get("GEN2_NORM_STATS_PATH", "").strip()
    serving = getattr(app_state, "openai_serving_realtime_robot", None)
    if not norm_path_raw or serving is None:
        return None
    handler = InProcessGen2ActHandler(
        serving=serving,
        norm_stats_path=Path(norm_path_raw),
        num_steps=int(os.environ.get("GEN2_NUM_STEPS", "5")),
        checkpoint_step=int(os.environ.get("GEN2_CHECKPOINT_STEP", "60000")),
    )
    app_state.gen2_inprocess_act_handler = handler
    return handler
