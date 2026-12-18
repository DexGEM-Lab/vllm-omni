# SPDX-License-Identifier: Apache-2.0
"""Single-use, model-space handoff for compatible action coordinates.

The caller owns the one CPU snapshot slot (never a graph buffer, old KV,
video, or UniPC history). No new clean commands are inferred from old pixels.
"""

import math
import time
from dataclasses import dataclass

import torch


@dataclass
class ActionSnapshot:
    token: str
    capture: int
    completed: int
    sigmas: torch.Tensor
    x: torch.Tensor
    clean_estimate: torch.Tensor
    created: float
    text_kv: tuple | None = None

    @classmethod
    def capture_boundary(cls, rtc, completed, sigmas, actions, x_before, velocity):
        sigmas = sigmas.detach().float().cpu().clone()
        clean = x_before.float() - float(sigmas[completed - 1]) * velocity.float()
        return cls(
            rtc["token"],
            rtc["capture"],
            completed,
            sigmas,
            actions.detach().cpu().clone(),
            clean.detach().cpu(),
            time.monotonic(),
        )


def resume(snapshot, rtc, sigmas, noise):
    """Return (first solver index, x at that sigma, old x0 for diagnostics).

    Time-shift incremental commands. Uncovered suffix uses zero model-space
    mean + sigma * fresh noise. If rolling back to a noisier boundary, preserve
    the flow signal coefficient and top up the independent noise variance.
    """
    if snapshot is None or snapshot.token != rtc["parent"] or time.monotonic() - snapshot.created > 2.0:
        return None
    shift = rtc["capture"] - snapshot.capture
    n, horizon = len(sigmas) - 1, noise.shape[1]
    k = min(snapshot.completed, int(n * rtc["ratio"]), n - 1)
    if (
        k < 1
        or not 0 <= shift < horizon
        or snapshot.x.shape != noise.shape
        or not torch.equal(snapshot.sigmas, sigmas.cpu())
    ):
        return None
    s, old = float(snapshot.sigmas[k]), float(snapshot.sigmas[snapshot.completed])
    a = (1.0 - s) / (1.0 - old) if k != snapshot.completed else 1.0
    b = math.sqrt(max(0.0, s * s - (a * old) ** 2))
    overlap = horizon - shift
    out = noise * s
    out[:, :overlap] = a * snapshot.x[:, shift:].to(noise) + b * noise[:, :overlap]
    return k, out, snapshot.clean_estimate[:, shift:]


def save_text_kv(layers, ids, mask, video):
    """One CPU-owned trimmed UND branch; no GEN or graph-owned buffers."""
    if not layers or sum(t.numel() * t.element_size() for pair in layers for t in pair) > 32 * 1024**2:
        return None

    def own(t):
        return t.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)

    return (own(ids), own(mask), (video.dtype, video.device, video.shape), [(own(k), own(v)) for k, v in layers])


def restore_text_kv(saved, ids, mask, video):
    if saved is None:
        return None
    old_ids, old_mask, geometry, kv = saved
    if (
        geometry != (video.dtype, video.device, video.shape)
        or not torch.equal(old_ids, ids.cpu())
        or not torch.equal(old_mask, mask.cpu())
    ):
        return None
    return [(k.to(video.device), v.to(video.device)) for k, v in kv]
