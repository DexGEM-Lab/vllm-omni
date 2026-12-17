# SPDX-License-Identifier: Apache-2.0
import time
from types import SimpleNamespace

import pytest


def inputs():
    torch = pytest.importorskip("torch")
    from vllm_omni.diffusion.policy_continuation import ActionSnapshot

    schedule = SimpleNamespace(sigmas=torch.tensor([1.0, 0.8, 0.5, 0.25, 0.0]), timesteps=range(4))
    x = torch.arange(12.0).view(1, 4, 3)
    ctx = dict(token="random-server-handle", capture=10)
    snap = ActionSnapshot.capture_boundary(ctx, 2, schedule.sigmas, x.clone(), x, torch.ones_like(x))
    return torch, schedule, snap, dict(parent=ctx["token"], capture=11, ratio=0.75), torch.ones_like(x)


def test_shift_variance_and_uncovered_tail():
    torch, schedule, snap, ctx, noise = inputs()
    from vllm_omni.diffusion.policy_continuation import resume

    k, out, clean = resume(snap, ctx, schedule.sigmas, noise)
    assert k == 2
    torch.testing.assert_close(out[:, :3], snap.x[:, 1:])
    torch.testing.assert_close(out[:, 3:], noise[:, 3:] * 0.5)
    torch.testing.assert_close(clean, snap.x[:, 1:] - 0.8)
    assert out.data_ptr() != snap.x.data_ptr()
    k, out, _ = resume(snap, dict(ctx, ratio=0.25), schedule.sigmas, noise)
    assert k == 1
    a = 0.2 / 0.5
    torch.testing.assert_close(out[:, :3], a * snap.x[:, 1:] + (0.8**2 - (a * 0.5) ** 2) ** 0.5)


@pytest.mark.parametrize("change", ["other-id", "earlier", "no-overlap", "stale", "other-schedule", "off", "shape"])
def test_ineligible_snapshot_is_a_cold_start(change):
    _, schedule, snap, ctx, noise = inputs()
    from vllm_omni.diffusion.policy_continuation import resume

    if change == "other-id":
        ctx["parent"] = "other-rollout"
    if change == "earlier":
        ctx["capture"] = 9
    if change == "no-overlap":
        ctx["capture"] = 14
    if change == "stale":
        snap.created = time.monotonic() - 10
    if change == "other-schedule":
        schedule.sigmas[1] += 0.01
    if change == "off":
        ctx["ratio"] = 0
    if change == "shape":
        noise = noise[:, :1]
    assert resume(snap, ctx, schedule.sigmas, noise) is None


def test_text_kv_is_owned_and_rejects_changed_inputs():
    torch = pytest.importorskip("torch")
    from vllm_omni.diffusion.policy_continuation import restore_text_kv, save_text_kv

    video, ids, mask = torch.ones(2, 3), torch.tensor([[1, 2]]), torch.tensor([[True, True]])
    src = torch.ones(1, 6, 2, 3)[:, :2]
    entry = save_text_kv([(src, src)], ids, mask, video)
    src.zero_()
    restored = restore_text_kv(entry, ids, mask, video)
    assert restored[0][0].all() and restored[0][1].is_contiguous()
    assert restore_text_kv(entry, ids + 1, mask, video) is None
    assert restore_text_kv(entry, ids, ~mask, video) is None
    assert restore_text_kv(entry, ids, mask, video.double()) is None
