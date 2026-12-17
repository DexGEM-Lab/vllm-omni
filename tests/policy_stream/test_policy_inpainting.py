# SPDX-License-Identifier: Apache-2.0
import pytest


def test_guidance_only_changes_committed_rows_and_tracks_sigma():
    t = pytest.importorskip("torch")
    from vllm_omni.diffusion.policy_inpainting import guide_prefix

    x = t.full((1, 5, 3), 2.0)
    eps = x[:, :2].clone()
    target = t.zeros_like(eps)
    guide_prefix(x, target, eps, 1.0)
    assert (x == 2).all()
    guide_prefix(x, target, eps, 0.5)
    t.testing.assert_close(x[:, :2], t.full_like(eps, 1.2))
    assert (x[:, 2:] == 2).all()


def test_refinement_skips_live_queries_without_losing_positions_or_context():
    t = pytest.importorskip("torch")
    from vllm_omni.diffusion.policy_inpainting import SuffixRefinement

    f = t.arange(10.0).reshape(1, 10, 1)
    h = f.clone()
    kv = t.zeros(1, 3, 1)
    widths = []

    def layer(x, *, k_und, v_und, freqs_cos, freqs_sin, rtc_capture):
        widths.append((x.size(1), k_und.size(1), freqs_cos.flatten().tolist()))
        if rtc_capture:
            cache, a, b = rtc_capture
            cache.append((t.cat((k_und, x[:, a:b]), dim=1), t.cat((v_und, x[:, a:b]), dim=1)))
        return x + 1

    for anchors, expected in [(-1, [0, 1, 2, 3, 6, 7, 8, 9]), (1, [6, 7, 8, 9])]:
        state = SuffixRefinement(2, 6, anchors, 3)
        state.run(h, (f, f), [layer], [(kv, kv)])
        state.index = 1
        y = state.run(h * 2, (f, f), [layer], [(kv, kv)])
        assert widths[-1] == (len(expected), 13 - len(expected), expected)
        assert tuple(y.shape) == tuple(h.shape) and (y[:, 6:] == (h * 2 + 1)[:, 6:]).all()
        assert state.full == state.compact == 1
