# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only unit tests for in-process Gen-2 /act + /act/cancel and Pi0.5 BF16/SDPA helpers."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from vllm_omni.diffusion.models.pi.common import attention, backbone, inference_dtype
from vllm_omni.entrypoints.openpi.gen2_act import (
    CAMERA_SLOTS,
    ActCancelledError,
    Gen2NormTransform,
    InProcessGen2ActHandler,
    get_or_create_handler,
    validate_act_payload,
)


def _make_jpeg_b64(color: tuple[int, int, int] = (32, 64, 96)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_norm_stats(tmp_path: Path) -> Path:
    path = tmp_path / "norm_stats.json"
    stats = {
        "norm_stats": {
            "state": {"q01": [-1.0] * 86, "q99": [1.0] * 86},
            "actions": {"q01": [-2.0] * 56, "q99": [2.0] * 56},
        }
    }
    path.write_text(json.dumps(stats), encoding="utf-8")
    return path


def _make_payload(prompt: str = "Pick up the red mug.", fill: float = 0.25) -> dict:
    b64 = _make_jpeg_b64()
    return {
        "prompt": prompt,
        "state": [fill] * 86,
        "images": {slot: b64 for slot in CAMERA_SLOTS},
        "hand_valid": [True, True],
        "view_valid": [True, True, True],
        "zero_noise": True,
    }


class _FakeEngineClient:
    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.request_states: dict[str, Any] = {}
        self.aborted_ids: list[str] = []
        self.retired_ids: list[list[str]] = []
        self.started_ev = asyncio.Event()
        self.cancel_ev = asyncio.Event()

    async def generate(self, *, prompt, request_id, sampling_params_list, submitted):
        internal_id = f"internal-{request_id}"
        self.request_states[internal_id] = SimpleNamespace(
            request_id=internal_id,
            external_request_id=request_id,
        )
        if not submitted.done():
            submitted.set_result(None)
        self.started_ev.set()
        if self.delay_s > 0:
            try:
                await asyncio.wait_for(self.cancel_ev.wait(), timeout=self.delay_s)
            except asyncio.TimeoutError:
                pass
        if request_id in self.aborted_ids:
            return
        obs = sampling_params_list[0].extra_args["robot_obs"]
        val = float(len(obs["prompt"])) / 100.0
        yield SimpleNamespace(multimodal_output={"actions": np.full((50, 56), val, dtype=np.float32)})

    async def abort(self, request_id: str, timeout: float = 10.0):
        del timeout
        self.aborted_ids.append(request_id)
        self.cancel_ev.set()

    async def _engine_core_rpc(self, name: str, *, stage_ids, args, timeout: float = 10.0):
        del stage_ids, timeout
        assert name == "policy_request_retired"
        self.retired_ids.append(list(args[0]))
        return [{rid: 12.5 for rid in args[0]}]


class _FakeServing:
    """Minimal ServingRealtimeRobotOpenPI double driving EnginePolicyJob."""

    def __init__(self, delay_s: float = 0.0):
        self.engine_client = _FakeEngineClient(delay_s=delay_s)
        self._counter = 0

    def build_request(self, obs: dict, *, session_id: str, reset: bool):
        del session_id, reset
        self._counter += 1
        req_id = f"req-{self._counter}"
        return SimpleNamespace(
            request_id=req_id,
            prompt=obs["prompt"],
            sampling_params=SimpleNamespace(extra_args={"robot_obs": obs}),
        )

    @staticmethod
    def _extract_actions(output):
        return output.multimodal_output["actions"]


def test_gen2_norm_transform_and_validation(tmp_path: Path):
    stats_path = _write_norm_stats(tmp_path)
    tfm = Gen2NormTransform(stats_path)
    state = np.full((86,), 0.5, dtype=np.float32)
    norm = tfm.normalize_state(state)
    assert norm.shape == (86,)
    assert np.allclose(norm, 0.5, atol=1e-4)

    phys = tfm.physical_actions(np.zeros((50, 56), dtype=np.float32), state)
    assert phys.shape == (50, 56)
    # Delta dims (0..2, 6..27, 28..30, 34..55) add raw_state; abs euler dims (3..5, 31..33) stay 0
    assert np.allclose(phys[:, 0:3], 0.5, atol=1e-4)
    assert np.allclose(phys[:, 3:6], 0.0, atol=1e-4)
    assert np.allclose(phys[:, 31:34], 0.0, atol=1e-4)

    parsed = validate_act_payload(_make_payload())
    assert parsed["raw_state"].shape == (86,)
    assert set(parsed["images"]) == set(CAMERA_SLOTS)

    with pytest.raises(ValueError, match="Unknown request field"):
        bad = _make_payload()
        bad["extra"] = 1
        validate_act_payload(bad)


@pytest.mark.asyncio
async def test_gen2_act_cancel_and_fresh_obs(tmp_path: Path):
    stats_path = _write_norm_stats(tmp_path)
    serving = _FakeServing(delay_s=5.0)
    handler = InProcessGen2ActHandler(serving, stats_path, num_steps=5, checkpoint_step=60000)

    act_task = asyncio.create_task(handler.act(_make_payload(prompt="Stale observation")))
    await asyncio.wait_for(serving.engine_client.started_ev.wait(), timeout=2.0)

    cancel_res = await handler.cancel_inflight()
    assert cancel_res["cancelled"] is True
    assert cancel_res["request_id"] == "req-1"
    assert cancel_res["worker_gpu_ms"] == 12.5

    with pytest.raises(ActCancelledError) as exc_info:
        await act_task
    assert exc_info.value.request_id == "req-1"
    assert serving.engine_client.aborted_ids == ["req-1"]
    assert serving.engine_client.retired_ids == [["internal-req-1"]]

    # Next request executes cleanly on fresh observation
    serving.engine_client.delay_s = 0.0
    serving.engine_client.cancel_ev.clear()
    fresh = await handler.act(_make_payload(prompt="Fresh target obs"))
    assert fresh["backend"] == "vllm-omni:inprocess"
    assert len(fresh["actions"]) == 50
    assert len(fresh["actions"][0]) == 56
    assert handler._total_cancelled == 1
    assert handler._total_requests == 1


def test_get_or_create_handler_disabled_by_default(monkeypatch):
    monkeypatch.delenv("GEN2_NORM_STATS_PATH", raising=False)
    state = SimpleNamespace(openai_serving_realtime_robot=object())
    assert get_or_create_handler(state) is None


def test_compute_attention_sdpa_and_fp32_logits_parity():
    torch.manual_seed(0)
    b, h, kv_h, q_len, k_len, d = 1, 8, 1, 12, 20, 64
    q = torch.randn(b, h, q_len, d, dtype=torch.float32)
    k = torch.randn(b, kv_h, k_len, d, dtype=torch.float32)
    v = torch.randn(b, kv_h, k_len, d, dtype=torch.float32)
    mask = torch.zeros(b, 1, q_len, k_len, dtype=torch.float32)
    mask[:, :, :, -3:] = attention.OPENPI_ATTENTION_MASK_VALUE
    scale = 1.0 / (d**0.5)

    ref = attention.eager_attention(q, k, v, mask, num_kv_groups=h // kv_h, scaling=scale)
    sdpa = attention.compute_attention(q, k, v, mask, num_kv_groups=h // kv_h, scaling=scale, sdpa_attn=True)
    fp32 = attention.compute_attention(q, k, v, mask, num_kv_groups=h // kv_h, scaling=scale, fp32_attn_logits=True)

    assert torch.allclose(sdpa, ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(fp32, ref, atol=1e-5, rtol=1e-4)


def test_apply_pi_inference_dtype_bf16_siglip_and_adarms():
    class _ToyInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.ModuleDict(
                {
                    "patch_embedding": nn.Linear(4, 4),
                    "position_embedding": nn.Embedding(4, 4),
                    "encoder_layer": nn.Linear(4, 4),
                }
            )
            self.multi_modal_projector = nn.Linear(4, 4)
            self.gemma_expert = nn.ModuleDict(
                {
                    "input_layernorm": nn.ModuleDict({"dense": nn.Linear(4, 12)}),
                    "plain_norm": nn.LayerNorm(4),
                }
            )

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.paligemma_with_expert = _ToyInner()
            self.action_in_proj = nn.Linear(4, 4)

    # Stock mixed BF16 keeps full vision_tower, projector, and input_layernorm in FP32
    m_stock = _ToyModel()
    inference_dtype.apply_pi_inference_dtype(m_stock, torch.bfloat16)
    assert m_stock.paligemma_with_expert.vision_tower["encoder_layer"].weight.dtype == torch.float32
    assert m_stock.paligemma_with_expert.multi_modal_projector.weight.dtype == torch.float32
    assert m_stock.paligemma_with_expert.gemma_expert["input_layernorm"]["dense"].weight.dtype == torch.float32

    # OpenPI-aligned BF16 casts SigLIP encoder + projector + AdaRMS dense to BF16, preserving patch/pos FP32
    m_openpi = _ToyModel()
    inference_dtype.apply_pi_inference_dtype(m_openpi, torch.bfloat16, bf16_siglip=True, bf16_adarms=True)
    assert m_openpi.paligemma_with_expert.vision_tower["patch_embedding"].weight.dtype == torch.float32
    assert m_openpi.paligemma_with_expert.vision_tower["position_embedding"].weight.dtype == torch.float32
    assert m_openpi.paligemma_with_expert.vision_tower["encoder_layer"].weight.dtype == torch.bfloat16
    assert m_openpi.paligemma_with_expert.multi_modal_projector.weight.dtype == torch.bfloat16
    assert m_openpi.paligemma_with_expert.gemma_expert["input_layernorm"]["dense"].weight.dtype == torch.bfloat16
    assert m_openpi.action_in_proj.weight.dtype == torch.float32


def test_batch_siglip_matches_per_view():
    class _ToyVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 8)

        def forward(self, x: torch.Tensor):
            # (B, 3, 2, 2) -> (B, 4, 8)
            tokens = x.flatten(2).transpose(1, 2)
            return SimpleNamespace(last_hidden_state=self.proj(tokens))

    class _ToyPaligemma(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(
                vision_tower=_ToyVision(),
                multi_modal_projector=nn.Linear(8, 16),
                language_model=SimpleNamespace(embed_tokens=nn.Embedding(32, 16)),
            )

    torch.manual_seed(1)
    pali = _ToyPaligemma()
    imgs = [torch.randn(1, 3, 2, 2) for _ in range(3)]
    masks = [torch.tensor([True]), torch.tensor([True]), torch.tensor([False])]
    lang_tokens = torch.tensor([[1, 2, 3, 4]])
    lang_masks = torch.tensor([[True, True, True, False]])

    seq_emb, seq_pad, seq_att = backbone.embed_multimodal_prefix(
        imgs, masks, lang_tokens, lang_masks, paligemma=pali, expected_num_views=3, batch_siglip=False
    )
    bat_emb, bat_pad, bat_att = backbone.embed_multimodal_prefix(
        imgs, masks, lang_tokens, lang_masks, paligemma=pali, expected_num_views=3, batch_siglip=True
    )
    assert torch.allclose(bat_emb, seq_emb, atol=1e-6)
    assert torch.equal(bat_pad, seq_pad)
    assert torch.equal(bat_att, seq_att)


class _TinyPrefixSelfAttn(nn.Module):
    def __init__(self, width: int = 8, head_dim: int = 4):
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = (width // head_dim)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, head_dim, bias=False)
        self.v_proj = nn.Linear(width, head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)


class _TinyPrefixMLP(nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.up_proj = nn.Linear(width, width * 2, bias=False)
        self.down_proj = nn.Linear(width * 2, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.tanh(self.up_proj(x)))


class _TinyPrefixLayer(nn.Module):
    def __init__(self, idx: int, width: int = 8, on_enter=None):
        super().__init__()
        self.idx = idx
        self._on_enter = on_enter
        self.self_attn = _TinyPrefixSelfAttn(width=width, head_dim=4)
        self.post_attention_layernorm = nn.LayerNorm(width)
        self.mlp = _TinyPrefixMLP(width=width)
        self._in_norm = nn.LayerNorm(width)

    def input_layernorm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._on_enter is not None:
            self._on_enter(self.idx)
        return self._in_norm(hidden_states)


class _TinyPrefixBackbone(nn.Module):
    def __init__(self, num_layers: int = 10, width: int = 8, on_enter=None):
        super().__init__()
        self.layers = nn.ModuleList([_TinyPrefixLayer(i, width=width, on_enter=on_enter) for i in range(num_layers)])
        self.norm = nn.LayerNorm(width)

    @staticmethod
    def rotary_emb(value: torch.Tensor, position_ids: torch.Tensor):
        bsize, _, seq_len, head_dim = value.shape
        del position_ids
        shape = (bsize, seq_len, head_dim)
        return torch.ones(shape, dtype=value.dtype), torch.zeros(shape, dtype=value.dtype)


def _make_tiny_paligemma(num_layers: int = 10, width: int = 8, on_enter=None):
    lm = _TinyPrefixBackbone(num_layers=num_layers, width=width, on_enter=on_enter)
    return SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=num_layers)),
        model=SimpleNamespace(language_model=lm),
    )


def _resolve_aborted_error_and_modeling(monkeypatch):
    """Load real cancellation exception and Pi0.5 modeling module (stubbing optional GPU deps on CPU-only runners)."""
    try:
        from vllm_omni.diffusion.data import DiffusionRequestAbortedError as aborted_cls
    except ModuleNotFoundError:

        class _AbortedError(RuntimeError):
            pass

        aborted_cls = _AbortedError
        monkeypatch.setitem(
            sys.modules,
            "vllm_omni.diffusion.data",
            SimpleNamespace(DiffusionRequestAbortedError=aborted_cls, OmniDiffusionConfig=object, DiffusionOutput=object),
        )

    try:
        import vllm_omni.platforms  # noqa: F401
    except Exception:
        monkeypatch.setitem(
            sys.modules,
            "vllm_omni.platforms",
            SimpleNamespace(current_omni_platform=SimpleNamespace(synchronize=lambda: None)),
        )

    try:
        import vllm.model_executor.model_loader.weight_utils  # noqa: F401
        from vllm_omni.diffusion.models.pi.pi05 import modeling_pi05
    except ModuleNotFoundError:
        for mod_name in (
            "vllm",
            "vllm.logger",
            "vllm.model_executor",
            "vllm.model_executor.model_loader",
            "vllm.model_executor.model_loader.weight_utils",
        ):
            if mod_name not in sys.modules:
                pkg = types.ModuleType(mod_name)
                pkg.__path__ = []  # type: ignore[attr-defined]
                pkg.init_logger = logging.getLogger  # type: ignore[attr-defined]
                pkg.default_weight_loader = lambda param, loaded: param.data.copy_(loaded)  # type: ignore[attr-defined]
                monkeypatch.setitem(sys.modules, mod_name, pkg)
        mod_path = Path(backbone.__file__).resolve().parent.parent / "pi05" / "modeling_pi05.py"
        spec = importlib.util.spec_from_file_location("_test_modeling_pi05", mod_path)
        assert spec is not None and spec.loader is not None
        modeling_pi05 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modeling_pi05)

    return aborted_cls, modeling_pi05


def test_pi05_prefix_cancel_checkpoint_bit_identical_without_cancel(monkeypatch):
    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope

    _, modeling_pi05 = _resolve_aborted_error_and_modeling(monkeypatch)
    assert modeling_pi05._PREFIX_CANCEL_LAYER_STRIDE == 4
    assert backbone.PREFIX_CANCEL_LAYER_STRIDE == 4

    torch.manual_seed(42)
    pali = _make_tiny_paligemma(num_layers=10, width=8)
    wrapper = modeling_pi05.PaliGemmaWithActionExpertPi05.__new__(modeling_pi05.PaliGemmaWithActionExpertPi05)
    nn.Module.__init__(wrapper)
    wrapper.paligemma = pali
    wrapper.gemma_expert = SimpleNamespace(model=SimpleNamespace(layers=[]))

    hidden = torch.randn(2, 5, 8, dtype=torch.float32)
    attn_mask = torch.zeros(2, 1, 5, 5, dtype=torch.float32)
    pos_ids = torch.arange(5, dtype=torch.long)[None, :].expand(2, -1)

    ref_hidden, ref_kv = backbone.execute_prefix(
        hidden,
        attn_mask,
        pos_ids,
        pali,
        align_module_input=inference_dtype.match_module_input_dtype,
        cancel_layer_stride=None,
    )

    registry = RequestCancellationRegistry()
    sig_name = registry.create("req-no-cancel")
    try:
        with request_cancellation_scope([sig_name], enabled=True, bounded_policy_steps=True):
            (out_hidden, out_suffix), out_kv = wrapper.forward(
                attention_mask=attn_mask,
                position_ids=pos_ids,
                inputs_embeds=[hidden, None],
                use_cache=True,
            )
    finally:
        registry.finish("req-no-cancel")
        registry.close()

    assert out_suffix is None
    assert torch.equal(out_hidden, ref_hidden)
    assert len(out_kv) == len(ref_kv) == 10
    for (k_actual, v_actual), (k_ref, v_ref) in zip(out_kv, ref_kv):
        assert torch.equal(k_actual, k_ref)
        assert torch.equal(v_actual, v_ref)


@pytest.mark.parametrize(
    "group_k,cancel_at_layer",
    [
        (0, None),  # cancelled before group 0 starts -> halts before layer 0 (0 layers run)
        (1, 1),     # cancelled during group 0 (before group 1) -> halts at boundary 4
        (1, 3),     # cancelled at end of group 0 (before group 1) -> halts at boundary 4
        (2, 5),     # cancelled during group 1 (before group 2) -> halts at boundary 8
    ],
)
def test_pi05_prefix_cancel_checkpoint_halts_at_next_4_layer_boundary(monkeypatch, group_k, cancel_at_layer):
    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope

    aborted_cls, modeling_pi05 = _resolve_aborted_error_and_modeling(monkeypatch)
    stride = modeling_pi05._PREFIX_CANCEL_LAYER_STRIDE
    assert stride == 4

    executed_layers: list[int] = []
    registry = RequestCancellationRegistry()
    req_id = f"req-cancel-g{group_k}-l{cancel_at_layer}"
    sig_name = registry.create(req_id)

    def _on_layer_enter(layer_idx: int) -> None:
        executed_layers.append(layer_idx)
        if cancel_at_layer is not None and layer_idx == cancel_at_layer:
            registry.cancel([req_id])

    torch.manual_seed(7)
    pali = _make_tiny_paligemma(num_layers=10, width=8, on_enter=_on_layer_enter)
    wrapper = modeling_pi05.PaliGemmaWithActionExpertPi05.__new__(modeling_pi05.PaliGemmaWithActionExpertPi05)
    nn.Module.__init__(wrapper)
    wrapper.paligemma = pali
    wrapper.gemma_expert = SimpleNamespace(model=SimpleNamespace(layers=[]))

    hidden = torch.randn(1, 4, 8, dtype=torch.float32)
    attn_mask = torch.zeros(1, 1, 4, 4, dtype=torch.float32)
    pos_ids = torch.arange(4, dtype=torch.long)[None, :]

    try:
        if cancel_at_layer is None:
            registry.cancel([req_id])
        with request_cancellation_scope([sig_name], enabled=True, bounded_policy_steps=True):
            with pytest.raises(aborted_cls):
                wrapper.forward(
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    inputs_embeds=[hidden, None],
                    use_cache=True,
                )
    finally:
        registry.finish(req_id)
        registry.close()

    assert executed_layers == list(range(group_k * stride))
