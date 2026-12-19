# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared backbone composition helpers for Pi-family action models."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma.modeling_gemma import GemmaForCausalLM, apply_rotary_pos_emb
from transformers.models.paligemma.modeling_paligemma import PaliGemmaForConditionalGeneration

from vllm_omni.diffusion.cancellation import PolicyDenoisingBoundary
from vllm_omni.diffusion.models.pi.common import attention

PREFIX_CANCEL_LAYER_STRIDE = 4
PrefixKV = tuple[torch.Tensor, torch.Tensor]
ModuleInputAligner = Callable[[torch.Tensor, nn.Module], torch.Tensor]


@dataclass(frozen=True)
class GemmaVariantConfig:
    """OpenPI Gemma dimensions used by the Pi-family backbones."""

    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


def get_gemma_config(variant: str) -> GemmaVariantConfig:
    """Return the OpenPI dimensions for a supported Gemma variant."""
    if variant == "gemma_2b":
        return GemmaVariantConfig(2048, 18, 16384, 8, 1, 256)
    if variant == "gemma_300m":
        return GemmaVariantConfig(1024, 18, 4096, 8, 1, 256)
    raise ValueError(f"Unknown variant: {variant}")


def build_backbones(
    vlm_config: GemmaVariantConfig,
    action_expert_config: GemmaVariantConfig,
) -> tuple[PaliGemmaForConditionalGeneration, GemmaForCausalLM]:
    """Build the common PaliGemma prefix and stock Gemma action expert.

    Variants may modify the returned expert after construction. Pi0 keeps the
    stock RMSNorms, while Pi0.5 replaces them with timestep-conditioned AdaRMS
    modules. The returned modules are assigned directly to each concrete
    model's existing ``paligemma`` and ``gemma_expert`` attributes, preserving
    checkpoint names.
    """
    vlm_config_hf = CONFIG_MAPPING["paligemma"]()
    vlm_config_hf._vocab_size = 257152
    vlm_config_hf.image_token_index = 257152
    vlm_config_hf.text_config.hidden_size = vlm_config.width
    vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
    vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
    vlm_config_hf.text_config.head_dim = vlm_config.head_dim
    vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
    vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
    vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
    # transformers >= 5 uses ``dtype``; older versions still accept
    # ``torch_dtype``. PretrainedConfig normalizes one to the other.
    vlm_config_hf.text_config.dtype = "float32"
    vlm_config_hf.text_config.vocab_size = 257152
    vlm_config_hf.vision_config.intermediate_size = 4304
    vlm_config_hf.vision_config.projection_dim = 2048
    vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
    vlm_config_hf.vision_config.dtype = "float32"

    action_expert_config_hf = CONFIG_MAPPING["gemma"](
        head_dim=action_expert_config.head_dim,
        hidden_size=action_expert_config.width,
        intermediate_size=action_expert_config.mlp_dim,
        num_attention_heads=action_expert_config.num_heads,
        num_hidden_layers=action_expert_config.depth,
        num_key_value_heads=action_expert_config.num_kv_heads,
        vocab_size=257152,
        hidden_activation="gelu_pytorch_tanh",
        dtype="float32",
    )

    paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
    gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
    # The action expert consumes projected state/action embeddings, not tokens.
    gemma_expert.model.embed_tokens = None
    return paligemma, gemma_expert


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rotary_emb: nn.Module,
    v: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    fp32_rope: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings with optional FP32 OpenPI-aligned frequency math."""
    if fp32_rope:
        head_dim = q.shape[-1]
        freq_exp = (2.0 / head_dim) * torch.arange(head_dim // 2, dtype=torch.float32, device=q.device)
        timescale = 10000.0**freq_exp
        radians = position_ids.to(torch.float32)[:, None, :, None] / timescale[None, None, None, :]
        sin, cos = torch.sin(radians), torch.cos(radians)
        q1, q2 = q.float().chunk(2, dim=-1)
        k1, k2 = k.float().chunk(2, dim=-1)
        q_rot = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(q.dtype)
        k_rot = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(k.dtype)
        return q_rot, k_rot
    cos, sin = rotary_emb(v, position_ids)
    return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)


def embed_image(paligemma: nn.Module, pixel_values: torch.Tensor, *, bf16_siglip: bool = False) -> torch.Tensor:
    """Encode images explicitly through SigLIP and the multimodal projector.

    ``PaliGemmaModel.get_image_features`` has changed scaling behavior across
    Transformers releases. Calling the two stable submodules directly keeps
    Pi0 and Pi0.5 on the same unambiguous path.

    When ``bf16_siglip`` is enabled, mirrors OpenPI ``siglip.py``: patch conv +
    position embedding run in FP32, then the encoder layers, ``post_layernorm``,
    and multimodal projector run in BF16.
    """
    vision_tower = paligemma.model.vision_tower
    projector = paligemma.model.multi_modal_projector
    if bf16_siglip:
        vision_model = getattr(vision_tower, "vision_model", vision_tower)
        hidden = vision_model.embeddings(
            pixel_values.to(dtype=vision_model.embeddings.patch_embedding.weight.dtype)
        )
        enc_dtype = vision_model.encoder.layers[0].self_attn.q_proj.weight.dtype
        hidden = hidden.to(dtype=enc_dtype)
        enc_out = vision_model.encoder(inputs_embeds=hidden)
        lhs = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]
        image_features = vision_model.post_layernorm(lhs)
        proj_w = getattr(getattr(projector, "linear", projector), "weight", None)
        if proj_w is not None and image_features.dtype != proj_w.dtype:
            image_features = image_features.to(dtype=proj_w.dtype)
        return projector(image_features)

    parameters = getattr(vision_tower, "parameters", None)
    if parameters is not None:
        target_dtype = next((param.dtype for param in parameters() if param.is_floating_point()), None)
        if target_dtype is not None:
            pixel_values = pixel_values.to(dtype=target_dtype)
    vision_outputs = vision_tower(pixel_values)
    return projector(vision_outputs.last_hidden_state)


def embed_language_tokens(paligemma: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Return canonical Gemma-scaled language embeddings across releases.

    Transformers <=5.3 applies ``sqrt(hidden_size)`` inside ``GemmaModel.forward``
    (which the Pi kernels bypass). In >=5.4 the embedding module self-applies
    the scale. Apply it explicitly in the buffer's dtype so FP32 mode retains
    FP32 arithmetic while mixed-BF16 matches LeRobot's fully cast inner-model
    buffers.
    """
    embed_tokens = paligemma.model.language_model.embed_tokens
    embed_scale = getattr(embed_tokens, "embed_scale", None)
    weight = getattr(embed_tokens, "weight", None)
    if isinstance(embed_scale, torch.Tensor) and isinstance(weight, torch.Tensor):
        embeddings = torch.nn.functional.embedding(
            tokens,
            weight,
            getattr(embed_tokens, "padding_idx", None),
            getattr(embed_tokens, "max_norm", None),
            getattr(embed_tokens, "norm_type", 2.0),
            getattr(embed_tokens, "scale_grad_by_freq", False),
            getattr(embed_tokens, "sparse", False),
        )
        return embeddings.to(dtype=embed_scale.dtype) * embed_scale

    embeddings = embed_tokens(tokens)
    if embed_scale is None:
        return embeddings * math.sqrt(embeddings.shape[-1])
    return embeddings


def _keep_input_dtype(tensor: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """Leave module inputs unchanged when the variant needs no dtype bridge."""
    del module
    return tensor


def embed_multimodal_prefix(
    images: list[torch.Tensor],
    image_masks: list[torch.Tensor],
    lang_tokens: torch.Tensor,
    lang_masks: torch.Tensor,
    *,
    paligemma: nn.Module,
    expected_num_views: int | None = None,
    batch_siglip: bool = False,
    bf16_siglip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compose ordered camera and language embeddings into one prefix.

    Cameras are embedded one slot at a time (or stacked across views in a single
    SigLIP forward when ``batch_siglip=True``) and retain their configured order.
    Each per-batch camera-validity bit is expanded across that camera's image
    tokens, so a missing camera keeps its fixed token positions while masking
    every token in the slot. Language embeddings and their padding mask follow
    the image slots.

    Language embedding scaling and the explicit SigLIP/projector path are owned
    here so variants cannot drift. All prefix block markers are false, making
    the prefix bidirectional; each variant declares its own causal boundary
    when it appends the suffix.

    Camera count remains caller-owned: variants with a fixed deployment layout
    pass ``expected_num_views``; variants without one leave it unset.
    """
    num_views = len(images)
    if len(image_masks) != num_views:
        raise ValueError(
            f"images and image_masks must contain the same number of views, got {num_views} and {len(image_masks)}."
        )
    if expected_num_views is not None and num_views != expected_num_views:
        raise ValueError(f"Expected exactly {expected_num_views} image views, got {num_views}.")

    embeddings: list[torch.Tensor] = []
    padding_masks: list[torch.Tensor] = []

    if batch_siglip and num_views > 1:
        batch_size = images[0].shape[0]
        stacked = torch.cat(images, dim=0)  # (num_views * B, 3, H, W)
        batched_emb = embed_image(paligemma, stacked, bf16_siglip=True) if bf16_siglip else embed_image(paligemma, stacked)
        num_image_tokens = batched_emb.shape[1]
        view_embs = batched_emb.view(num_views, batch_size, num_image_tokens, -1)
        for v_idx, image_mask in enumerate(image_masks):
            embeddings.append(view_embs[v_idx])
            padding_masks.append(image_mask[:, None].expand(batch_size, num_image_tokens))
    else:
        for image, image_mask in zip(images, image_masks):
            image_embedding = embed_image(paligemma, image, bf16_siglip=True) if bf16_siglip else embed_image(paligemma, image)
            batch_size, num_image_tokens = image_embedding.shape[:2]
            embeddings.append(image_embedding)
            padding_masks.append(image_mask[:, None].expand(batch_size, num_image_tokens))

    language_embedding = embed_language_tokens(paligemma, lang_tokens)
    embeddings.append(language_embedding)
    padding_masks.append(lang_masks)

    prefix_embeddings = torch.cat(embeddings, dim=1)
    prefix_padding_masks = torch.cat(padding_masks, dim=1)
    prefix_attention_markers = torch.zeros(
        (prefix_padding_masks.shape[0], prefix_embeddings.shape[1]),
        dtype=torch.bool,
        device=prefix_embeddings.device,
    )
    return prefix_embeddings, prefix_padding_masks, prefix_attention_markers


def execute_prefix_layer(
    layer_idx: int,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    paligemma: nn.Module,
    *,
    align_module_input: ModuleInputAligner = _keep_input_dtype,
    sdpa_attn: bool = False,
    fp32_attn_logits: bool = False,
    fp32_rope: bool = False,
) -> tuple[torch.Tensor, PrefixKV]:
    """Run one ordinary PaliGemma prefix layer and return its post-RoPE K/V.

    The prefix contains ordered image and language tokens and never sees the
    action expert's timestep conditioning. Both Pi variants therefore use the
    stock Gemma residual path here. ``align_module_input`` keeps dtype policy
    explicit at projection boundaries for mixed-dtype checkpoints.

    K/V are cached after RoPE with shape
    ``(batch, num_kv_heads, prefix_length, head_dim)``. The model-specific
    suffix executor later combines them with freshly projected suffix K/V.
    """
    model = paligemma.model.language_model
    layer = model.layers[layer_idx]

    residual = hidden_states
    normalized = layer.input_layernorm(hidden_states)
    normalized = align_module_input(normalized, layer.self_attn.q_proj)

    hidden_shape = (*normalized.shape[:-1], -1, layer.self_attn.head_dim)
    query = layer.self_attn.q_proj(normalized).view(hidden_shape).transpose(1, 2)
    key = layer.self_attn.k_proj(normalized).view(hidden_shape).transpose(1, 2)
    value = layer.self_attn.v_proj(normalized).view(hidden_shape).transpose(1, 2)

    query, key = apply_rope(query, key, model.rotary_emb, value, position_ids, fp32_rope=fp32_rope)

    attended = attention.compute_attention(
        query,
        key,
        value,
        attention_mask,
        num_kv_groups=layer.self_attn.num_key_value_groups,
        scaling=1.0 / math.sqrt(layer.self_attn.head_dim),
        sdpa_attn=sdpa_attn,
        fp32_attn_logits=fp32_attn_logits,
    )
    attended = attended.transpose(1, 2).reshape(
        query.shape[0],
        -1,
        query.shape[1] * layer.self_attn.head_dim,
    )

    attended = align_module_input(attended, layer.self_attn.o_proj)
    hidden_states = layer.self_attn.o_proj(attended) + residual
    residual = hidden_states

    normalized = layer.post_attention_layernorm(hidden_states)
    normalized = align_module_input(normalized, layer.mlp.up_proj)
    hidden_states = layer.mlp(normalized) + residual
    return hidden_states, (key, value)


def execute_prefix(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    paligemma: nn.Module,
    *,
    align_module_input: ModuleInputAligner = _keep_input_dtype,
    sdpa_attn: bool = False,
    fp32_attn_logits: bool = False,
    fp32_rope: bool = False,
    cancel_layer_stride: int | None = None,
) -> tuple[torch.Tensor, list[PrefixKV]]:
    """Execute the complete shared PaliGemma prefix and collect its KV cache.

    When ``cancel_layer_stride`` is positive, places a cooperative
    :class:`PolicyDenoisingBoundary` around each ``cancel_layer_stride``-layer
    group so an in-flight request cancellation halts at the next group boundary
    while remaining bit-identical when no cancellation arrives.
    """
    language_model = paligemma.model.language_model
    # LeRobot aligns the complete residual stream with the decoder precision
    # before layer 0.  This is intentionally earlier than the per-projection
    # bridges in ``execute_prefix_layer``: RMSNorm and residual additions must
    # observe the same dtype as the reference model in mixed-BF16 mode.
    hidden_states = align_module_input(
        hidden_states,
        language_model.layers[0].self_attn.q_proj,
    )
    num_layers = len(language_model.layers)
    prefix_boundary = (
        PolicyDenoisingBoundary(hidden_states.device)
        if cancel_layer_stride is not None and cancel_layer_stride > 0
        else None
    )
    kv_cache: list[PrefixKV] = []
    for layer_idx in range(num_layers):
        if prefix_boundary is not None and layer_idx % cancel_layer_stride == 0:
            prefix_boundary.before_step()
        hidden_states, layer_kv = execute_prefix_layer(
            layer_idx,
            hidden_states,
            attention_mask,
            position_ids,
            paligemma,
            align_module_input=align_module_input,
            sdpa_attn=sdpa_attn,
            fp32_attn_logits=fp32_attn_logits,
            fp32_rope=fp32_rope,
        )
        kv_cache.append(layer_kv)
        if prefix_boundary is not None and (
            (layer_idx + 1) % cancel_layer_stride == 0 or (layer_idx + 1) == num_layers
        ):
            prefix_boundary.after_step()
    return language_model.norm(hidden_states), kv_cache
