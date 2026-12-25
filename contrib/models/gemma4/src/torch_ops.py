# SPDX-License-Identifier: Apache-2.0
"""PyTorch building blocks of the Gemma 3 / Gemma 4 decoder that need neither vLLM nor NKI.

``model.py`` imports these, so the CPU tests (``test/unit/test_gemma3_cpu.py``) compare exactly the code the model
runs against the Hugging Face reference: RMSNorm, V-norm, RoPE (default, partial/proportional and linear-scaled),
full prefill attention with the causal / sliding-window mask, the weight-name mapping and the RMSNorm ``1 + w`` fold.

Every Gemma 3 option is off by default, so the Gemma 4 ops are unchanged.
"""

import torch
from torch import nn


# =============================================================================
# RMS normalization
# =============================================================================


class Gemma4RMSNorm(nn.Module):
    """RMSNorm with a weight.

    Gemma 4 computes ``w * norm(x)`` with the normalized value cast to the input dtype first. With
    ``fp32_scale=True`` (Gemma 3) the weight multiplies in float32 before the cast, as HF ``Gemma3RMSNorm`` does.
    Gemma 3's ``1 + w`` is folded into the weight at load (``fold_norm_offset``), so the weight here is the
    multiplier itself for both families.
    """

    def __init__(
        self, hidden_size: int, eps: float, dtype: torch.dtype, fp32_scale: bool = False
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps
        self.fp32_scale = fp32_scale

    def normalize(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``w * norm(x)`` in the input dtype (the forward pass)."""
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.fp32_scale:
            return (self.weight.float() * hidden_states).to(input_dtype)
        return self.weight * hidden_states.to(input_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.normalize(hidden_states)


class Gemma4VNorm(nn.Module):
    """RMSNorm WITHOUT learnable scale (applied to V states in Gemma 4 attention; Gemma 3 has none)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(input_dtype)


# =============================================================================
# Rotary position embedding
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Interleaved RoPE (rotate_half style)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    For proportional RoPE (Gemma 4 global layers), cos/sin span the full head_dim.
    Non-rotary positions have cos=1, sin=0, so they pass through unchanged.

    Args:
        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        cos: [T, head_dim], sin: [T, head_dim]

    Returns:
        Rotated (q, k) tensors
    """
    cos = cos.unsqueeze(0)  # [1, T, head_dim]
    sin = sin.unsqueeze(0)  # [1, T, head_dim]
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class Gemma4RotaryEmbedding(nn.Module):
    """Per-layer Rotary Position Embedding.

    Each layer has its own rope_theta and head_dim. For Gemma 4 global layers with
    partial_rotary_factor=0.25, only 25% of the head dimensions are rotated,
    but the cos/sin tensors span the full head_dim (with cos=1, sin=0 for
    non-rotary positions).

    This matches the HuggingFace "proportional" RoPE implementation:
      - inv_freq denominator is always head_dim (not rotary_dim)
      - Non-rotary dimensions get zero-frequency entries (cos=1, sin=0)
      - rotate_half is applied to the full head_dim vector

    ``linear_factor`` (Gemma 3 global layers: 8) divides the inverse frequencies, as HF
    ``_compute_linear_scaling_rope_parameters`` does. 1.0 (the default) leaves them unchanged.
    """

    def __init__(
        self,
        head_dim: int,
        rope_theta: float,
        partial_rotary_factor: float,
        linear_factor: float = 1.0,
    ):
        super().__init__()
        self.rope_theta = rope_theta
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        self.linear_factor = float(linear_factor)
        self.rope_angles = int(partial_rotary_factor * head_dim // 2)
        self.nope_angles = head_dim // 2 - self.rope_angles

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq_rotated = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, 2 * self.rope_angles, 2, dtype=torch.float, device=device
                )
                / self.head_dim
            )
        )
        if self.linear_factor != 1.0:
            inv_freq_rotated = inv_freq_rotated / self.linear_factor
        if self.nope_angles > 0:
            inv_freq = torch.cat(
                [
                    inv_freq_rotated,
                    torch.zeros(self.nope_angles, dtype=torch.float, device=device),
                ]
            )
        else:
            inv_freq = inv_freq_rotated
        return inv_freq

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin embeddings for given positions.

        Returns:
            cos, sin: both of shape [T, head_dim]
            Non-rotary positions have cos=1, sin=0 (pass-through).
        """
        inv_freq = self._compute_inv_freq(device)  # [head_dim//2]
        inv_freq_expanded = inv_freq[:, None]  # [head_dim//2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(
            0, 1
        )  # [T, head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Prefill attention (full prompt, no prior KV)
# =============================================================================


def manual_sdpa(q, k, v, attn_mask, scaling):
    """Attention in float32 with PyTorch matmuls.

    q, k, v: [Nh, T, Dh] (k and v already expanded for GQA)
    attn_mask: [T, T] with -inf for masked positions, 0 for valid
    Returns: [Nh, T, Dh]
    """
    scores = torch.bmm(q.float(), k.float().transpose(1, 2))
    scores = scores * scaling
    scores = scores + attn_mask.float()
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    out = torch.bmm(attn_weights, v.float())
    return out.to(q.dtype)


def prefill_attention_torch(
    q, k, v, groups, scaling, sliding_window, dtype, bound_min=None, bound_max=None
):
    """Causal (optionally sliding-window) attention over one prompt, or over several packed prompts.

    q: [Nh, T, Dh]; k, v: [Nkv, T, Dh] with Nh = Nkv * groups (heads kv-major). Returns [Nh, T, Dh].
    ``bound_min`` / ``bound_max`` (int ``[T]``, packed prefill): token i attends only KV j with
    ``bound_min[i] <= j < bound_max[i]`` (its own prompt), on top of the causal / window mask.
    """
    nh, tokens, head_dim = q.shape
    nkv_heads = k.shape[0]
    k = (
        k.unsqueeze(1)
        .expand(nkv_heads, groups, tokens, head_dim)
        .reshape(nh, tokens, head_dim)
    )
    v = (
        v.unsqueeze(1)
        .expand(nkv_heads, groups, tokens, head_dim)
        .reshape(nh, tokens, head_dim)
    )
    device = q.device
    row_idx = torch.arange(tokens, device=device).unsqueeze(1)
    col_idx = torch.arange(tokens, device=device).unsqueeze(0)
    if sliding_window is not None:
        # Sliding window causal mask: attend only within the window.
        causal = col_idx <= row_idx
        in_window = (row_idx - col_idx) < sliding_window
        mask = causal & in_window  # [T, T]
    else:
        mask = col_idx <= row_idx
    if bound_min is not None:
        lo = bound_min.reshape(tokens, 1).to(col_idx.dtype)
        hi = bound_max.reshape(tokens, 1).to(col_idx.dtype)
        mask = mask & (col_idx >= lo) & (col_idx < hi)
    attn_mask = torch.where(
        mask,
        torch.zeros(1, dtype=dtype, device=device),
        torch.full((1,), float("-inf"), dtype=dtype, device=device),
    )
    return manual_sdpa(q, k, v, attn_mask, scaling)


# =============================================================================
# Checkpoint mapping
# =============================================================================

# Text-decoder key prefixes, probed in order. Gemma 4: ``model.language_model.``. Gemma 3 multimodal checkpoints on
# the Hub: ``language_model.model.`` (transformers 5 re-exports write ``model.language_model.``); text-only Gemma 3
# (gemma-3-1b-it): ``model.``.
TEXT_PREFIX_CANDIDATES = ("model.language_model.", "language_model.model.", "model.")

# Parameters of the multimodal checkpoints that are never loaded (text decoder only). Gemma 4 E2B / E4B also ship an
# audio tower and the vision / audio embedders.
VISION_PREFIXES = (
    "vision_tower.",
    "multi_modal_projector.",
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.embed_vision.",
)

# Our parameter names of every RMSNorm weight that carries Gemma 3's ``1 + w`` (folded at load).
NORM_OFFSET_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)
FINAL_NORM = "model.norm.weight"


def detect_text_prefix(names) -> str:
    """Return the text-decoder prefix used by a checkpoint's tensor names."""
    names = set(names)
    for cand in TEXT_PREFIX_CANDIDATES:
        if f"{cand}embed_tokens.weight" in names or any(
            n.startswith(f"{cand}layers.0.") for n in names
        ):
            return cand
    raise RuntimeError(
        f"No text decoder found in the checkpoint (tried prefixes {TEXT_PREFIX_CANDIDATES})"
    )


def text_weight_mappings(
    num_layers: int,
    prefix: str,
    k_eq_v_layers=(),
    layer_scalar: bool = True,
    per_layer_input: bool = False,
    kv_shared_layers=(),
    moe: bool = False,
) -> dict:
    """``{our parameter name: checkpoint key(s)}`` for the text decoder.

    Q/K/V map to a 3-element list (fused by the QKV weight loader). Layers in ``k_eq_v_layers`` have no
    v_proj (Gemma 4 global layers) and reuse k_proj. The LM head is tied to the embedding.

    Gemma 4 E2B / E4B: layers in ``kv_shared_layers`` load only q_proj (``q_proj_weight``) and q_norm; the
    checkpoint's k_proj / v_proj / k_norm of those layers are not used (as in transformers). ``per_layer_input``
    maps the PLE weights.

    Gemma 4 26B-A4B (``moe``): every layer also maps the router (``router.proj`` / ``router.scale`` /
    ``router.per_expert_scale``), the experts (``experts.gate_up_proj`` / ``experts.down_proj``, packed by the loaders
    in ``moe.py``) and the three extra norms.
    """
    mappings = dict()
    k_eq_v_layers = set(k_eq_v_layers)
    kv_shared_layers = set(kv_shared_layers)
    for layer_id in range(num_layers):
        src = f"{prefix}layers.{layer_id}"
        target_prefix = f"model.layers.{layer_id}"

        if layer_id in kv_shared_layers:
            mappings[f"{target_prefix}.self_attn.q_proj_weight"] = (
                f"{src}.self_attn.q_proj.weight"
            )
        else:
            qkv_sources = [
                f"{src}.self_attn.q_proj.weight",
                f"{src}.self_attn.k_proj.weight",
            ]
            if layer_id in k_eq_v_layers:
                qkv_sources.append(f"{src}.self_attn.k_proj.weight")
            else:
                qkv_sources.append(f"{src}.self_attn.v_proj.weight")
            mappings[f"{target_prefix}.self_attn.qkv_proj_weight"] = qkv_sources
        mappings[f"{target_prefix}.self_attn.o_proj_weight"] = (
            f"{src}.self_attn.o_proj.weight"
        )

        mappings[f"{target_prefix}.self_attn.q_norm.weight"] = (
            f"{src}.self_attn.q_norm.weight"
        )
        if layer_id not in kv_shared_layers:
            mappings[f"{target_prefix}.self_attn.k_norm.weight"] = (
                f"{src}.self_attn.k_norm.weight"
            )

        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            mappings[f"{target_prefix}.{norm}.weight"] = f"{src}.{norm}.weight"

        mappings[f"{target_prefix}.mlp.gate_proj_weight"] = (
            f"{src}.mlp.gate_proj.weight"
        )
        mappings[f"{target_prefix}.mlp.up_proj_weight"] = f"{src}.mlp.up_proj.weight"
        mappings[f"{target_prefix}.mlp.down_proj_weight"] = (
            f"{src}.mlp.down_proj.weight"
        )

        if layer_scalar:
            mappings[f"{target_prefix}.layer_scalar"] = f"{src}.layer_scalar"

        if moe:
            for ours, theirs in MOE_PARAM_MAP.items():
                mappings[f"{target_prefix}.{ours}"] = f"{src}.{theirs}"

        if per_layer_input:
            for name in ("per_layer_input_gate", "per_layer_projection"):
                mappings[f"{target_prefix}.{name}_weight"] = f"{src}.{name}.weight"
            mappings[f"{target_prefix}.post_per_layer_input_norm.weight"] = (
                f"{src}.post_per_layer_input_norm.weight"
            )

    mappings["model.embed_tokens.weight"] = f"{prefix}embed_tokens.weight"
    if per_layer_input:
        mappings["model.embed_tokens_per_layer.weight"] = (
            f"{prefix}embed_tokens_per_layer.weight"
        )
        mappings["model.per_layer_model_projection_weight"] = (
            f"{prefix}per_layer_model_projection.weight"
        )
        mappings["model.per_layer_projection_norm.weight"] = (
            f"{prefix}per_layer_projection_norm.weight"
        )
    mappings[FINAL_NORM] = f"{prefix}norm.weight"
    mappings["lm_head.weight"] = f"{prefix}embed_tokens.weight"
    return mappings


# Gemma 4 MoE layer parameters (ours, relative to the decoder layer) -> checkpoint names.
MOE_PARAM_MAP = {
    "moe.router_proj_weight": "router.proj.weight",
    "moe.router_scale": "router.scale",
    "moe.per_expert_scale": "router.per_expert_scale",
    "moe.gate_up_proj_weight": "experts.gate_up_proj",
    "moe.down_proj_weight": "experts.down_proj",
    "pre_feedforward_layernorm_2.weight": "pre_feedforward_layernorm_2.weight",
    "post_feedforward_layernorm_1.weight": "post_feedforward_layernorm_1.weight",
    "post_feedforward_layernorm_2.weight": "post_feedforward_layernorm_2.weight",
}
_FLOAT32_MOE_SUFFIXES = (
    ".moe.router_proj_weight",
    ".moe.router_scale",
    ".moe.per_expert_scale",
)


def is_float32_moe_param(name: str) -> bool:
    """The MoE router parameters, held in float32 whatever the model dtype."""
    return name.endswith(_FLOAT32_MOE_SUFFIXES)


def is_offset_norm(name: str) -> bool:
    return name == FINAL_NORM or name.endswith(NORM_OFFSET_SUFFIXES)


def fold_norm_offset(state_dict: dict) -> int:
    """Gemma 3 RMSNorm is ``(1 + w) * norm(x)``: replace every norm weight ``w`` by ``1 + w`` (float32 add, one
    rounding to the stored dtype). Returns the number of folded tensors."""
    folded = 0
    for name in list(state_dict):
        if is_offset_norm(name):
            t = state_dict[name]
            state_dict[name] = (t.float() + 1.0).to(t.dtype)
            folded += 1
    return folded


def bf16_rounded_embed_scale(hidden_size: int, dtype: torch.dtype) -> float:
    """``sqrt(hidden_size)`` rounded to the model dtype, as HF stores and applies it."""
    return torch.tensor(hidden_size**0.5, dtype=dtype, device="cpu").float().item()


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """``gelu_pytorch_tanh`` written out (reference for the MLP; the model uses the NKI MLP kernel)."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


# Shape rules of the nkilib MLP kernel as vllm_neuron.functional.mlp._can_use_kernel applies them (vllm-neuron 0.32,
# bf16, no bias, ComputationMode.AUTO). model.py asks the plugin's own predicate when it can import it; this copy is
# the fallback and what the CPU tests check.
_MLP_PMAX = 128
_MLP_TKG_T_LIMIT = (
    128  # _TKG_H_SHARDING_T_LIMIT: at or below it the TKG constraint applies
)
_MLP_BS_TILE = (
    128  # nkilib BS_TILE_SIZE: TKG shards on T when T >= 128 * lnc and T % lnc == 0
)
_MLP_PSUM_BANKS = 8
_MLP_I_TILE = 512
_MLP_MIN_H_I_SHARD, _MLP_MIN_I_I_SHARD, _MLP_MAX_T_I_SHARD = 7168, 1024, 256


def mlp_kernel_fits(T: int, H: int, inter: int, lnc: int) -> bool:
    """Whether the NKI MLP kernel takes a ``[T, H] x [H, inter]`` bf16 call (no bias) at ``lnc`` logical cores.

    False means ``NF.mlp`` would fall back to its torch path, whose ``F.gelu(approximate="tanh")`` the Neuron
    compile path cannot trace. TKG (T <= 128) shards H unless T >= 128 * lnc: ``(H // 128) % lnc == 0``, so
    ``H % 256 == 0`` at LNC=2. CTE: the intermediate tiles must fit the PSUM banks, ``ceil(I_eff / 512) <= 8``.
    """
    if H % _MLP_PMAX:
        return False
    if T <= _MLP_TKG_T_LIMIT:
        if T >= _MLP_BS_TILE * lnc and T % lnc == 0:
            return True
        return (H // _MLP_PMAX) % lnc == 0
    shard_i = (
        H >= _MLP_MIN_H_I_SHARD
        and inter >= _MLP_MIN_I_I_SHARD
        and T <= _MLP_MAX_T_I_SHARD
    )
    i_eff = inter // lnc if shard_i else inter
    return -(-i_eff // _MLP_I_TILE) <= _MLP_PSUM_BANKS


def geglu_mlp_torch(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Traceable GeGLU MLP: ``down(gelu_tanh(x @ gate) * (x @ up))``, weights stored ``[H, I]`` / ``[I, H]``.

    For shapes the NKI MLP kernel rejects. The tanh GELU is written out (float32, then cast to the activation dtype,
    as HF ``gelu_pytorch_tanh`` rounds it) instead of ``F.gelu``, which Dynamo does not trace on the Neuron backend.
    ``norm_weight`` applies the pre-FFN RMSNorm first, as the kernel's fused norm does (``w * norm(x)``).
    """
    dtype = x.dtype
    if norm_weight is not None:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        x = norm_weight.reshape(-1) * xf.to(dtype)
    gate = x @ gate_w
    up = x @ up_w
    return (gelu_tanh(gate.float()).to(dtype) * up) @ down_w


# =============================================================================
# Mixture of experts (Gemma 4 26B-A4B)
# =============================================================================


def moe_router_torch(
    x: torch.Tensor,
    proj_weight: torch.Tensor,
    scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
    eps: float,
    hf_rounding_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """transformers ``Gemma4TextRouter``: the affinities ``[T, E]`` (float32, zero off the top-k) and the indices ``[T, K]``.

    ``x`` is the raw residual (not the pre-FFN-normed input). Steps: RMSNorm without a weight, times
    ``scale * H**-0.5``, projection to E logits, float32 softmax, top-k, renormalize over the top-k, times
    ``per_expert_scale`` of the selected experts. Everything runs in float32 by default. With
    ``hf_rounding_dtype`` (the model dtype) the normed input, the scaled input and the logits are rounded to it, as the
    transformers module does in a bf16 model.

    The top-k is K rounds of max / mask: each round takes the highest index among the maxima, clamped into range, so a
    NaN row (padding garbage) still yields valid indices for the kernels' indirect weight loads. It selects the same
    experts as ``torch.topk`` unless two probabilities are exactly equal at the K-th place.
    """
    hidden = x.shape[-1]
    num_experts = proj_weight.shape[0]
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if hf_rounding_dtype is not None:
        xr = xf.to(hf_rounding_dtype)
        xr = xr * scale.to(hf_rounding_dtype) * (hidden**-0.5)
        logits = (xr @ proj_weight.to(hf_rounding_dtype).t()).float()
    else:
        xf = xf * (scale.float() * hidden**-0.5)
        logits = xf @ proj_weight.float().t()
    probs = torch.softmax(logits, dim=-1)

    expert_ids = torch.arange(num_experts, device=probs.device, dtype=torch.int32)
    remaining = probs
    selected = torch.zeros_like(probs, dtype=torch.bool)
    indices = []
    for _ in range(top_k):
        peak = remaining.amax(dim=-1, keepdim=True)
        index = torch.where(remaining == peak, expert_ids, -1).amax(
            dim=-1, keepdim=True
        )
        index = index.clamp(0, num_experts - 1)
        hit = expert_ids == index
        indices.append(index)
        selected = selected | hit
        remaining = remaining.masked_fill(hit, -1.0)
    weights = probs * selected.to(probs.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights * per_expert_scale.float()
    return weights, torch.cat(indices, dim=-1).to(torch.int32).contiguous()


def prefill_padding_mask(positions: torch.Tensor) -> torch.Tensor:
    """``[T]`` bool, True for the real tokens of a prefill step, False for bucket padding.

    The vLLM-Neuron runner pads a prefill step to its token bucket with token 0 at the position of the last real token
    (``neuron_model_runner`` keeps padding positions at or below the last real one), and real positions strictly
    increase. A row is padding when its position repeats the previous row's. This needs no ``argmax`` (whose choice
    among equal maxima is not guaranteed on device) and no host-side count.
    """
    same = positions[1:] == positions[:-1]
    first = torch.zeros(1, dtype=torch.bool, device=positions.device)
    return torch.logical_not(torch.cat([first, same]))


def expert_activation(gate: torch.Tensor) -> torch.Tensor:
    """Expert gate activation: ``gelu_pytorch_tanh`` (written out; float32, as in ``geglu_mlp_torch``)."""
    return gelu_tanh(gate.float())


def geglu_experts_torch(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    affinities: torch.Tensor,
) -> torch.Tensor:
    """Routed experts in torch: ``sum_e affinity[t, e] * down_e(gelu_tanh(x @ gate_e) * (x @ up_e))``.

    ``x`` ``[T, H_p]``; ``gate_up`` ``[E, H_p, 2, I_p]`` and ``down`` ``[E, I_p, H_p]`` in the kernel layout (zero
    padding included); ``affinities`` ``[T, E]``, zero for the experts a token did not select. Every expert runs on every
    token (static shapes, traceable), so this is the CPU path and the fallback for shapes the kernels do not take.
    The affinity scales each expert's output after the down projection (POST_SCALE), as in transformers.
    """
    dtype = x.dtype
    gate = torch.einsum("th,ehi->eti", x, gate_up[:, :, 0, :])
    up = torch.einsum("th,ehi->eti", x, gate_up[:, :, 1, :])
    act = expert_activation(gate).to(dtype) * up
    out = torch.einsum("eti,eih->eth", act, down)
    return torch.einsum("eth,te->th", out.float(), affinities.float()).to(dtype)


def moe_padded_sizes(
    hidden_size: int,
    intermediate_per_rank: int,
    hidden_tile: int,
    min_intermediate: int = 128,
) -> tuple[int, int]:
    """``(H_p, I_p)`` of the expert weights on one rank.

    H is padded to a multiple of ``hidden_tile``: the nkilib ``moe_cte`` shard_on_block kernel reads whole 512-column
    tiles of H (26B-A4B: 2816 -> 3072). I per rank is padded to at least ``min_intermediate`` (the kernels need
    >= 128) and to a multiple of 16 (vector DGE partition alignment). Zero padding adds exactly zero to the output.
    """
    h_p = -(-hidden_size // hidden_tile) * hidden_tile
    i_p = max(intermediate_per_rank, min_intermediate)
    i_p = -(-i_p // 16) * 16
    return h_p, i_p


def expert_shard_rows(
    intermediate_size: int, rank: int, num_shards: int
) -> tuple[int, int]:
    """``(start, size)`` of this rank's slice of the expert intermediate dimension (I-sharding over TP)."""
    shard = intermediate_size // num_shards
    return (rank % num_shards) * shard, shard


def pack_expert_gate_up(
    gate: torch.Tensor, up: torch.Tensor, padded_hidden: int, padded_inter: int
) -> torch.Tensor:
    """This rank's rows of checkpoint ``experts.gate_up_proj`` (``[E, 2 * I, H]``: gate rows, then up rows), as
    ``gate`` / ``up`` ``[E, I_r, H]`` -> ``[E, H_p, 2, I_p]`` (the kernels' fused layout), zero-padded."""
    shard, hidden = gate.shape[1], gate.shape[2]
    out = torch.stack([gate, up], dim=1).permute(0, 3, 1, 2)  # [E, H, 2, I_r]
    return torch.nn.functional.pad(
        out, (0, padded_inter - shard, 0, 0, 0, padded_hidden - hidden)
    ).contiguous()


def pack_expert_down(
    down: torch.Tensor, padded_hidden: int, padded_inter: int
) -> torch.Tensor:
    """This rank's columns of checkpoint ``experts.down_proj`` (``[E, H, I]``), as ``[E, H, I_r]`` ->
    ``[E, I_p, H_p]``, zero-padded."""
    hidden, shard = down.shape[1], down.shape[2]
    out = down.transpose(1, 2)  # [E, I_r, H]
    return torch.nn.functional.pad(
        out, (0, padded_hidden - hidden, 0, padded_inter - shard)
    ).contiguous()
