# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent pure-torch reference of ``DeciLMForCausalLM`` (Nemotron-NAS).

The checkpoint ships its modeling code as HuggingFace remote code
(``modeling_decilm.py``), written for transformers 4.4x, and transformers has
no built-in class for ``model_type`` ``nemotron-nas``. This module is a torch
transcription of the parts of ``modeling_decilm.py`` (revision
``387156d8d6868c19f3472fa607aa9bfc4f662333`` of
``nvidia/Llama-3_3-Nemotron-Super-49B-v1``) that the checkpoint uses: full GQA
attention, no-op attention and a dense SiLU MLP. It imports neither the remote
code nor the code under ``src/``, so it is an independent reference for both
the unit tests and the golden logits of the integration test.

Numerics follow the HuggingFace eager path:

- RMSNorm computes the variance in FP32, casts to the input dtype, then
  multiplies by the weight.
- RoPE computes the frequencies in FP32, then casts cos/sin to the compute dtype.
- Attention computes the softmax in FP32, then casts to the compute dtype.

The checkpoint stores BF16 weights. The reference converts each one to the
compute dtype once, at load: a FP32 reference of the 49B checkpoint holds about
200 GB of weights in host memory, a BF16 one about 100 GB.
"""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from nemotron_nas_test_utils import (
    CheckpointReader,
    load_config_dict,
    reference_layer_geometry,
)


def reference_inv_freq(config: dict) -> torch.Tensor:
    """Return the RoPE inverse frequencies with the Llama-3 scaling of HF."""
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    base = config["rope_theta"]
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
    )
    scaling = config.get("rope_scaling") or {}
    rope_type = scaling.get("rope_type", scaling.get("type", "default"))
    if rope_type == "default":
        return inv_freq
    if rope_type != "llama3":
        raise NotImplementedError(f"The reference does not support {rope_type!r}.")

    factor = scaling["factor"]
    low_freq_factor = scaling["low_freq_factor"]
    high_freq_factor = scaling["high_freq_factor"]
    old_context_len = scaling["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(
        wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
    )
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed = (
        1 - smooth_factor
    ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium, smoothed, inv_freq_llama)


def reference_cos_sin(
    config: dict, positions: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin of shape ``[T, head_dim]`` for the positions."""
    inv_freq = reference_inv_freq(config)
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply ``DeciLMRMSNorm``. The weight has the compute dtype."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(input_dtype)


def reference_mlp(
    x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    """Apply ``DeciLMMLP``. The weights use the HF ``[out, in]`` layout."""
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def reference_attention(
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    num_heads: int,
    num_kv_heads: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Apply ``DeciLMAttention`` (eager) to ``x`` of shape ``[B, T, H]``.

    Args:
        x: The normalized hidden states.
        weights: ``q``, ``k``, ``v``, ``o`` in the HF ``[out, in]`` layout.
        num_heads: The query head count.
        num_kv_heads: The KV head count of this layer.
        cos, sin: The RoPE tables of shape ``[T, head_dim]``.
        past_kv: The cached post-RoPE K and V, each ``[B, Nkv, S, Dh]``.

    Returns:
        The attention output ``[B, T, H]`` and the new cached ``(K, V)``.
    """
    bsz, q_len, _ = x.shape
    head_dim = weights["q"].shape[0] // num_heads
    q = F.linear(x, weights["q"]).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    k = (
        F.linear(x, weights["k"])
        .view(bsz, q_len, num_kv_heads, head_dim)
        .transpose(1, 2)
    )
    v = (
        F.linear(x, weights["v"])
        .view(bsz, q_len, num_kv_heads, head_dim)
        .transpose(1, 2)
    )
    cos_b = cos[None, None, :, :]
    sin_b = sin[None, None, :, :]
    q = q * cos_b + _rotate_half(q) * sin_b
    k = k * cos_b + _rotate_half(k) * sin_b

    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=2)
        v = torch.cat([past_kv[1], v], dim=2)
    new_kv = (k, v)

    groups = num_heads // num_kv_heads
    k_rep = k.repeat_interleave(groups, dim=1)
    v_rep = v.repeat_interleave(groups, dim=1)

    kv_len = k_rep.shape[2]
    scores = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(head_dim)
    # The causal mask: query i sees the keys up to position kv_len - q_len + i.
    q_pos = torch.arange(kv_len - q_len, kv_len)[:, None]
    k_pos = torch.arange(kv_len)[None, :]
    mask = torch.where(k_pos > q_pos, torch.finfo(scores.dtype).min, 0.0).to(
        scores.dtype
    )
    scores = scores + mask
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, v_rep)
    out = out.transpose(1, 2).reshape(bsz, q_len, num_heads * head_dim)
    return F.linear(out, weights["o"]), new_kv


class DeciLMReference:
    """Full-model reference with a HuggingFace-like call interface.

    ``vllm_neuron.accuracy`` (``generate_reference_logits`` and
    ``generate_teacher_forced_logits``) calls ``model(input_ids,
    cache_position=..., past_key_values=..., use_cache=True, return_dict=True)``
    and reads ``outputs.logits[:, -1, :]`` and ``outputs.past_key_values``.
    This class gives that interface. To save memory, ``logits`` holds only the
    last position.
    """

    def __init__(self, checkpoint: str, dtype: torch.dtype):
        self.dtype = dtype
        self.config_dict = load_config_dict(checkpoint)
        self.config = SimpleNamespace(**self.config_dict)
        self.geometry = reference_layer_geometry(self.config_dict)
        self.eps = self.config_dict["rms_norm_eps"]
        self.num_heads = self.config_dict["num_attention_heads"]

        reader = CheckpointReader(checkpoint)
        self.weights = {}
        for key in reader.weight_map:
            self.weights[key] = reader.get(key).to(dtype)

    def _w(self, key: str) -> torch.Tensor:
        return self.weights[key]

    def __call__(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **kwargs,
    ):
        if cache_position is None:
            start = 0 if past_key_values is None else past_key_values[1]
            cache_position = torch.arange(start, start + input_ids.shape[1])
        kv_cache = (
            [None] * len(self.geometry)
            if past_key_values is None
            else past_key_values[0]
        )

        with torch.no_grad():
            h = F.embedding(input_ids, self._w("model.embed_tokens.weight"))
            cos, sin = reference_cos_sin(self.config_dict, cache_position, self.dtype)
            new_cache = []
            for idx, layer in enumerate(self.geometry):
                p = f"model.layers.{idx}"
                if layer["has_attention"]:
                    normed = reference_rmsnorm(
                        h, self._w(f"{p}.input_layernorm.weight"), self.eps
                    )
                    attn_out, kv = reference_attention(
                        normed,
                        {
                            name: self._w(f"{p}.self_attn.{name}_proj.weight")
                            for name in ("q", "k", "v", "o")
                        },
                        self.num_heads,
                        layer["num_kv_heads"],
                        cos,
                        sin,
                        past_kv=kv_cache[idx],
                    )
                    h = h + attn_out
                    new_cache.append(kv)
                else:
                    new_cache.append(None)
                normed = reference_rmsnorm(
                    h, self._w(f"{p}.post_attention_layernorm.weight"), self.eps
                )
                h = h + reference_mlp(
                    normed,
                    self._w(f"{p}.mlp.gate_proj.weight"),
                    self._w(f"{p}.mlp.up_proj.weight"),
                    self._w(f"{p}.mlp.down_proj.weight"),
                )
            h = reference_rmsnorm(h, self._w("model.norm.weight"), self.eps)
            logits = F.linear(h[:, -1:, :], self._w("lm_head.weight")).float()

        next_pos = int(cache_position[-1]) + 1
        return SimpleNamespace(
            logits=logits,
            past_key_values=(new_cache, next_pos) if use_cache else None,
        )


def load_reference_model(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> DeciLMReference:
    """Model loader for ``get_cached_reference_goldens`` (``model_loader``).

    The ``config`` argument is part of the loader contract. The reference reads
    the checkpoint ``config.json`` and ignores it. A dtype given by name (for
    example ``"bfloat16"``) is resolved to the torch dtype.
    """
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return DeciLMReference(model_checkpoint, dtype)


def reference_last_logits(
    checkpoint: str,
    dtype: torch.dtype,
    prompt: torch.Tensor,
    decode_tokens: torch.Tensor,
) -> list[torch.Tensor]:
    """Return the last-position logits of the prefill and of each decode step.

    The decode steps feed ``decode_tokens`` one at a time (teacher forcing).

    Args:
        checkpoint: The checkpoint directory.
        dtype: The compute dtype of the reference.
        prompt: The prompt token ids, shape ``[T]``.
        decode_tokens: The decode token ids, shape ``[steps]``.

    Returns:
        ``steps + 1`` FP32 logit rows of shape ``[vocab]``.
    """
    ref = DeciLMReference(checkpoint, dtype)
    out = ref(prompt[None, :], cache_position=torch.arange(prompt.numel()))
    logits = [out.logits[0, -1]]
    cache = out.past_key_values
    for step, token in enumerate(decode_tokens):
        pos = prompt.numel() + step
        out = ref(
            token.view(1, 1),
            cache_position=torch.tensor([pos]),
            past_key_values=cache,
        )
        cache = out.past_key_values
        logits.append(out.logits[0, -1])
    return logits
