# SPDX-License-Identifier: Apache-2.0
"""Configs for Qwen3.5 (``model_type: qwen3_5`` and ``qwen3_5_moe``).

Qwen3.5 is a **hybrid** decoder: of its 24 layers, 18 are recurrent gated
DeltaNet ("linear_attention") and 6 are full GQA attention, interleaved
``[linear, linear, linear, full] x 6``. That single fact drives most of the port:
the DeltaNet layers keep a fixed-size recurrent state plus a small conv window
instead of a growing KV cache, so they need a different cache spec, a different
warmup story and a different notion of "context length" from every other model in
this plugin.

Fields are read from the checkpoint rather than hard-coded, and anything this
implementation has not been validated against raises instead of being silently
approximated — the failure mode otherwise is fluent-but-wrong output, which costs
far more to debug than an early exception.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

# <-- MODEL-SPECIFIC: the two entries HF uses in text_config.layer_types.
LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"


@dataclass
class Qwen3_5MoeParams:
    """The sparse MLP of ``qwen3_5_moe``: routed experts plus one gated shared expert.

    ``num_experts`` experts of width ``moe_intermediate_size``, top
    ``num_experts_per_tok`` per token with the probabilities renormalised, and
    a shared expert scaled by ``sigmoid(shared_expert_gate(x))``.
    """

    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    # HF renormalises the top-k probabilities (``router_top_value /= sum``) and
    # this checkpoint does not carry the flag, so True is the checkpoint's
    # behaviour rather than a default we chose.
    norm_topk_prob: bool = True
    # Routed experts in the FP8 row-scaled layout of ``convert_checkpoint.py``.
    fp8_experts: bool = False

    @classmethod
    def from_hf(cls, text_cfg: PretrainedConfig) -> Qwen3_5MoeParams | None:
        """``None`` for a dense checkpoint; the params for a MoE one."""
        num_experts = getattr(text_cfg, "num_experts", None)
        if not num_experts:
            return None

        # <-- MODEL-SPECIFIC: Qwen3-Next lets individual layers fall back to a
        # dense MLP. This checkpoint ships ``mlp_only_layers: []`` and every
        # layer is sparse; a mixed stack would need the dense MLP wired in
        # alongside, which is not implemented.
        mlp_only = tuple(getattr(text_cfg, "mlp_only_layers", ()) or ())
        if mlp_only:
            raise NotImplementedError(
                f"mlp_only_layers={list(mlp_only)} is not implemented for the "
                f"MoE variant; every layer must be sparse."
            )
        step = getattr(text_cfg, "decoder_sparse_step", 1)
        if step != 1:
            raise NotImplementedError(
                f"decoder_sparse_step={step} is not implemented; every layer "
                f"must be sparse."
            )
        scoring = getattr(text_cfg, "scoring_func", "softmax")
        if scoring != "softmax":
            raise NotImplementedError(
                f"router scoring_func={scoring!r} is not implemented; only "
                f"'softmax' has been validated."
            )

        shared = getattr(text_cfg, "shared_expert_intermediate_size", None)
        if not shared:
            raise NotImplementedError(
                "Qwen3.5-MoE without a shared expert is not implemented; the "
                "checkpoint is expected to carry shared_expert_intermediate_size."
            )

        return cls(
            num_experts=int(num_experts),
            num_experts_per_tok=int(text_cfg.num_experts_per_tok),
            moe_intermediate_size=int(text_cfg.moe_intermediate_size),
            shared_expert_intermediate_size=int(shared),
            norm_topk_prob=bool(getattr(text_cfg, "norm_topk_prob", True)),
        )


def _dtype_of(cfg: PretrainedConfig, default: torch.dtype) -> torch.dtype:
    raw = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
    if raw is None:
        return default
    if isinstance(raw, torch.dtype):
        return raw
    return getattr(torch, str(raw).replace("torch.", ""))


@dataclass
class Qwen3_5TextConfig:
    """The text decoder: hybrid DeltaNet + GQA.

    Attention (the 6 full layers):
        hidden_size 2048, 8 query heads, 2 KV heads, head_dim **256**.
        ``attn_output_gate`` adds a per-head sigmoid gate on the attention output,
        so ``q_proj`` emits twice the query width (gate half + query half).
        Rotary is **partial** (``partial_rotary_factor`` 0.25 -> 64 of 256 dims)
        and mRoPE-interleaved.

    Linear attention (the 18 DeltaNet layers):
        16 key heads and 16 value heads at head_dim 128, a depthwise conv of
        width ``linear_conv_kernel_dim`` over q/k/v, and a delta-rule recurrent
        state accumulated in ``ssm_dtype`` (float32 in this checkpoint).
    """

    hidden_size: int
    # ``None`` on a MoE checkpoint, which has no dense MLP. Read ``moe`` instead.
    intermediate_size: int | None
    num_hidden_layers: int
    layer_types: tuple[str, ...]

    # Full-attention layers
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attn_output_gate: bool
    partial_rotary_factor: float
    rope_theta: float
    mrope_section: tuple[int, ...]
    mrope_interleaved: bool

    # Linear-attention (DeltaNet) layers
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    ssm_dtype: torch.dtype

    vocab_size: int
    rms_norm_eps: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    torch_dtype: torch.dtype

    # ``None`` for a dense checkpoint; set for ``qwen3_5_moe``.
    moe: Qwen3_5MoeParams | None = None

    # Attached by ``Qwen3_5Config.from_configs``; the model reads on-device
    # sampling and logprob settings off it.
    neuron_config: object | None = None

    @property
    def is_moe(self) -> bool:
        return self.moe is not None

    @property
    def rotary_dim(self) -> int:
        """Rotary is applied to only the first ``rotary_dim`` dims of each head."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == FULL_ATTENTION)

    @property
    def linear_attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == LINEAR_ATTENTION)

    @property
    def conv_dim(self) -> int:
        """Channels the depthwise conv1d runs over: q, k and v concatenated.

        The conv is applied to the projected q/k/v of the DeltaNet block, so its
        channel count is the sum of their widths, not the model hidden size.
        """
        return (
            self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    def state_shapes(self, tp_size: int) -> tuple[tuple[int, ...], ...]:
        """Per-rank ``(recurrent_state, conv_state)`` shapes of one DeltaNet layer.

        The recurrent state is ``[value_heads, head_k_dim, head_v_dim]``; the conv
        state is ``[rows, conv_dim]``, of which the first ``kernel - 1`` rows are
        the conv window and the rest padding (when it pays, see below). The state cache moves a page in
        rows of the largest power of two (up to 8 KB) dividing every state's
        offset and size, so the recurrent state goes first and the conv state is
        padded to a multiple of the recurrent state's row: unpadded, the 1152
        float conv window of 397B-A17B at TP 64 cuts the rows to 512 B, 16 x the
        rows (and DMA descriptors) of 8 KB. The key heads are replicated when
        they do not divide ``tp_size`` (see ``Qwen3_5GatedDeltaNet``), so the
        conv width uses the per-rank count.

        Example:
            >>> cfg.state_shapes(4)  # Qwen3.5-2B  # doctest: +SKIP
            ((4, 128, 128), (4, 1536))
        """
        k_heads = max(1, self.linear_num_key_heads // tp_size)
        v_heads = self.linear_num_value_heads // tp_size
        conv_dim = 2 * k_heads * self.linear_key_head_dim + v_heads * self.linear_value_head_dim
        rec = (v_heads, self.linear_key_head_dim, self.linear_value_head_dim)
        rec_size = v_heads * self.linear_key_head_dim * self.linear_value_head_dim
        rows = self.linear_conv_kernel_dim - 1

        def row_width(size: int) -> int:  # widest power-of-two row (<= 8 KB) dividing size
            width = 8192 // self.ssm_dtype.itemsize
            while size % width:
                width //= 2
            return width

        # Pad only when an unpadded page spans more than one 128-row tile of
        # the row kernel: 2B and 397B-A17B (137 rows a page), 27B (399). At
        # 35B-A3B TP 16 (67 rows) padding measured slower (bs1 14.5 -> 16.8 ms).
        unpadded = row_width(math.gcd(rec_size, rows * conv_dim))
        if (rec_size + rows * conv_dim) // unpadded > 128:
            width = row_width(rec_size)
            while (rows * conv_dim) % width:
                rows += 1
        return rec, (rows, conv_dim)

    def state_dtypes(self) -> tuple[torch.dtype, torch.dtype]:
        """``(recurrent_dtype, conv_dtype)``, both ``ssm_dtype``.

        ``ssm_dtype`` is the checkpoint's ``mamba_ssm_dtype`` (FP32) unless
        vLLM's ``--mamba-ssm-cache-dtype`` (or ``--mamba-cache-dtype``) asks for
        another (``with_cache_dtype``). One dtype for the whole page: a BF16 conv
        window next to the FP32 recurrent state is read as a bitcast view of the
        FP32 page, which the compiler copies with one small DMA per element row
        at batch > 1.
        """
        return (self.ssm_dtype, self.ssm_dtype)

    def with_cache_dtype(self, cache_config) -> Qwen3_5TextConfig:
        """Apply vLLM's state cache dtype: ``mamba_ssm_cache_dtype``, else
        ``mamba_cache_dtype``, to both states (``"auto"`` keeps the checkpoint's).

        The factory (page geometry) and the model (``from_configs``) both call
        this, so the two agree on the page layout.
        """
        for name in ("mamba_ssm_cache_dtype", "mamba_cache_dtype"):
            value = getattr(cache_config, name, "auto") if cache_config is not None else "auto"
            if value and value != "auto":
                if value not in ("float32", "bfloat16"):
                    raise NotImplementedError(
                        f"--{name.replace('_', '-')} {value}: the DeltaNet states support "
                        "float32 and bfloat16"
                    )
                self.ssm_dtype = getattr(torch, value)
                break
        return self

    @classmethod
    def from_hf(cls, text_cfg: PretrainedConfig) -> Qwen3_5TextConfig:
        rope = getattr(text_cfg, "rope_parameters", None) or {}
        if not isinstance(rope, dict):
            rope = dict(rope)

        rope_type = rope.get("rope_type", "default")
        if rope_type != "default":
            raise NotImplementedError(
                f"Qwen3.5 rope_type {rope_type!r} is not implemented; only "
                f"'default' (plain mRoPE, no scaling) has been validated."
            )
        if not rope.get("mrope_interleaved", False):
            raise NotImplementedError(
                "Qwen3.5 with mrope_interleaved=False is not implemented; this "
                "checkpoint interleaves the mRoPE sections and the two layouts "
                "are not interchangeable."
            )

        layer_types = tuple(getattr(text_cfg, "layer_types"))
        unknown = set(layer_types) - {LINEAR_ATTENTION, FULL_ATTENTION}
        if unknown:
            raise NotImplementedError(
                f"unknown Qwen3.5 layer types {sorted(unknown)}; only "
                f"{LINEAR_ATTENTION!r} and {FULL_ATTENTION!r} are implemented."
            )
        if len(layer_types) != text_cfg.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries but "
                f"num_hidden_layers is {text_cfg.num_hidden_layers}"
            )

        # mlp_only_layers is a Qwen3-Next knob; every Qwen3.5 layer has a mixer and an MLP.
        mlp_only = tuple(getattr(text_cfg, "mlp_only_layers", ()) or ())
        if mlp_only:
            raise NotImplementedError(
                f"mlp_only_layers={list(mlp_only)} is not implemented; this "
                f"port assumes every layer has both a mixer and an MLP."
            )

        moe = Qwen3_5MoeParams.from_hf(text_cfg)
        intermediate_size = getattr(text_cfg, "intermediate_size", None)
        if moe is None and not intermediate_size:
            raise ValueError(
                "A dense Qwen3.5 checkpoint must carry intermediate_size, and a "
                "sparse one num_experts; this config has neither."
            )

        if not getattr(text_cfg, "attn_output_gate", False):
            raise NotImplementedError(
                "Qwen3.5 without attn_output_gate is not implemented; the "
                "q_proj shape depends on it (it emits gate and query halves)."
            )

        ssm_dtype = getattr(text_cfg, "mamba_ssm_dtype", "float32")
        ssm_dtype = (
            ssm_dtype
            if isinstance(ssm_dtype, torch.dtype)
            else getattr(torch, str(ssm_dtype).replace("torch.", ""))
        )

        return cls(
            hidden_size=text_cfg.hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=text_cfg.num_hidden_layers,
            layer_types=layer_types,
            num_attention_heads=text_cfg.num_attention_heads,
            num_key_value_heads=text_cfg.num_key_value_heads,
            head_dim=text_cfg.head_dim,
            attn_output_gate=True,
            partial_rotary_factor=float(rope.get("partial_rotary_factor", 1.0)),
            rope_theta=float(rope.get("rope_theta", 10000.0)),
            mrope_section=tuple(rope.get("mrope_section", ())),
            mrope_interleaved=True,
            linear_num_key_heads=text_cfg.linear_num_key_heads,
            linear_num_value_heads=text_cfg.linear_num_value_heads,
            linear_key_head_dim=text_cfg.linear_key_head_dim,
            linear_value_head_dim=text_cfg.linear_value_head_dim,
            linear_conv_kernel_dim=text_cfg.linear_conv_kernel_dim,
            ssm_dtype=ssm_dtype,
            vocab_size=text_cfg.vocab_size,
            rms_norm_eps=text_cfg.rms_norm_eps,
            tie_word_embeddings=bool(getattr(text_cfg, "tie_word_embeddings", False)),
            max_position_embeddings=text_cfg.max_position_embeddings,
            torch_dtype=_dtype_of(text_cfg, torch.bfloat16),
            moe=moe,
        )


@dataclass
class Qwen3_5Config:
    """Top-level config: the text decoder and the runner's NeuronConfig.

    The checkpoint also has a ``vision_config``, which this text-only port
    ignores.
    """

    text_config: Qwen3_5TextConfig
    neuron_config: object | None = None
    extras: dict = field(default_factory=dict)

    @classmethod
    def from_hf(cls, hf_config: PretrainedConfig) -> Qwen3_5Config:
        text_cfg = getattr(hf_config, "text_config", None)
        if text_cfg is None:
            raise ValueError("Qwen3.5 config is missing text_config")
        text = Qwen3_5TextConfig.from_hf(text_cfg)
        quant = getattr(hf_config, "neuron_quantization", None) or {}
        if getattr(hf_config, "quantization_config", None) or getattr(
            text_cfg, "quantization_config", None
        ):
            raise NotImplementedError(
                "Convert the FP8 checkpoint first: python -m qwen3_5.convert_checkpoint "
                "--src <FP8 checkpoint> --dst <output>, and serve the output."
            )
        if quant.get("format") == "fp8_row_experts":
            if text.moe is None:
                raise ValueError("fp8_row_experts needs a MoE checkpoint.")
            text.moe.fp8_experts = True
        return cls(text_config=text)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: object | None = None,
    ) -> Qwen3_5Config:
        """Entry point used by the factory: HF config plus the runner's NeuronConfig."""
        config = cls.from_hf(hf_config)
        try:
            from vllm.config import get_current_vllm_config

            cache_config = get_current_vllm_config().cache_config
        except (AssertionError, AttributeError, RuntimeError):
            cache_config = None
        config.text_config.with_cache_dtype(cache_config)
        config.text_config.neuron_config = text_neuron_config
        config.neuron_config = text_neuron_config
        return config
