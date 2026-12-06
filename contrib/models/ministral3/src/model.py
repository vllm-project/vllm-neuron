# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 text decoder on the plugin's Llama 3 implementation.

The Ministral 3 decoder is a Llama decoder with three differences, all handled here by subclassing the classes in
``vllm_neuron.model.llama3`` (no plugin core changes):

1. **YaRN RoPE** (``rope_type: "yarn"``, 43 of 64 rotary frequencies change for Ministral-3-8B, so it matters at every
   position). :class:`YarnRotaryEmbedding` replaces the model's rotary table.
2. **Llama 4 query scaling** past ``original_max_position_embeddings`` (16384):
   ``q *= 1 + beta * log(1 + floor(pos / 16384))`` after RoPE. Prefill scales the query rows; decode passes the
   per-token scale to a vendored copy of the fused decode kernel (``kernels/attention_block_tkg_qscale.py``), because
   the library kernel scales Q by one scalar. Active only when ``max_model_len > 16384``.
3. **Checkpoint layout**: the decoder weights are under ``language_model.`` (the repo is the multimodal
   ``Mistral3ForConditionalGeneration``).

Also: the decode MLP turns off nkilib's gate/up column tiling above 8192 intermediate per core (TP=1), where it does
not fit SBUF (``NCC_INKI016 Stack out of memory``).

ANNOTATION GUIDE (same as the plugin's llama3/model.py):
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep when porting.
  # <-- MODEL-SPECIFIC: ...    Model-specific. Change when porting.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os

import torch
from torch import nn

import vllm_neuron.functional as NF
import vllm_neuron.model.llama3.model as _llama
import vllm_neuron.model.llama3.model_static_fp8 as _llama_fp8
import vllm_neuron.model.llama3.quantization as _llama_quant
from vllm_neuron.model.llama3.quantization import QuantScheme
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

from .config import Ministral3LlamaConfig

logger = logging.getLogger(__name__)

TEXT_PREFIX = "language_model."
# Above this intermediate width per core, nkilib's column-tiled gate/up projection (which stages [T, I] fp32 in
# SBUF) fails to compile. The LHS/RHS-swap gate/up path is used instead.
DECODE_MLP_COLUMN_TILING_MAX_I = 8192


# =============================================================================
# RoPE: YaRN
# =============================================================================


class YarnRotaryEmbedding(nn.Module):
    """<-- MODEL-SPECIFIC: YaRN rotary table (transformers ``_compute_yarn_parameters``).

    Same interface as ``vllm_neuron.model.llama3.model.LlamaRotaryEmbedding`` (``forward`` returns cos/sin of shape
    [T, head_dim]; ``forward_half_transposed`` returns [head_dim / 2, T]). cos/sin are multiplied by YaRN's
    ``attention_factor`` (1.0 for Ministral-3-8B: mscale == mscale_all_dim).
    """

    def __init__(self, config: Ministral3LlamaConfig):
        super().__init__()
        self.head_dim = config.head_dim
        rp = dict(config.yarn_rope_parameters or config.rope_parameters)
        self.rope_parameters = rp
        self.rope_theta = float(rp["rope_theta"])
        self.attention_factor = 1.0
        self.is_yarn = rp.get("rope_type") == "yarn"
        if self.is_yarn:
            if rp.get("partial_rotary_factor", 1.0) != 1.0:
                raise NotImplementedError("YaRN with partial_rotary_factor != 1")
            orig = rp.get("original_max_position_embeddings")
            factor = rp.get("factor")
            if factor is None:
                factor = config.max_position_embeddings / orig
            self.yarn_factor = float(factor)
            self.yarn_orig_max_position = int(orig)
            self.yarn_beta_fast = float(rp.get("beta_fast") or 32)
            self.yarn_beta_slow = float(rp.get("beta_slow") or 1)
            self.yarn_truncate = bool(rp.get("truncate", True))

            def get_mscale(scale, mscale=1.0):
                return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

            attention_factor = rp.get("attention_factor")
            mscale, mscale_all_dim = rp.get("mscale"), rp.get("mscale_all_dim")
            if attention_factor is None:
                if mscale and mscale_all_dim:
                    attention_factor = get_mscale(self.yarn_factor, mscale) / get_mscale(self.yarn_factor, mscale_all_dim)
                else:
                    attention_factor = get_mscale(self.yarn_factor)
            self.attention_factor = float(attention_factor)

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        dim, base = self.head_dim, self.rope_theta
        pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float, device=device) / dim)
        if not self.is_yarn:
            return 1.0 / pos_freqs
        orig = self.yarn_orig_max_position

        def correction_dim(num_rotations):
            return (dim * math.log(orig / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

        low, high = correction_dim(self.yarn_beta_fast), correction_dim(self.yarn_beta_slow)
        if self.yarn_truncate:
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (self.yarn_factor * pos_freqs)
        ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0, 1)
        extrapolation_factor = 1 - ramp
        return inv_freq_interpolation * (1 - extrapolation_factor) + inv_freq_extrapolation * extrapolation_factor

    def forward(self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype):
        inv_freq = self._compute_inv_freq(device)
        freqs = (inv_freq[:, None].float() @ position_ids[None, :].float()).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        if self.attention_factor != 1.0:
            cos, sin = cos * self.attention_factor, sin * self.attention_factor
        return cos.to(dtype=dtype), sin.to(dtype=dtype)

    def forward_half_transposed(self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype):
        inv_freq = self._compute_inv_freq(device)
        freqs = inv_freq[:, None].float() @ position_ids[None, :].float()  # [Hd/2, T]
        cos, sin = freqs.cos(), freqs.sin()
        if self.attention_factor != 1.0:
            cos, sin = cos * self.attention_factor, sin * self.attention_factor
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


# =============================================================================
# Llama 4 query scaling
# =============================================================================


def llama4_query_scale(positions: torch.Tensor, beta: float, original_max: int) -> torch.Tensor:
    """<-- MODEL-SPECIFIC: ``1 + beta * log(1 + floor(pos / original_max))`` per token (fp32, shape of ``positions``)."""
    p = positions.to(torch.float32)
    return 1.0 + beta * torch.log1p(torch.floor(p / float(original_max)))


class _Llama4ScalingMixin:
    """Prefill and decode query scaling for the BF16 and the static-FP8 attention.

    Prefill: the attention's ``forward_prefill`` runs unchanged, with ``NF.qkv_proj`` wrapped for that call so the
    returned Q rows are scaled (the fused RoPE has already run, so the scale is applied after RoPE). Decode: the
    attention's ``forward_decode`` runs unchanged, with ``NF.attention_decode`` replaced for that call by the vendored
    kernel wrapper that takes ``q_scale``. Nothing changes when ``llama_4_scaling_active`` is False.
    """

    def _init_l4(self, config: Ministral3LlamaConfig) -> None:
        self.l4_beta = config.llama_4_scaling_beta if config.llama_4_scaling_active else None
        self.l4_orig = config.llama_4_scaling_original_max

    def forward_prefill(self, *args, **kwargs):
        if getattr(self, "fp8_packed", False) and self.num_key_value_heads_per_rank > 1 and _packed_roundtrip():
            with _patched(_llama, "scatter_packed_k", _scatter_packed_k_roundtrip), _patched(
                _llama_fp8, "scatter_packed_k", _scatter_packed_k_roundtrip
            ):
                return self._forward_prefill_l4(*args, **kwargs)
        return self._forward_prefill_l4(*args, **kwargs)

    def _forward_prefill_l4(self, hidden_states, positions, position_embeddings, attn_metadata=None, *args, **kwargs):
        if self.l4_beta is None or attn_metadata is None:
            return super().forward_prefill(hidden_states, positions, position_embeddings, attn_metadata, *args, **kwargs)
        scale = llama4_query_scale(positions, self.l4_beta, self.l4_orig)  # [T]
        nq, hd = self.num_attention_heads_per_rank, self.head_dim
        real = NF.qkv_proj

        def qkv_proj_scaled(*a, **kw):
            out = real(*a, **kw)
            # In-kernel KV write: (q [1, T, Nq*Hd], k_cache, v_cache). Otherwise one [1, T, I] tensor.
            q = out[0] if isinstance(out, tuple) else out
            t = q.shape[1]
            s = scale.to(q.dtype).view(1, t, 1, 1)
            if isinstance(out, tuple):
                q = (q.view(1, t, nq, hd) * s).view(q.shape)
                return (q,) + tuple(out[1:])
            qd = nq * hd
            return torch.cat([(q[..., :qd].view(1, t, nq, hd) * s).view(1, t, qd), q[..., qd:]], dim=-1)

        with _patched(NF, "qkv_proj", qkv_proj_scaled):
            return super().forward_prefill(hidden_states, positions, position_embeddings, attn_metadata, *args, **kwargs)

    def forward_decode(self, hidden_states, positions, position_embeddings, attn_metadata, *args, **kwargs):
        if self.l4_beta is None:
            return super().forward_decode(hidden_states, positions, position_embeddings, attn_metadata, *args, **kwargs)
        from .kernels.qscale_decode import attention_decode_qscale

        scale = llama4_query_scale(positions, self.l4_beta, self.l4_orig)

        def attention_decode_scaled(*a, **kw):
            x = kw.get("X", a[0] if a else None)
            return attention_decode_qscale(*a, q_scale=scale.view(x.shape[0], x.shape[1]), **kw)

        with _patched(NF, "attention_decode", attention_decode_scaled):
            return super().forward_decode(hidden_states, positions, position_embeddings, attn_metadata, *args, **kwargs)


@contextlib.contextmanager
def _patched(obj, name, value):
    """Replace ``obj.name`` for the duration of a (trace-time) call."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _packed_roundtrip() -> bool:
    """``MINISTRAL3_FP8_PACKED_PREFILL_ROUNDTRIP=0`` keeps the plugin's pair scatter (default: replace it)."""
    return os.environ.get("MINISTRAL3_FP8_PACKED_PREFILL_ROUNDTRIP", "1") != "0"


def _packed_write_mode() -> str:
    """``MINISTRAL3_FP8_PACKED_PREFILL_WRITE``: ``merge`` (default), ``flat``, ``pairs`` or ``layer``; see below."""
    return os.environ.get("MINISTRAL3_FP8_PACKED_PREFILL_WRITE", "merge")


# Smallest prefill bucket (tokens) that uses the pair store in ``flat`` mode; smaller buckets use ``layer``.
_FLAT_MIN_TOKENS = int(os.environ.get("MINISTRAL3_FP8_PACKED_PREFILL_FLAT_MIN", "256"))


def _scatter_packed_k_roundtrip(k_cache, k_flat, block_indices, head_indices, position_indices):
    """Packed-FP8 K prefill write that does not go out of bounds on trn2.

    The plugin's ``scatter_packed_k`` gathers the target pairs with three index tensors (``k_cache[(block, head,
    pair)]``), merges the new lanes in, and stores them back with ``index_put_`` on the same three indices. With more
    than one KV head per rank this reads out of bounds on trn2 (``nrta status=1006``, vector DGE out-of-bound, at the
    first prefill warmup; reproduced on the stock Llama 3 model, Llama-3.1-8B with 4 layers, TP=4). Doing both the
    gather and the store through one flattened index over the cache viewed [blocks * Nkh * block_len // 2, d_head, 2]
    runs correctly, as does a flattened store without the gather. A mix (one flattened, one 3-index) still fails.

    Modes (``MINISTRAL3_FP8_PACKED_PREFILL_WRITE``):
      * ``merge`` (default): the plugin's algorithm (gather, keep the stored byte for a padding lane, store), both
        through the flattened index. Same contract as ``scatter_packed_k``: the two lanes of a pair share a block.
      * ``flat``: store whole pairs through the flattened index, no gather. Exact when every pair the step touches is
        new in both lanes or new in lane 0 with lane 1 a future position (a single-prompt prefill from an even
        position). The 128-token bucket keeps ``layer`` (neuronx-cc 2.29 rejected it there once: NCC_IIGCA117).
      * ``pairs``: ``flat`` with three index tensors.
      * ``layer``: un-swizzle -> scatter -> re-swizzle of the whole layer (traffic = the K cache of the layer).
    """
    from vllm_neuron.functional.attention.attention_decode import _swizzle_packed_k, _unswizzle_packed_k

    mode = _packed_write_mode()
    if mode == "flat" and k_flat.shape[0] // k_cache.shape[1] < _FLAT_MIN_TOKENS:
        mode = "layer"
    if mode == "layer":
        k_unpacked = _unswizzle_packed_k(k_cache)
        k_unpacked.index_put_((block_indices, head_indices, position_indices), k_flat)
        k_cache.copy_(_swizzle_packed_k(k_unpacked))
        return
    nblk, nkh, half, d, two = k_cache.shape
    k_pairs = k_flat.view(-1, 2, d).transpose(1, 2).contiguous()  # [rows / 2, d, 2]
    b2, h2, p2 = block_indices.view(-1, 2), head_indices.view(-1, 2), position_indices.view(-1, 2)
    valid = b2 > 0  # a row in block 0 (the null block) is padding
    lane0 = valid[:, 0]  # take the coordinate of a valid lane (lane 0 unless it is padding)
    blk = torch.where(lane0, b2[:, 0], b2[:, 1])
    head = torch.where(lane0, h2[:, 0], h2[:, 1])
    outer = torch.div(torch.where(lane0, p2[:, 0], p2[:, 1]), 2, rounding_mode="floor")
    if mode == "pairs":
        k_cache.index_put_((blk, head, outer), k_pairs)
        return
    if mode == "merge":
        # All-padding pairs go to the block-0 scratch slot (byte-identical self-writes, as in the plugin).
        any_valid = valid.any(dim=1)
        blk = torch.where(any_valid, blk, torch.zeros_like(blk))
        outer = torch.where(any_valid, outer, torch.zeros_like(outer))
    flat = (blk * nkh + head) * half + outer
    view = k_cache.view(nblk * nkh * half, d, two)
    if mode == "merge":
        k_pairs = torch.where(valid.unsqueeze(1), k_pairs, view.index_select(0, flat)).contiguous()
    view.index_put_((flat,), k_pairs)


class Ministral3Attention(_Llama4ScalingMixin, _llama.LlamaAttention):
    """BF16 attention with Llama 4 query scaling."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self._init_l4(config)


class Ministral3AttentionFP8(_Llama4ScalingMixin, _llama_fp8.LlamaAttention):
    """Static-FP8 attention with Llama 4 query scaling."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self._init_l4(config)


# =============================================================================
# MLP: no gate/up column tiling above 8192 per core
# =============================================================================


def decode_mlp_column_tiling(intermediate_per_rank: int):
    """``column_tiling`` for NF.mlp: None (kernel default) up to the limit, False above it.

    ``MINISTRAL3_MLP_COLUMN_TILING=0`` forces it off, ``=1`` keeps the default.
    """
    env = os.environ.get("MINISTRAL3_MLP_COLUMN_TILING")
    if env == "0":
        return False
    if env == "1":
        return None
    return False if intermediate_per_rank > DECODE_MLP_COLUMN_TILING_MAX_I else None


class _ColumnTilingMixin:
    def forward(self, hidden_states, is_prefill, *args, **kwargs):
        ct = decode_mlp_column_tiling(self.intermediate_size_per_rank)
        if ct is None or is_prefill:
            return super().forward(hidden_states, is_prefill, *args, **kwargs)
        real = NF.mlp

        def mlp_no_column_tiling(*a, **kw):
            kw.setdefault("column_tiling", ct)
            return real(*a, **kw)

        with _patched(NF, "mlp", mlp_no_column_tiling):
            return super().forward(hidden_states, is_prefill, *args, **kwargs)


class Ministral3MLP(_ColumnTilingMixin, _llama.LlamaMLP):
    pass


class Ministral3MLPFP8(_ColumnTilingMixin, _llama_fp8.LlamaMLP):
    pass


def resolve_ministral3_classes(quant_spec, layer_index):
    """Ministral 3 counterpart of ``llama3.quantization.resolve_attention_mlp_classes``."""
    attn_cls, mlp_cls = _ORIG_RESOLVE(quant_spec, layer_index)
    attn = {_llama.LlamaAttention: Ministral3Attention, _llama_fp8.LlamaAttention: Ministral3AttentionFP8}.get(attn_cls)
    mlp = {_llama.LlamaMLP: Ministral3MLP, _llama_fp8.LlamaMLP: Ministral3MLPFP8}.get(mlp_cls)
    if attn is None or mlp is None:
        raise NotImplementedError(
            f"Ministral 3 supports BF16 and static per-tensor FP8 layers; layer {layer_index} resolved to "
            f"{attn_cls.__name__}/{mlp_cls.__name__}."
        )
    return attn, mlp


_ORIG_RESOLVE = _llama_quant.resolve_attention_mlp_classes


@contextlib.contextmanager
def ministral3_build_scope():
    """While a Ministral 3 model is built: the Llama model builds our rotary table and layer classes.

    ``LlamaModel.__init__`` constructs ``LlamaRotaryEmbedding`` (which rejects YaRN) and each decoder layer resolves
    its attention / MLP classes through ``quantization.resolve_attention_mlp_classes``. Both are looked up at call
    time, so swapping them for the duration of the constructor injects the Ministral 3 classes without editing the
    plugin. The runner builds the model once per worker, under ``torch.device("meta")``.
    """
    with _patched(_llama, "LlamaRotaryEmbedding", YarnRotaryEmbedding), _patched(
        _llama_quant, "resolve_attention_mlp_classes", resolve_ministral3_classes
    ):
        yield


class _DraftYarnRotary(YarnRotaryEmbedding):
    """YaRN rotary built from a plain ``LlamaConfig`` (the EAGLE-3 drafter's), whose ``rope_parameters`` is YaRN."""

    def __init__(self, config):
        rp = dict(config.rope_parameters)
        if "type" in rp and "rope_type" not in rp:
            rp["rope_type"] = rp["type"]
        shim = type("_Cfg", (), {})()
        shim.head_dim = config.head_dim
        shim.yarn_rope_parameters = rp
        shim.rope_parameters = rp
        shim.max_position_embeddings = config.max_position_embeddings
        super().__init__(shim)


@contextlib.contextmanager
def eagle3_yarn_scope():
    """While the EAGLE-3 drafter is built: its ``LlamaRotaryEmbedding`` is the YaRN rotary (same table as the target).

    The drafter module imports ``LlamaRotaryEmbedding`` by name, so the swap is on that module.
    """
    from vllm_neuron.model.llama3 import eagle3_model as _eagle3

    with _patched(_eagle3, "LlamaRotaryEmbedding", _DraftYarnRotary):
        yield


# =============================================================================
# Model
# =============================================================================


def _prefixed(mappings: dict, prefix: str, model: nn.Module) -> dict:
    """Prefix every checkpoint name ``mappings`` gives (and the identity mappings of unmapped parameters)."""
    out = {}
    for name, _ in model.named_parameters():
        src = mappings.get(name, name)
        out[name] = [prefix + k for k in src] if isinstance(src, list) else prefix + src
    return out


class Ministral3TextModel(_llama.LlamaForCausalLM):
    """<-- MODEL-SPECIFIC: Llama 3 decoder that reads the ``language_model.*`` checkpoint keys.

    ``vision_tower.*`` and ``multi_modal_projector.*`` are never mapped here, so they are not loaded. With images
    enabled :class:`ministral3_neuron.multimodal.Ministral3ForConditionalGeneration` extends this class with the
    vision tower and the encoder merge.
    """

    def __init__(self, config: Ministral3LlamaConfig):
        with ministral3_build_scope():
            super().__init__(config)

    @classmethod
    def from_configs(cls, hf_config, neuron_config):
        from .config import ministral3_llama_config

        return cls(ministral3_llama_config(hf_config, neuron_config))

    # ── Weights ──────────────────────────────────────────────────────────

    def _checkpoint_prefix(self, checkpoint: SafetensorsCheckpoint) -> str:
        if checkpoint.is_dummy:
            return ""
        names = checkpoint.get_tensor_names()
        return TEXT_PREFIX if any(n.startswith(TEXT_PREFIX) for n in names) else ""

    def load_weights(self, checkpoint_path, device, cache_dir):
        """``LlamaForCausalLM.load_weights`` with every checkpoint key under ``language_model.``.

        Runs the base loader with ``SafetensorsCheckpoint`` resolving prefixed names, so the base mappings (fused QKV,
        static-FP8 scales, KV scales) stay in one place.
        """
        probe = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        prefix = self._checkpoint_prefix(probe)
        logger.info("ministral3: checkpoint prefix %r", prefix)
        if not prefix:
            return super().load_weights(checkpoint_path, device, cache_dir)
        with _prefixed_checkpoint(prefix):
            return super().load_weights(checkpoint_path, device, cache_dir)

    def load_weights_lite(self, checkpoint_path, device, cache_dir):
        probe = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        prefix = self._checkpoint_prefix(probe)
        if not prefix:
            return super().load_weights_lite(checkpoint_path, device, cache_dir)
        with _prefixed_checkpoint(prefix):
            return super().load_weights_lite(checkpoint_path, device, cache_dir)


class _PrefixedIndex(dict):
    """Tensor-name index seen as unprefixed names.

    Stores the real (prefixed) names; ``k in idx`` / ``idx[k]`` / iteration use the name without ``prefix``. Names
    outside the prefix (vision tower, projector) are hidden. ``__setitem__`` takes the real name, as the loader's
    indexing code writes it.
    """

    def __init__(self, prefix: str):
        super().__init__()
        self.prefix = prefix

    def __contains__(self, k):
        return dict.__contains__(self, self.prefix + k)

    def __getitem__(self, k):
        return dict.__getitem__(self, self.prefix + k)

    def get(self, k, default=None):
        return dict.get(self, self.prefix + k, default)

    def __iter__(self):
        n = len(self.prefix)
        return (k[n:] for k in dict.keys(self) if k.startswith(self.prefix))

    def keys(self):
        return list(iter(self))

    def items(self):
        n = len(self.prefix)
        return [(k[n:], v) for k, v in dict.items(self) if k.startswith(self.prefix)]

    def __len__(self):
        return sum(1 for _ in iter(self))


@contextlib.contextmanager
def _prefixed_checkpoint(prefix: str):
    """``SafetensorsCheckpoint`` instances created in this scope see ``<prefix>X`` as ``X``.

    The pipelined loader, the static-FP8 scale loader and the KV-scale loader all resolve names through
    ``_tensor_name_to_file`` and read them with ``_get_slice``; a prefix-aware index covers all three, including the
    index entries the pipelined loader adds as each file reaches the page cache. Keys outside the prefix
    (``vision_tower.*``, ``multi_modal_projector.*``) are hidden, so they are neither read nor reported as unexpected.
    """
    cls = SafetensorsCheckpoint
    orig_init = cls.__init__
    orig_slice = cls._get_slice

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._tensor_name_to_file = _PrefixedIndex(prefix)

    def _get_slice(self, name, *a, **kw):
        idx = self._tensor_name_to_file
        if isinstance(idx, _PrefixedIndex):
            file_with_tensor = dict.__getitem__(idx, prefix + name)
            return self._open_safetensor_files[file_with_tensor].get_slice(prefix + name)
        return orig_slice(self, name, *a, **kw)

    with _patched(cls, "__init__", __init__), _patched(cls, "_get_slice", _get_slice):
        yield
