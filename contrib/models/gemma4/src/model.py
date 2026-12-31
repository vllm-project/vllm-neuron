# SPDX-License-Identifier: Apache-2.0
"""
Gemma 4 31B text decoder in BF16 for vLLM Neuron.

Layers repeat five sliding-window layers and one global layer:
  - sliding: head_dim 256, 16 KV heads, 1024-token window, RoPE theta 1e4
  - global: head_dim 512, 4 KV heads, V = K (no v_proj in the checkpoint), partial RoPE
    (25% of the dims are rotated), RoPE theta 1e6

Gemma 4 E2B / E4B add KV sharing (the last layers attend over the K/V of an earlier layer of the same type), per-layer
input embeddings (PLE) and, on E2B, a double-width MLP on the KV-shared layers; see README.md in this folder.

Other features of the architecture:
  - QK normalization (RMSNorm) after the projection; V normalization (RMSNorm without scale)
  - layer_scalar per layer (learned multiplicative factor)
  - scaling = 1.0 (no 1/sqrt(head_dim) query scaling)
  - GeGLU activation (gelu_pytorch_tanh), scaled embeddings (times sqrt(hidden_size))
  - four norms per layer (input, post_attn, pre_ffn, post_ffn)
  - final_logit_softcapping = 30.0, tie_word_embeddings = True

Both head dims exceed the 128 limit of the plugin's NKI attention wrappers. Decode attention uses the kernels in
kernels/swa_decode.py, prefill attention nkilib attention_cte called directly (kernels/prefill_attention.py), with
PyTorch over the gathered paged blocks as the fallback. The KV cache is accessed through the kernels in kv_write.py, on one flat tensor
per shared buffer (see README.md in this folder for why).

Validated on one trn2.3xlarge with TP=4. Prefill uses sequence parallelism (all-gather before and
reduce-scatter after each block).
"""

import logging
import math
import os

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from nkilib.core.utils.common_types import ActFnType, NormType

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.sampler import Sampler

import vllm_neuron.nn as nxdi_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding

from . import global_dcp as GD
from .config import Gemma4Config
from .global_dcp import parse_dcp_flag, parse_konly_flag
from .kernels.decode_torch import grouped_decode_attention_torch
from .kv_write import gather_kv, write_kv, write_kv_rows
from .torch_ops import (  # noqa: F401  (re-exported names)
    Gemma4RMSNorm,
    Gemma4RotaryEmbedding,
    Gemma4VNorm,
    apply_rotary_pos_emb,
    _apply_rotary_emb as apply_rotary_emb,
    bf16_rounded_embed_scale,
    detect_text_prefix,
    fold_norm_offset,
    geglu_mlp_torch,
    gelu_tanh,
    is_float32_moe_param,
    is_offset_norm,
    manual_sdpa,
    mlp_kernel_fits,
    prefill_attention_torch,
    text_weight_mappings,
    VISION_PREFIXES,
)

logger = logging.getLogger(__name__)

# Head_dim 256 decode attention through an NKI kernel (src/kernels/swa_decode.py) instead of the PyTorch path.
# On by default (measured on trn2: same Hugging Face argmax agreement as the PyTorch path, lower TPOT on Gemma 4 31B
# and Gemma 3 12B); GEMMA4_D256_DECODE=0 keeps the PyTorch path. Gemma 4: the sliding-window layers (its global layers
# are head_dim 512). Gemma 3: every head_dim 256 layer, sliding (runner's trimmed window frame) and full attention (the
# full or context-bucketed table, no window). Steps the kernel cannot take (CPU without the NKI simulator, FP8 cache,
# large or speculative buckets) fall back to PyTorch per step. GEMMA4_D256_KERNEL picks the kernel ("gemma4":
# nkilib.models.gemma4 attention_tkg, the default; "vendored": src/kernels/nkilib_d256), GEMMA4_D256_PKV its
# partitioned K load.
_D256_DECODE = os.environ.get("GEMMA4_D256_DECODE", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Window passed to the decode kernel for a full-attention layer: larger than any context, so start = 0.
_NO_WINDOW = 1 << 24
# Gemma 3 only: with GEMMA4_D256_DECODE=1, also run the full-attention (head_dim 256) layers through the kernel.
_D256_GLOBAL = os.environ.get("GEMMA4_D256_GLOBAL", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Gemma 4 head_dim 512 full-attention (global) layers: decode attention through the same kernel module, with no window,
# the partitioned K load off and the LNC2 sharding from GEMMA4_D512_SHARD ("sprior", the default: the kernel's stock
# rule; "batch": batch-shard even folded batches). Off by default: on trn2 it lowered TPOT at long contexts (4k
# prompts, 4 sequences) but raised it at short ones when decode_context_length_buckets are used. Independent of
# GEMMA4_D256_DECODE.
_D512_DECODE = os.environ.get("GEMMA4_D512_DECODE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Decode tokens (B * S) per step above which the global layers stay on PyTorch: the kernel allocator's SBUF estimate at a
# 12288-token table is ~204 KB of 213 KB per partition at 16 (LNC1, simulator), so larger batches are not assumed to fit.
_D512_MAX_TOKENS = int(os.environ.get("GEMMA4_D512_MAX_TOKENS", "16"))
# Prefill attention through nkilib attention_cte (src/kernels/prefill_attention.py) for head_dim 256 and 512: native GQA,
# causal / sliding-window mask in the kernel, and on later chunks of a segmented prefill the earlier tokens as the
# kernel's prior (sliding layers: only the trailing window of blocks). "1" (default): every model (Gemma 4 31B, E2B / E4B,
# 26B-A4B; Gemma 3 1B / 4B / 12B / 27B; validated on trn2); "all": same as "1" (older spelling); "0": the PyTorch prefill.
# Approach by Armin Agha-Ebrahim (see README.md, Attribution).
_PREFILL_KERNEL = os.environ.get("GEMMA4_PREFILL_KERNEL", "1").strip().lower()
if _PREFILL_KERNEL in ("true", "yes", "on"):
    _PREFILL_KERNEL = "1"
if _PREFILL_KERNEL in ("false", "no", "off"):
    _PREFILL_KERNEL = "0"
if _PREFILL_KERNEL == "all":
    _PREFILL_KERNEL = "1"
if _PREFILL_KERNEL not in ("0", "1"):
    raise ValueError(f"GEMMA4_PREFILL_KERNEL={_PREFILL_KERNEL!r}: use 1 or 0")
# Sliding layers on a segmented chunk read only the trailing window of the prior (default on); 0 reads the whole table.
_PREFILL_SWA_WINDOW = os.environ.get("GEMMA4_PREFILL_SWA_WINDOW", "1").strip() != "0"
# Prefill QKV through NF.qkv_proj (matmul + pre-RoPE QK RMSNorm + RoPE fused; V-norm stays in torch) on the layers whose
# fused width fits the kernel, and prefill o_proj through NF.o_proj. See the README for the measured effect.
# GEMMA4_PREFILL_QKV: "auto" (default) = on at TP >= _PREFILL_QKV_MIN_TP (measured faster there, slower at TP4), "1" on,
# "0" off.
_PREFILL_QKV = os.environ.get("GEMMA4_PREFILL_QKV", "auto").strip().lower()
if _PREFILL_QKV not in ("0", "1", "auto"):
    raise ValueError(f"GEMMA4_PREFILL_QKV={_PREFILL_QKV!r}: use 0, 1 or auto")
_PREFILL_QKV_MIN_TP = 8
_PREFILL_OPROJ = os.environ.get("GEMMA4_PREFILL_OPROJ", "0").strip() == "1"
# Prefill MLP through the vendored nki-library 2.31 CTE MLP kernel (kernels/mlp_cte_231.py) instead of NF.mlp (2.34):
# "auto" (default): dense Gemma 4 layers whose per-rank intermediate width is at most _MLP_CTE231_MAX_I (TP >= 32 for
# the 31B); "1": every dense Gemma 4 layer the kernel takes in one call; "0": NF.mlp. See the README for the measurement.
_MLP_CTE231 = os.environ.get("GEMMA4_MLP_CTE231", "auto").strip().lower()
if _MLP_CTE231 not in ("0", "1", "auto"):
    raise ValueError(f"GEMMA4_MLP_CTE231={_MLP_CTE231!r}: use 0, 1 or auto")
_MLP_CTE231_MAX_I = 672
# KV-cache write / gather kernels (kv_write.py): at LNC=2 split the row tiles across the two cores instead of having both
# move every row. "auto" (default): on at TP >= 8 for every model (faster at TP 8 / 16 / 32), and at TP 4 for the dense
# Gemma 4 31B (TTFT -3 % at 4k-32k, greedy tokens unchanged; the other checkpoints were not measured at TP 4); "1" / "0".
_KV_LNC_SPLIT = os.environ.get("GEMMA4_KV_LNC_SPLIT", "auto").strip().lower()
if _KV_LNC_SPLIT not in ("0", "1", "auto"):
    raise ValueError(f"GEMMA4_KV_LNC_SPLIT={_KV_LNC_SPLIT!r}: use 0, 1 or auto")
_KV_LNC_SPLIT_MIN_TP = 8
_KV_LNC_SPLIT_MIN_TP_31B = 4


def kv_split_enabled(flag: str, world_size: int, dense_gemma4: bool) -> bool:
    """``GEMMA4_KV_LNC_SPLIT``: whether the KV write / gather kernels split row tiles across the two LNC=2 cores."""
    if flag != "auto":
        return flag == "1"
    min_tp = _KV_LNC_SPLIT_MIN_TP_31B if dense_gemma4 else _KV_LNC_SPLIT_MIN_TP
    return world_size >= min_tp


# Global-layer KV layout (global_dcp.py), Gemma 4 K=V global layers (31B, 26B-A4B) only:
# GEMMA4_GLOBAL_DCP: decode context parallelism over the ranks that hold the same global KV head. "auto" (default)
# D = replicas of a global KV head (TP / global KV heads: 31B TP8 -> 2, TP16 -> 4, TP32 -> 8; TP4 -> 1 = off), N = that
# D (must divide the replicas), "0" off. Measured on trn2 (README): more KV admitted and higher loaded throughput at TP8 / TP16.
# GEMMA4_KONLY_KV: "1" caches V only (the normalized projection) and derives K = rope(k_norm.weight * V) at read.
# Opt-in ("0" default): more KV again, but its decode read cost made it no faster than DCP alone on trn2.
_GLOBAL_DCP = parse_dcp_flag(os.environ.get("GEMMA4_GLOBAL_DCP", "auto"))
_KONLY_KV = parse_konly_flag(os.environ.get("GEMMA4_KONLY_KV", "0"))
# K-only decode: fold the k_norm weight into Q instead of building K (GEMMA4_KONLY_FOLD=0 builds K = rope(w * V)).
_KONLY_FOLD = os.environ.get("GEMMA4_KONLY_FOLD", "1").strip() != "0"
# Decode KV gather (PyTorch global / fallback paths): GEMMA4_GATHER_SPREAD=1 points the unallocated block-table entries
# at distinct pool blocks (global_dcp.gather_block_ids) instead of all at block 0. Same result (those rows are masked).
# Off by default until measured on trn2.
_GATHER_SPREAD = os.environ.get("GEMMA4_GATHER_SPREAD", "0").strip() == "1"
_DCP_GROUPS: dict = {}


def _global_dcp_group(dcp: int):
    """Process group of ``dcp`` consecutive TP ranks (the ranks that hold one global KV head), built once per D.

    Every rank builds its layers in the same order, so every rank reaches this call in the same order (the group
    creation is collective).
    """
    from vllm.distributed.parallel_state import get_world_group
    from vllm_neuron.parallel.neuron_parallel_state import init_model_parallel_group

    tp = get_tp_group()
    key = (tuple(tp.ranks), dcp)
    if key not in _DCP_GROUPS:
        world = get_world_group()
        tp_size = tp.world_size
        groups = [
            [base + c * dcp + r for r in range(dcp)]
            for base in range(0, world.world_size, tp_size)
            for c in range(tp_size // dcp)
        ]
        with torch.device("cpu"):
            _DCP_GROUPS[key] = init_model_parallel_group(
                groups, world.local_rank, "gloo", group_name="gemma4_global_dcp"
            )
    return _DCP_GROUPS[key]


# =============================================================================
# Sections 1-2: RMS normalization and rotary position embedding
# Defined in torch_ops.py (no vLLM imports, so the CPU tests run the same code):
#   Gemma4RMSNorm (Gemma 4: w * norm(x); Gemma 3: the same with the 1 + w offset folded into w at load and a
#   float32 multiply), Gemma4VNorm, Gemma4RotaryEmbedding (default, proportional/partial and linear-scaled).
# =============================================================================


# =============================================================================
# Section 3: Attention
# Heterogeneous: each layer has its own head_dim, KV heads, RoPE config.
# QK norm + V norm applied after projection.
# Scaling = 1.0 (no 1/sqrt(head_dim) applied in attention).
# =============================================================================


class Gemma4Attention(nn.Module):
    """Multi-head attention with per-layer heterogeneous dimensions.

    Key features:
      - head_dim varies per layer (256 for SWA, 512 for global)
      - KV head count varies per layer (16 for SWA, 4 for global)
      - QK normalization via RMSNorm after projection
      - V normalization (RMSNorm without learnable scale)
      - Partial RoPE for global layers (factor=0.25)
      - scaling=1.0 (passed to attention kernels)
    """

    def __init__(self, config: Gemma4Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads

        # Per-layer dimensions (config.LayerGeometry)
        geo = config.layer_geometry(layer_idx)
        self.is_gemma3 = config.is_gemma3
        self.head_dim = geo.head_dim
        self.num_key_value_heads = geo.num_kv_heads
        self.is_global = config.is_global_layer(layer_idx)
        self.k_eq_v = geo.k_eq_v
        self.layer_type = geo.layer_type

        # KV sharing (Gemma 4 E2B / E4B): a shared layer projects Q only and attends over the K/V of
        # ``kv_source_layer`` (same layer type, so same geometry). It has no cache of its own: bind_kv_cache gives it
        # the source's buffer, and every attention-metadata lookup uses the source's name (the runner builds
        # metadata only for layers in get_kv_spec). The source publishes its post-norm, post-RoPE K/V and its
        # cache-write token in the per-forward ``shared_kv`` dict (see Gemma4Model.forward).
        self.kv_shared = geo.kv_shared
        self.kv_source_layer = geo.kv_source_layer
        self.stores_shared_kv = config.stores_shared_kv(layer_idx)
        self.attn_layer_name = f"layers.{self.kv_source_layer}.self_attn"

        # Gemma 4 uses scaling = 1.0 (no 1/sqrt(head_dim) factor on the query); Gemma 3 uses
        # query_pre_attn_scalar ** -0.5.
        self.scaling = geo.scaling

        # TP group setup
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        # Dense Gemma 4 (31B): not Gemma 3, no MoE block, no KV sharing (the measured TP 4 configuration).
        dense_gemma4 = not (
            self.is_gemma3
            or config.enable_moe_block
            or (config.num_kv_shared_layers or 0)
        )
        self.kv_split = kv_split_enabled(_KV_LNC_SPLIT, self.world_size, dense_gemma4)

        # Head sharding
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # Global-layer KV layout (global_dcp.py): DCP over the D ranks that hold this layer's KV head, and/or a
        # K-only cache (K=V layers). Gemma 4 global layers with one KV head per rank, V-norm and no KV sharing.
        eligible = (
            self.is_global
            and not self.is_gemma3
            and not geo.kv_shared
            and not (config.num_kv_shared_layers or 0)
            and self.num_key_value_heads_per_rank == 1
            and geo.v_norm
            and self.k_eq_v
            # 26B-A4B (MoE, 2 global KV heads): not validated on hardware yet; GEMMA4_GLOBAL_DCP_MOE=1 opts in.
            and (
                not config.enable_moe_block
                or os.environ.get("GEMMA4_GLOBAL_DCP_MOE", "0").strip() == "1"
            )
        )
        self.dcp, self.konly = GD.resolve_layout(
            _GLOBAL_DCP,
            _KONLY_KV,
            eligible=eligible,
            k_eq_v=self.k_eq_v,
            num_kv_replicas=self.num_kv_replicas,
        )
        self.global_layout = self.dcp > 1 or self.konly
        # Exchange group for the DCP collectives: GEMMA4_GLOBAL_DCP_GROUP "dcp" (default) = a group of the D
        # consecutive ranks; "tp" = the TP group (same math, TP / D times the bytes; no extra process group).
        self._dcp_via_tp = (
            os.environ.get("GEMMA4_GLOBAL_DCP_GROUP", "dcp").strip().lower() == "tp"
        )
        self.dcp_comm = None
        if self.dcp > 1:
            self.dcp_comm = (
                self.tp_group if self._dcp_via_tp else _global_dcp_group(self.dcp)
            )
        if self.global_layout and not getattr(Gemma4Attention, "_logged_dcp", False):
            Gemma4Attention._logged_dcp = True
            logger.info(
                "Gemma 4 global layers: decode context parallelism D=%d (%s group), K-only cache %s",
                self.dcp,
                "TP" if self._dcp_via_tp else "DCP",
                self.konly,
            )
        self.kv_block_tokens = (
            None  # tokens per page of this layer's KV group (global layout)
        )
        self.kv_rows_per_page = None  # rows this rank stores per page (global layout)

        # QKV weight shapes for TP
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        if self.kv_shared:
            # Q only: the checkpoint's k_proj / v_proj / k_norm of a shared layer are unused (as in transformers).
            self.q_proj_weight = nn.Parameter(
                torch.empty(self.hidden_size, q_size, dtype=self.dtype)
            )
        else:
            self.qkv_proj_weight = nn.Parameter(
                torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
            )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # QK norms (with learnable weight). Gemma 3 keeps them in float32 (1 + w folded in at load).
        norm_dtype = torch.float32 if config.norm_offset else self.dtype
        self.q_norm = Gemma4RMSNorm(
            self.head_dim,
            config.rms_norm_eps,
            norm_dtype,
            fp32_scale=config.norm_offset,
        )
        self.k_norm = (
            None
            if self.kv_shared
            else Gemma4RMSNorm(
                self.head_dim,
                config.rms_norm_eps,
                norm_dtype,
                fp32_scale=config.norm_offset,
            )
        )

        # V norm (without learnable weight); Gemma 3 has none
        self.v_norm = (
            Gemma4VNorm(self.head_dim, config.rms_norm_eps)
            if geo.v_norm and not self.kv_shared
            else None
        )

        # Sliding window: only for SWA layers, global layers use full context
        self.sliding_window = geo.sliding_window

        # Optional NKI decode attention (attention only; Q/K/V, norms, RoPE and the cache write stay as below).
        # Gemma 4: the head_dim 256 sliding-window layers. Gemma 3: every head_dim 256 layer, full-attention ones
        # included (no window; GEMMA4_D256_GLOBAL=0 keeps those on PyTorch).
        self.use_swa_decode_kernel = (
            _D256_DECODE
            and self.head_dim == 256
            and (self.sliding_window is not None or (self.is_gemma3 and _D256_GLOBAL))
        )
        self.use_global_decode_kernel = (
            _D512_DECODE
            and self.is_global
            and self.head_dim == 512
            and self.sliding_window is None
            and not self.global_layout  # the kernel reads a full, pre-rotated K cache
        )
        # GEMMA4_SWA_KT: DMA-transpose K load in the sliding-window decode kernel (sliding layers only; the cache
        # layout is unchanged).
        self._swa_kt = "0"
        if self.use_swa_decode_kernel and self.sliding_window is not None:
            from .kernels.swa_decode import env_swa_kt

            self._swa_kt = env_swa_kt()
        if self.use_global_decode_kernel:
            from .kernels.swa_decode import HAS_GEMMA4_KERNEL, env_global_shard

            self._global_shard = (
                env_global_shard()
            )  # validate the env value at build time
            if not HAS_GEMMA4_KERNEL:  # needs nkilib.models.gemma4 (nkilib >= 2.34)
                self.use_global_decode_kernel = False
                logger.warning(
                    "GEMMA4_D512_DECODE=1 ignored: nkilib.models.gemma4 attention_tkg not installed"
                )
            elif not getattr(Gemma4Attention, "_logged_d512", False):
                Gemma4Attention._logged_d512 = True
                logger.info(
                    "Gemma 4: head_dim 512 global decode attention uses the NKI kernel (shard=%s)",
                    self._global_shard,
                )
        # Optional NKI prefill attention (attention_cte, head_dim 128 / 256 / 512): GEMMA4_PREFILL_KERNEL.
        from .kernels.prefill_attention import prefill_kernel_supported

        # Default ("1"): every supported layer of every model (head_dim 128 / 256 / 512; validated on trn2 for 31B, E2B,
        # E4B, 26B-A4B and Gemma 3 1B / 4B / 12B / 27B). A KV-shared layer runs it on the source layer's K/V (and, on a
        # later chunk, the source's cache).
        self.use_prefill_kernel = _PREFILL_KERNEL == "1" and prefill_kernel_supported(
            self.head_dim,
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            None,
        )
        # Fused QKV (NF.qkv_proj) and NKI o_proj on prefill (GEMMA4_PREFILL_QKV / GEMMA4_PREFILL_OPROJ): Gemma 4
        # layers that project their own K/V, where the fused width fits qkv_cte ((q + 2 kv) * d <= 4096). Measured on
        # the dense 31B only, so the other checkpoints keep the PyTorch projections.
        validated = not (
            self.is_gemma3
            or config.enable_moe_block
            or (config.num_kv_shared_layers or 0)
        )
        fused_dim = self.q_size + 2 * self.kv_size
        self.use_fused_qkv = (
            (
                _PREFILL_QKV == "1"
                or (_PREFILL_QKV == "auto" and self.world_size >= _PREFILL_QKV_MIN_TP)
            )
            and validated
            and not self.kv_shared
            and fused_dim <= 4096
            and 512 % self.head_dim == 0
        )
        self.use_oproj_kernel = _PREFILL_OPROJ and validated
        if layer_idx == 0 and _PREFILL_KERNEL != "0":
            from .kernels.prefill_attention import resolved_switches

            logger.info(
                "Gemma: prefill attention uses nkilib attention_cte where it applies (GEMMA4_PREFILL_KERNEL=%s, "
                "sliding-window prior trimmed: %s); trace-time switches (not in the compile-cache key): %s",
                _PREFILL_KERNEL,
                _PREFILL_SWA_WINDOW,
                resolved_switches(),
            )

        if self.use_swa_decode_kernel and layer_idx == 0:
            from .kernels.swa_decode import env_kernel_choice

            if self.is_gemma3:
                logger.info(
                    "Gemma 3: head_dim 256 decode attention uses the NKI kernel (%s) on the sliding-window layers%s",
                    env_kernel_choice(),
                    " and the full-attention layers" if _D256_GLOBAL else "",
                )
            else:
                logger.info(
                    "Gemma 4: sliding-window decode attention uses the NKI kernel (%s, GEMMA4_SWA_KT=%s); "
                    "GEMMA4_D256_DECODE=0 selects the PyTorch path",
                    env_kernel_choice(),
                    self._swa_kt,
                )
        elif not _D256_DECODE and layer_idx == 0:
            logger.info(
                "GEMMA4_D256_DECODE=0: head_dim 256 decode attention runs on the PyTorch path"
            )

        # Per-layer RoPE (Gemma 3 full-attention layers: linear scaling)
        self.rotary_emb = Gemma4RotaryEmbedding(
            self.head_dim,
            geo.rope_theta,
            geo.partial_rotary_factor,
            geo.rope_linear_factor,
        )

        # KV caches bound externally
        # Bound by Gemma4ForCausalLM.bind_kv_cache: one flat tensor per shared KV buffer.
        self.kv_flat = None
        self.kv_dims = None  # (n_blocks, heads, block_size, head_dim) of this layer
        self.cache_dtype = None
        self.cache_num_blocks = None

        # FP8 KV cache quantization scales (set during weight loading if enabled)
        self.register_buffer("k_scale", None, persistent=False)
        self.register_buffer("v_scale", None, persistent=False)
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        if self.kv_shared:
            set_weight_loader(
                self.q_proj_weight,
                sharding_weight_loader(
                    shard_dim=1,
                    shard_size=self.q_size,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
            )
        else:
            set_weight_loader(
                self.qkv_proj_weight,
                fused_qkv_weight_loader(
                    q_size=self.q_size,
                    kv_size=self.kv_size,
                    shard_dim=1,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                    num_kv_replicas=self.num_kv_replicas,
                ),
            )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=(self.num_attention_heads * self.head_dim)
                // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _apply_qk_norm(self, q, k):
        """Apply per-head QK normalization.

        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        QK-norm weights are stored in f32 to force the Neuron compiler
        to keep the computation in f32 (prevents bf16 precision loss).
        """
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q, k

    def _apply_partial_rotary(self, q, k, cos, sin):
        """Apply rotary embedding (proportional RoPE).

        For both SWA and global layers, cos/sin now span the full head_dim.
        For global layers with partial_rotary_factor < 1.0, non-rotary
        positions in cos/sin are 1/0 respectively, so those dimensions
        pass through unchanged when rotate_half is applied to the full vector.
        """
        return apply_rotary_pos_emb(q, k, cos, sin)

    def _manual_sdpa(self, q, k, v, attn_mask):
        """Attention in float32 with PyTorch matmuls (``torch_ops.manual_sdpa``).

        The plugin's NKI attention kernels accept head_dim up to 128 (MAX_HEAD_DIM in
        functional/attention/attention_cte.py); this model uses 256 and 512.

        q, k, v: [Nh, T, Dh] (k and v already expanded for GQA)
        attn_mask: [T, T] with -inf for masked positions, 0 for valid
        Returns: [Nh, T, Dh]
        """
        return manual_sdpa(q, k, v, attn_mask, self.scaling)

    def _project_qkv(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, prefill=False
    ):
        """Q, K, V ``[heads, T, Dh]`` after QK norm, V norm and RoPE. K and V are None on a KV-shared layer."""
        tokens = hidden_states.shape[0]
        if prefill and self.use_fused_qkv and can_run_kernel(hidden_states):
            return self._project_qkv_fused(hidden_states, positions)
        if self.kv_shared:
            q = torch.matmul(hidden_states, self.q_proj_weight)
            k = v = None
        else:
            qkv = torch.matmul(hidden_states, self.qkv_proj_weight)
            q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
            k = k.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            v = v.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            k = self.k_norm(k)
            # V Normalization (operates on dim=-1, works directly on 3D); not in Gemma 3
            if self.v_norm is not None:
                v = self.v_norm(v)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        q = self.q_norm(q)
        # RoPE (per-layer, possibly partial). A shared layer uses its own RoPE, which equals the source's (same
        # layer type); K arrives already rotated.
        cos, sin = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        if k is None:
            q = apply_rotary_emb(q, cos.unsqueeze(0), sin.unsqueeze(0))
        else:
            q, k = self._apply_partial_rotary(q, k, cos, sin)
        return q, k, v

    def _project_qkv_fused(self, hidden_states, positions):
        """Prefill QKV through ``NF.qkv_proj`` (nkilib qkv_cte): matmul, pre-RoPE RMS QK-norm and RoPE in one kernel.

        The kernel norms and rotates Q and K only; the scale-free V-norm stays in torch. Partial RoPE (global layers)
        needs nothing special: cos / sin already span head_dim with cos 1 / sin 0 on the unrotated dims. Eligible only
        where the fused width fits the kernel (``(q + 2 kv) * d <= 4096``: the sliding layers at TP4, every layer at
        TP >= 8); ``NF.qkv_proj`` falls back to its torch path otherwise.
        """
        tokens = hidden_states.shape[0]
        cos, sin = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.reshape(1, self.head_dim),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.reshape(1, self.head_dim),
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.reshape(tokens, self.num_attention_heads_per_rank, self.head_dim)
        k = k.reshape(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.reshape(tokens, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.transpose(0, 1)
        if self.v_norm is not None:
            v = self.v_norm(v)
        return q.transpose(0, 1), k.transpose(0, 1), v

    def _publish_shared_kv(self, shared_kv, k, v, token):
        """Source layer: hand this step's K/V and the cache-write token to the KV-shared layers of its type."""
        if self.stores_shared_kv and shared_kv is not None:
            shared_kv[self.layer_type] = (k, v, token)

    def _source_kv(self, shared_kv):
        """KV-shared layer: the source layer's ``(k, v, token)`` of this step."""
        if shared_kv is None or self.layer_type not in shared_kv:
            raise RuntimeError(
                f"layer {self.layer_idx} shares the KV of layer {self.kv_source_layer}, which has not run in this "
                "forward"
            )
        return shared_kv[self.layer_type]

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: object | None = None,
        shared_kv: dict | None = None,
    ):
        layer_name = self.attn_layer_name
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                shared_kv=shared_kv,
            )
        else:
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

            return self.forward_prefill(
                hidden_states,
                positions,
                position_embeddings,
                attn_metadata,
                shared_kv=shared_kv,
            )

    # -- Prefill path --

    def _kv_views(self):
        """K and V ``[blocks, heads, block_size, head_dim]`` views derived from the flat cache (read-only use)."""
        n, h, bs, d = self.kv_dims
        half = n * h * bs * d
        return (
            self.kv_flat[:half].view(n, h, bs, d),
            self.kv_flat[half:].view(n, h, bs, d),
        )

    def _cache_rows(self, k, v):
        """K/V ``[heads, T, Dh]`` -> rows in the cache dtype (FP8 cache: fp8(clamp(tensor * scale)))."""
        if self.cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.cache_dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.cache_dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.cache_dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.cache_dtype)
        return k_flat, v_flat

    def _write_prefill_kv(self, k, v, meta, block_size):
        """Step 5 of prefill: write this chunk's K/V into the paged cache."""
        if self.global_layout:
            return self._write_global_rows(k, v, meta["slot_mapping"])
        block_indices, position_indices = paged_slot_indices(
            meta["slot_mapping"], block_size, self.cache_num_blocks
        )
        k_flat, v_flat = self._cache_rows(k, v)
        return write_kv(
            self.kv_flat,
            k_flat,
            v_flat,
            block_indices,
            position_indices,
            self.num_key_value_heads_per_rank,
            self.kv_dims,
            split=self.kv_split,
        )

    # -- Global-layer KV layout (DCP / K-only; global_dcp.py) --

    def _dcp_rank(self):
        """This rank's index in its DCP group as a ``[1]`` int64 tensor (SPMD: from the stamped TP rank tensor)."""
        r = getattr(self.tp_group, "rank_in_group_tensor", None)
        if r is None:
            r = torch.tensor([self.rank], dtype=torch.int32)
        return torch.remainder(r.reshape(-1)[:1].to(torch.int64), self.dcp)

    def _dcp_group_index(self):
        """``[1]`` int64: which DCP group of the TP group this rank is in (TP-group exchange only)."""
        r = getattr(self.tp_group, "rank_in_group_tensor", None)
        if r is None:
            r = torch.tensor([self.rank], dtype=torch.int32)
        return torch.div(
            r.reshape(-1)[:1].to(torch.int64), self.dcp, rounding_mode="floor"
        )

    def _dcp_all_gather(self, x):
        """``[D * n, ...]``: ``x`` (``[n, ...]``) of every rank of this rank's DCP group, rank-major."""
        if self.dcp == 1:
            return x
        if not self._dcp_via_tp:
            return self.dcp_comm.all_gather(x.contiguous(), dim=0)
        n = x.shape[0]
        full = self.tp_group.all_gather(x.contiguous(), dim=0)  # [TP * n, ...]
        idx = self._dcp_group_index() * (self.dcp * n) + torch.arange(
            self.dcp * n, dtype=torch.int64, device=x.device
        )
        return torch.index_select(full, 0, idx)

    def _dcp_reduce_scatter(self, x):
        """``x`` ``[D * n, ...]`` summed over the DCP group; this rank keeps its ``n`` rows."""
        if self.dcp == 1:
            return x
        if not self._dcp_via_tp:
            return self.dcp_comm.reduce_scatter(x.contiguous(), dim=0)
        rows = x.shape[0]
        full = torch.zeros(
            (self.world_size // self.dcp * rows,) + tuple(x.shape[1:]),
            dtype=x.dtype,
            device=x.device,
        )
        idx = self._dcp_group_index() * rows + torch.arange(
            rows, dtype=torch.int64, device=x.device
        )
        full = torch.index_copy(full, 0, idx, x)
        return self.tp_group.reduce_scatter(full, dim=0)

    def _write_global_rows(self, k, v, slot_mapping):
        """Write the rows of this step's tokens that this rank owns (K-only: the V rows only); return the token."""
        n_blocks, _, rows_per_plane, d = self.kv_dims
        rows = GD.write_row_index(
            slot_mapping,
            self.kv_block_tokens,
            self.kv_rows_per_page,
            self._dcp_rank(),
            n_blocks,
            self.konly,
        )
        dt = self.cache_dtype
        if self.konly:
            values = v.reshape(-1, d).to(dt)
        else:
            rows = torch.cat([rows, rows + n_blocks * rows_per_plane])
            values = torch.cat([k.reshape(-1, d).to(dt), v.reshape(-1, d).to(dt)])
        return write_kv_rows(self.kv_flat, rows, values, d, split=self.kv_split)

    def _global_local_rows(self, block_ids, token):
        """This rank's cached rows of the pages ``block_ids`` (``[n]``): ``(k, v)``, each ``[n * rpp, d]``.

        K-only: ``k`` is the cached normalized projection (K is derived by the caller), ``k is v``.
        """
        k_blocks, v_blocks = gather_kv(
            self.kv_flat, block_ids, self.kv_dims, after=token, split=self.kv_split
        )
        k_rows, v_rows = GD.pages_to_rows(k_blocks, v_blocks, self.konly)
        d = self.head_dim
        return k_rows.reshape(-1, d), v_rows.reshape(-1, d)

    def _derive_k(self, x, positions):
        """K-only: K = rope(k_norm.weight * x) for cached rows ``x`` ``[..., P, d]`` at ``positions`` ``[P]``."""
        rope = self.rotary_emb
        cos, sin = GD.rope_cos_sin(
            positions,
            rope.rope_theta,
            rope.head_dim,
            rope.rope_angles,
            rope.linear_factor,
            x.dtype,
        )
        return GD.derive_k(x, self.k_norm.weight, cos, sin, rope.rope_angles)

    def _global_prefill_prior(self, block_row, cached_seq_len, token):
        """Segmented prefill prior of a global-layout layer: ``(k_prior, v_prior, used)``, ``[1, P, d]`` each.

        Gathers this rank's rows of the whole table, all-gathers them over the DCP group and puts them back in sequence
        order (K-only: then derives K). ``used`` masks everything at or after ``cached_seq_len``.
        """
        from .kernels.prefill_attention import prior_block_ids

        ids, used = prior_block_ids(
            block_row, cached_seq_len, self.kv_block_tokens, None
        )
        k_loc, v_loc = self._global_local_rows(ids, token)
        n_cols = ids.shape[0]
        rpp = self.kv_rows_per_page
        if self.konly:
            x = GD.interleave_prior(self._dcp_all_gather(k_loc), self.dcp, n_cols, rpp)
            pos = torch.arange(x.shape[0], dtype=torch.int64, device=x.device)
            k_prior, v_prior = self._derive_k(x, pos), x
        else:
            both = self._dcp_all_gather(torch.cat([k_loc, v_loc], dim=-1))
            both = GD.interleave_prior(both, self.dcp, n_cols, rpp)
            k_prior, v_prior = both[:, : self.head_dim], both[:, self.head_dim :]
        return k_prior.unsqueeze(0), v_prior.unsqueeze(0), used

    def _global_decode_attention(self, q, positions, block_table, token, B, S_decode):
        """Decode attention of a global-layout layer; returns ``[B * S_decode, Nh * d]`` like the PyTorch path.

        Q of every rank of the DCP group attends over this rank's rows; the exact LSE merge and a reduce-scatter give
        each rank the output of its own heads.
        """
        nb = block_table.shape[1]
        rpp = self.kv_rows_per_page
        ids = GD.gather_block_ids(block_table, self.kv_dims[0], _GATHER_SPREAD)
        k_loc, v_loc = self._global_local_rows(ids, token)
        L = nb * rpp
        k_loc = k_loc.view(B, L, self.head_dim)
        v_loc = v_loc.view(B, L, self.head_dim)
        lpos = GD.local_positions(
            nb, self.kv_block_tokens, rpp, self._dcp_rank(), device=q.device
        )
        keep = lpos.view(1, 1, L) <= positions.view(B, S_decode, 1).to(torch.int64)
        q_all = self._dcp_all_gather(q)  # [D * Nh, T, d]
        if self.konly and _KONLY_FOLD:
            # K never materialized: k_norm.weight folded into Q on the NoPE dims, only the RoPE dims of K built.
            rope = self.rotary_emb
            cos, sin = GD.rope_cos_sin(
                lpos,
                rope.rope_theta,
                rope.head_dim,
                rope.rope_angles,
                rope.linear_factor,
                k_loc.dtype,
            )
            out, lse = GD.partial_attention_konly(
                q_all,
                k_loc,
                self.k_norm.weight,
                cos,
                sin,
                rope.rope_angles,
                keep,
                self.scaling,
            )
        else:
            if self.konly:
                k_loc = self._derive_k(k_loc, lpos)
            out, lse = GD.partial_attention(q_all, k_loc, v_loc, keep, self.scaling)
        if self.dcp > 1:
            lse_all = self._dcp_all_gather(lse.unsqueeze(0))  # [D, D * Nh, T]
            out = out * GD.merge_scale(lse, lse_all).unsqueeze(-1)
            out = self._dcp_reduce_scatter(out)  # [Nh, T, d]
        out = out.to(q.dtype)
        T = B * S_decode
        return out.transpose(0, 1).reshape(
            T, self.num_attention_heads_per_rank * self.head_dim
        )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: object | None = None,
        shared_kv: dict | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Steps 1-4: QKV projection, QK norm, V norm, RoPE (Q only on a KV-shared layer)
        q, k, v = self._project_qkv(hidden_states, positions, prefill=True)

        layer_name = self.attn_layer_name
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        if self.kv_shared:
            # This chunk's K/V from the source layer. The segmented path reads the source's cache, which the source
            # wrote earlier in this graph: the read is of the same flat tensor after that in-place write, the same
            # ordering the source's own segmented read relies on.
            k, v, token = self._source_kv(shared_kv)
        else:
            token = self._write_prefill_kv(k, v, attn_metadata[layer_name], block_size)
            self._publish_shared_kv(shared_kv, k, v, token)

        # Step 6: Attention
        # Segmented (chunked) prefill: gate on the INT kv_segment_size ONLY
        # (compile-time constant per NEFF bucket). cached_seq_len is a TENSOR and
        # must NOT appear in the Python branch (Dynamo data-dependent branching,
        # which is what blocked chunked prefill >16K).
        # Packed prefill (plugins with VLLM_NEURON_MAX_PREFILLS_PER_BATCH > 1): several whole prompts back to back in one
        # step, with per-token [start, end) bounds of each token's prompt. Other plugins pass no bounds, so the graph
        # does not change. A packed step is always a single-shot prefill (kv_segment_size 0).
        meta = attn_metadata[layer_name]
        bound_min = meta.get("packed_bound_min")
        bound_max = meta.get("packed_bound_max") if bound_min is not None else None
        if self._prefill_kernel_ok(q, block_table, kv_segment_size):
            # NKI attention_cte (head_dim 256 / 512): this chunk's K/V as the active part; on a segmented chunk the
            # earlier tokens, gathered from the cache after this step's write, as the kernel's prior.
            attn_output = self._prefill_kernel(
                q,
                k,
                v,
                block_table,
                block_size,
                cached_seq_len,
                kv_segment_size,
                token,
                bound_min=None if kv_segment_size else bound_min,
                bound_max=None if kv_segment_size else bound_max,
            )
        elif kv_segment_size and self.global_layout:
            if block_table.shape[0] != 1:
                raise NotImplementedError(
                    "global DCP / K-only: segmented prefill of more than one request per step"
                )
            k_prior, v_prior, used = self._global_prefill_prior(
                block_table[0], cached_seq_len, token
            )
            attn_output = GD.prefill_attention_prior_torch(
                q,
                k,
                v,
                k_prior,
                v_prior,
                used,
                self.num_key_value_groups,
                self.scaling,
            )
        elif kv_segment_size:
            # NF.segmented_attention routes head_dim > 128 to its trace-safe static-shape PyTorch path (GQA + sliding
            # window + causal over the full padded block table).
            k_cache_r, v_cache_r = self._kv_views()
            attn_output = NF.segmented_attention(
                q,
                k_cache=k_cache_r,
                v_cache=v_cache_r,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=False,
                sliding_window=self.sliding_window,
                sink=None,
            )
        else:
            # Full prefill: expand KV for GQA + torch SDPA (head_dim 256/512 exceeds the NKI flash-attention limit
            # of 128), causal or sliding-window causal mask (torch_ops.prefill_attention_torch). Packed prefill adds the
            # per-token segment bounds, so the mask is block-diagonal.
            attn_output = prefill_attention_torch(
                q,
                k,
                v,
                self.num_key_value_groups,
                self.scaling,
                self.sliding_window,
                self.dtype,
                bound_min=bound_min,
                bound_max=bound_max,
            )
        # attn_output: [Nh, T, Dh]

        # Reshape to [T, H] for output projection
        attn_output = (
            attn_output.transpose(0, 1)
            .contiguous()
            .view(tokens, self.num_attention_heads_per_rank * self.head_dim)
        )

        # Step 7: Output Projection
        if self.use_oproj_kernel and can_run_kernel(attn_output):
            # NF.o_proj (nkilib output_projection_cte): [1, T, Nh * Dh] is folded to 128-wide heads in the wrapper;
            # the wrapper keeps its torch path where the folded head count exceeds the kernel's (global layers at TP4).
            attn_output = NF.o_proj(
                attn_output.unsqueeze(0), self.o_proj_weight
            ).squeeze(0)
        else:
            attn_output = torch.matmul(attn_output, self.o_proj_weight)

        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output

    def _prefill_kernel_ok(self, q, block_table, kv_segment_size) -> bool:
        """Static choice of the attention_cte prefill path (``GEMMA4_PREFILL_KERNEL``); False keeps PyTorch."""
        if not self.use_prefill_kernel or not can_run_kernel(q):
            return False
        if kv_segment_size and self.cache_dtype not in (None, torch.bfloat16):
            return False  # FP8 cache: the prior would need dequantizing; keep the PyTorch path
        # The kernel takes one prior length: one request per prefill step (the vLLM-Neuron scheduler default).
        return not kv_segment_size or block_table.shape[0] == 1

    def _global_prefill_segmented(
        self, q, block_table, block_size, cached_seq_len, token, lnc
    ):
        """Full-attention segmented chunk through ``attention_segmented_cte`` (``GEMMA4_PREFILL_GLOBAL_SEG``), or None.

        The whole block-table row is gathered (after this step's write, so it holds the chunk's own rows too) and handed
        to the kernel as one contiguous sequence; the kernel computes over the cached tokens only (runtime trip count),
        where ``attention_cte`` would compute over the whole static table width.
        """
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.prefill_attention import (
            attention_segmented_cte_kernel,
            global_segmented_supported,
            prefill_attention_segmented,
            prior_block_ids,
        )

        tokens = q.shape[1]
        bt = self.kv_block_tokens if self.global_layout else block_size
        width = block_table.shape[1] * bt
        if not global_segmented_supported(self.head_dim, tokens, width):
            return None
        if self.global_layout:
            k_all, v_all, used = self._global_prefill_prior(
                block_table[0], cached_seq_len, token
            )
        else:
            ids, used = prior_block_ids(
                block_table[0], cached_seq_len, block_size, None
            )
            k_blocks, v_blocks = gather_kv(
                self.kv_flat, ids, self.kv_dims, after=token, split=self.kv_split
            )
            nkh = self.num_key_value_heads_per_rank
            k_all = k_blocks.permute(1, 0, 2, 3).reshape(nkh, width, self.head_dim)
            v_all = v_blocks.permute(1, 0, 2, 3).reshape(nkh, width, self.head_dim)
        return prefill_attention_segmented(
            wrap_nki(attention_segmented_cte_kernel)[lnc],
            q.contiguous(),
            k_all.contiguous(),
            v_all.contiguous(),
            used,
            self.scaling,
            lnc=lnc,
        )

    def _prefill_kernel(
        self,
        q,
        k,
        v,
        block_table,
        block_size,
        cached_seq_len,
        kv_segment_size,
        token,
        bound_min=None,
        bound_max=None,
    ):
        """Prefill attention through nkilib attention_cte (``kernels/prefill_attention.py``); returns ``[Nh, T, Dh]``.

        Segmented chunk: the prior is gathered from the flat cache with ``gather_kv`` after ``token`` (this step's
        write, or the source layer's on a KV-shared layer). Sliding layers gather only the trailing window
        (``prior_block_ids``), full-attention layers the whole block table; ``prior_used_len`` masks the rest. The
        gathered prior includes this chunk's own rows (written above); they sit at or after ``prior_used_len`` and
        are masked, the chunk itself is the kernel's active K/V.

        Packed prefill: ``bound_min`` / ``bound_max`` (int ``[T]``) go to the kernel's sequence-packing inputs, so each
        token attends only its own prompt (on top of the causal and sliding-window masks).
        """
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.prefill_attention import (
            prefill_attention,
            prefill_kernel_for,
            prior_block_ids,
        )

        lnc = 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()
        k_prior = v_prior = used = None
        if kv_segment_size and self.sliding_window is None:
            seg = self._global_prefill_segmented(
                q, block_table, block_size, cached_seq_len, token, lnc
            )
            if seg is not None:
                return seg
        if kv_segment_size and self.global_layout:
            k_prior, v_prior, used = self._global_prefill_prior(
                block_table[0], cached_seq_len, token
            )
        elif kv_segment_size:
            window = self.sliding_window if _PREFILL_SWA_WINDOW else None
            ids, used = prior_block_ids(
                block_table[0], cached_seq_len, block_size, window
            )
            k_blocks, v_blocks = gather_kv(
                self.kv_flat, ids, self.kv_dims, after=token, split=self.kv_split
            )
            nkh = self.num_key_value_heads_per_rank
            span = ids.shape[0] * block_size
            # [n, heads, block, d] -> [heads, n * block, d]
            k_prior = k_blocks.permute(1, 0, 2, 3).reshape(nkh, span, self.head_dim)
            v_prior = v_blocks.permute(1, 0, 2, 3).reshape(nkh, span, self.head_dim)
        return prefill_attention(
            wrap_nki(prefill_kernel_for(self.sliding_window))[lnc],
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            self.scaling,
            self.sliding_window,
            k_prior,
            v_prior,
            used,
            bound_min=bound_min,
            bound_max=bound_max,
        )

    # -- Decode path --

    def _grouped_decode_attention(
        self, q, k, v, positions, swa_kv_pos_offset, B, S_decode, S_ctx
    ):
        """PyTorch decode attention (fp32, no GQA expansion); see ``kernels/decode_torch.py``.

        q: [Nh, B*S_decode, Dh]; k, v: [B, Nkv, S_ctx, Dh]. Returns [B*S_decode, Nh*Dh].
        """
        return grouped_decode_attention_torch(
            q,
            k,
            v,
            positions,
            swa_kv_pos_offset,
            B,
            S_decode,
            S_ctx,
            self.num_key_value_heads_per_rank,
            self.num_key_value_groups,
            self.scaling,
            self.sliding_window,
        )

    def _swa_decode_kernel_ok(self, q, tokens, S_decode, block_table):
        if not (
            self.use_swa_decode_kernel or self.use_global_decode_kernel
        ) or not can_run_kernel(q):
            return False
        if self.use_global_decode_kernel and tokens > _D512_MAX_TOKENS:
            return False
        from .kernels.swa_decode import swa_decode_eligible, swa_decode_kernel_fits

        if not swa_decode_eligible(
            tokens,
            S_decode,
            self.cache_dtype,
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.head_dim,
        ):
            return False
        # Static guard: every K/V gather of this bucket must stay within the 64 KiB DGE element limit, else
        # neuronx-cc fails (NCC_IBVF083). Refused configs log once and take the PyTorch path.
        lnc = 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()
        if self.use_global_decode_kernel:
            return swa_decode_kernel_fits(
                self.num_attention_heads_per_rank,
                tokens,
                tuple(block_table.shape),
                self.kv_dims,
                lnc,
                kernel="gemma4",
                pkv="0",
                shard=self._global_shard,
            )
        return swa_decode_kernel_fits(
            self.num_attention_heads_per_rank,
            tokens,
            tuple(block_table.shape),
            self.kv_dims,
            lnc,
            kt=self._swa_kt,
        )

    def _swa_decode_kernel(
        self, q, k, v, block_table, positions, swa_kv_pos_offset, token
    ):
        """Attention through ``kernels/swa_decode.py`` on the flat cache (read only, after ``token``)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.swa_decode import (
            swa_decode_attention,
            swa_decode_attention_kernel,
        )

        lnc = 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()
        if self.scaling != 1.0:
            # The kernel applies no softmax scale; scale Q instead (Gemma 3: 1/16, exact in bf16).
            q = q * self.scaling
        if self.use_global_decode_kernel:
            # Gemma 4 head_dim 512 global layers: no window (no start_pos_ids), stock gemma4 kernel, no partitioned
            # K load (nothing to gain at 1 KV head per rank), sharding from GEMMA4_D512_SHARD.
            return swa_decode_attention(
                wrap_nki(swa_decode_attention_kernel)[lnc],
                q.to(self.cache_dtype),
                k.to(self.cache_dtype),
                v.to(self.cache_dtype),
                self.kv_flat,
                self.kv_dims,
                block_table,
                positions,
                swa_kv_pos_offset,
                None,
                token,
                lnc,
                kernel="gemma4",
                pkv="0",
                shard=self._global_shard,
            )
        # Full-attention layers (Gemma 3): no window, the whole table is visible.
        window = self.sliding_window if self.sliding_window is not None else _NO_WINDOW
        return swa_decode_attention(
            wrap_nki(swa_decode_attention_kernel)[lnc],
            q.to(self.cache_dtype),
            k.to(self.cache_dtype),
            v.to(self.cache_dtype),
            self.kv_flat,
            self.kv_dims,
            block_table,
            positions,
            swa_kv_pos_offset,
            window,
            token,
            lnc,
            kt=self._swa_kt,
        )

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: object,
        shared_kv: dict | None = None,
    ):
        """Decode attention in PyTorch (head_dim 256 and 512 are above the 128 that the plugin's
        NKI attention kernels accept): QKV projection, QK norm, V norm, RoPE, KV write and
        block gather through the kernels in kv_write.py, then attention over the gathered blocks.

        A KV-shared layer computes Q only, writes nothing, and reads the source layer's cache with the source's
        write token, so its gather (or kernel) is ordered after the source's write of this step.
        """
        layer_name = self.attn_layer_name
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        swa_kv_pos_offset = attn_metadata[layer_name].get("swa_kv_pos_offset")

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank

        # Steps 1-4: QKV projection, QK norm, V norm, RoPE (Q only on a KV-shared layer)
        q, k, v = self._project_qkv(hidden_states, positions)

        if self.kv_shared:
            k, v, token = self._source_kv(shared_kv)
        elif self.global_layout:
            token = self._write_global_rows(k, v, slot_mapping)
            attn_output = self._global_decode_attention(
                q, positions, block_table, token, B, S_decode
            )
            output = torch.matmul(attn_output, self.o_proj_weight)
            if self.world_size > 1:
                self.tp_group.all_reduce(output)
            return output
        else:
            # Step 5: KV cache update. Write the new rows, then gather the blocks this step attends to. Both go
            # through kernels on the flat cache; the token orders the gather after the write.
            block_indices, position_indices = paged_slot_indices(
                slot_mapping, block_size, self.cache_num_blocks
            )
            k_flat, v_flat = self._cache_rows(k, v)
            token = write_kv(
                self.kv_flat,
                k_flat,
                v_flat,
                block_indices,
                position_indices,
                nkh,
                self.kv_dims,
                split=self.kv_split,
            )
            self._publish_shared_kv(shared_kv, k, v, token)
        if self._swa_decode_kernel_ok(q, tokens, S_decode, block_table):
            # NKI attention over the trimmed SWA frame or the full global table; mask built in the kernel.
            attn_output = self._swa_decode_kernel(
                q, k, v, block_table, positions, swa_kv_pos_offset, token
            )
            output = torch.matmul(attn_output, self.o_proj_weight)
            if self.world_size > 1:
                self.tp_group.all_reduce(output)
            return output

        S_ctx = max_blocks_per_seq * block_size
        # -1 (sentinel for unallocated blocks) -> block 0, or spread over the pool (GEMMA4_GATHER_SPREAD=1); masked
        # positions are ignored by the attention mask.
        block_ids = GD.gather_block_ids(block_table, self.kv_dims[0], _GATHER_SPREAD)
        k_blocks, v_blocks = gather_kv(
            self.kv_flat, block_ids, self.kv_dims, after=token, split=self.kv_split
        )
        # Reshape: [B, max_blocks, nkh, block_size, head_dim] -> [B, nkh, S_ctx, head_dim]
        k_gathered = (
            k_blocks.view(B, max_blocks_per_seq, nkh, block_size, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, nkh, S_ctx, self.head_dim)
        )
        v_gathered = (
            v_blocks.view(B, max_blocks_per_seq, nkh, block_size, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, nkh, S_ctx, self.head_dim)
        )

        # Dequantize FP8 cache values back to compute dtype for attention
        if self.cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_gathered = k_gathered.to(self.dtype) / self.k_scale_float
            v_gathered = v_gathered.to(self.dtype) / self.v_scale_float

        attn_output = self._grouped_decode_attention(
            q, k_gathered, v_gathered, positions, swa_kv_pos_offset, B, S_decode, S_ctx
        )
        output = torch.matmul(attn_output, self.o_proj_weight)
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# Section 4: MLP (GeGLU, gelu_pytorch_tanh)
# =============================================================================


_MLP_PSUM_BANKS = 8
_MLP_I_TILE = 512


def _num_intermediate_chunks(intermediate_size: int) -> int:
    """Fewest equal, 128-aligned chunks of I that each fit the CTE MLP kernel."""
    for n in range(1, intermediate_size // 128 + 1):
        size, rem = divmod(intermediate_size, n)
        if (
            rem == 0
            and size % 128 == 0
            and math.ceil(size / _MLP_I_TILE) <= _MLP_PSUM_BANKS
        ):
            return n
    return 1


class Gemma4MLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    GeGLU: down_proj(gelu_tanh(gate_proj(x)) * up_proj(x)).
    No bias on any projection.
    """

    def __init__(self, config: Gemma4Config, layer_idx: int = 0):
        super().__init__()

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        # Per layer: Gemma 4 E2B doubles the width on its KV-shared layers (use_double_wide_mlp).
        intermediate_size = config.get_layer_intermediate_size(layer_idx)
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        self.prefill_mlp_chunks = _num_intermediate_chunks(
            self.intermediate_size_per_rank
        )
        # Vendored 2.31 CTE MLP on prefill (GEMMA4_MLP_CTE231): Gemma 4 dense layers (GeGLU, fused RMS pre-norm), one
        # kernel call per layer (no I-chunking), not Gemma 3 (its pre-FFN norm stays in torch).
        self.use_mlp_cte231 = (
            _MLP_CTE231 != "0"
            and not config.is_gemma3
            and self.prefill_mlp_chunks == 1
            and (
                _MLP_CTE231 == "1"
                or (
                    self.intermediate_size_per_rank <= _MLP_CTE231_MAX_I
                    and not config.enable_moe_block
                    and not (config.num_kv_shared_layers or 0)
                )
            )
        )

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders(config)

    def _setup_weight_loaders(self, config):
        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )

        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        collectives: bool = True,
    ) -> torch.Tensor:
        """With ``collectives=False`` the input already holds every token and the caller reduces this rank's partial
        output (the Gemma 4 MoE layers reduce it together with the experts' partial output)."""
        if collectives and is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        norm_kwargs = {}
        if norm_weight is not None:
            norm_kwargs = dict(
                eps=norm_eps, ln_w=norm_weight.unsqueeze(0), norm_type=NormType.RMS_NORM
            )

        # Prefill runs the CTE MLP kernel, whose intermediate dim must fit in the
        # PSUM banks (ceil(I / 512) <= 8). At TP=4 the per-rank I is 5376, so split
        # I into chunks that fit and sum the partial down projections, which is
        # exact because GeGLU is elementwise over I. Otherwise NF.mlp falls back
        # to torch GELU, which the Neuron compile path cannot trace. Shapes the
        # kernel rejects outright (gemma-3-1b decode: H=1152 is not a multiple of
        # 256 at LNC=2) take _mlp_call's traceable torch path instead.
        chunks = self.prefill_mlp_chunks if is_prefill else 1
        if (
            is_prefill
            and self.use_mlp_cte231
            and norm_weight is not None
            and can_run_kernel(hidden_states)
            and mlp_kernel_accepts(hidden_states, self.gate_proj_weight)
        ):
            output = self._mlp_cte231(hidden_states, norm_weight, norm_eps)
        elif chunks == 1:
            output = self._mlp_call(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                norm_weight,
                norm_eps,
                norm_kwargs,
            )
        else:
            step = self.intermediate_size_per_rank // chunks
            output = None
            for c in range(chunks):
                sl = slice(c * step, (c + 1) * step)
                part = self._mlp_call(
                    hidden_states,
                    self.gate_proj_weight[:, sl],
                    self.up_proj_weight[:, sl],
                    self.down_proj_weight[sl, :],
                    norm_weight,
                    norm_eps,
                    norm_kwargs,
                )
                output = part if output is None else output + part

        if collectives and self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output

    def _mlp_cte231(self, hidden, norm_weight, norm_eps):
        """Prefill GeGLU MLP with the fused RMS pre-norm through the vendored nki-library 2.31 CTE kernel."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kernels.mlp_cte_231 import ActFnType as A231
        from .kernels.mlp_cte_231 import NormType as N231
        from .kernels.mlp_cte_231 import mlp_cte_231_kernel

        out = wrap_nki(mlp_cte_231_kernel)[get_logical_nc_config()](
            hidden_tensor=hidden.unsqueeze(0),
            gate_proj_weights_tensor=self.gate_proj_weight,
            up_proj_weights_tensor=self.up_proj_weight,
            down_proj_weights_tensor=self.down_proj_weight,
            normalization_weights_tensor=norm_weight.unsqueeze(0),
            activation_fn=A231.GELU_Tanh_Approx,
            normalization_type=N231.RMS_NORM,
            eps=norm_eps,
        )
        return out.squeeze(0)

    @staticmethod
    def _mlp_call(hidden, gate_w, up_w, down_w, norm_weight, norm_eps, norm_kwargs):
        """NF.mlp where the NKI kernel takes the shape; the traceable torch GeGLU where it would not.

        Only on a device that runs kernels: elsewhere (CPU mode) NF.mlp's own torch path is used, as before.
        """
        if can_run_kernel(hidden) and not mlp_kernel_accepts(hidden, gate_w):
            return geglu_mlp_torch(hidden, gate_w, up_w, down_w, norm_weight, norm_eps)
        return NF.mlp(
            hidden,
            gate_w,
            up_w,
            down_w,
            act_fn=ActFnType.GELU_Tanh_Approx,
            **norm_kwargs,
        )


def mlp_kernel_accepts(hidden: torch.Tensor, gate_w: torch.Tensor) -> bool:
    """The plugin's own MLP-kernel predicate (bf16, no bias, AUTO mode); the replicated rules if it is not importable."""
    if _plugin_can_use_mlp_kernel is not None:
        return _plugin_can_use_mlp_kernel(hidden, gate_w)
    T, H = hidden.shape
    return mlp_kernel_fits(T, H, gate_w.shape[1], get_logical_nc_config())


try:
    from vllm_neuron.functional.mlp import _can_use_kernel as _plugin_can_use_mlp_kernel
except ImportError:  # private helper; other plugin versions may not have it
    _plugin_can_use_mlp_kernel = None


# =============================================================================
# Section 5: Decoder Layer
# 4 norms per layer + layer_scalar at the end.
# =============================================================================


class Gemma4DecoderLayer(nn.Module):
    """Single decoder layer with 4 norms and per-layer scalar.

    Architecture:
        hidden -> input_layernorm -> Attention -> post_attention_layernorm -> residual
               -> pre_feedforward_layernorm -> MLP -> post_feedforward_layernorm -> residual
               -> multiply by layer_scalar
    """

    def __init__(self, config: Gemma4Config, layer_idx: int):
        super().__init__()
        # Gemma 3 (norm_offset): float32 weights holding 1 + w, float32 multiply before the cast (HF Gemma3RMSNorm).
        self.norm_offset = config.norm_offset
        norm_dtype = torch.float32 if config.norm_offset else config.torch_dtype
        norm_kw = dict(fp32_scale=config.norm_offset)
        self.input_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, norm_dtype, **norm_kw
        )
        self.post_attention_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, norm_dtype, **norm_kw
        )
        self.pre_feedforward_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, norm_dtype, **norm_kw
        )
        self.post_feedforward_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, norm_dtype, **norm_kw
        )
        self.self_attn = Gemma4Attention(config, layer_idx=layer_idx)
        self.mlp = Gemma4MLP(config, layer_idx)
        self.layer_idx = layer_idx

        # ---- Mixture of experts (Gemma 4 26B-A4B): routed experts next to the dense MLP on every layer ----
        #   h = residual + post_ffn(post_ffn_1(mlp(pre_ffn(residual))) + post_ffn_2(experts(pre_ffn_2(residual))))
        # The router reads the raw residual (moe.py).
        self.moe = None
        if getattr(config, "enable_moe_block", False):
            from .moe import Gemma4MoE

            self.moe = Gemma4MoE(config, layer_idx)
            for name in (
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
            ):
                setattr(
                    self,
                    name,
                    Gemma4RMSNorm(
                        config.hidden_size, config.rms_norm_eps, config.torch_dtype
                    ),
                )

        # Per-layer learned scalar (multiplied at end of forward). Gemma 3 has none.
        if config.use_layer_scalar:
            self.layer_scalar = nn.Parameter(
                torch.ones(1, dtype=config.torch_dtype), requires_grad=False
            )
        else:
            self.layer_scalar = None

        # ---- Per-layer input embeddings (PLE; Gemma 4 E2B / E4B) ----
        # After the MLP residual and before layer_scalar:
        #   h = h + post_per_layer_input_norm(per_layer_projection(gelu_tanh(per_layer_input_gate(h)) * ple_i))
        # The weights are small (2 x H x 256 per layer), so they are replicated: no collective, and the prefill
        # residual can stay token-sharded. Stored [in, out] for torch.matmul.
        self.hidden_size_per_layer_input = (
            getattr(config, "hidden_size_per_layer_input", 0) or 0
        )
        if self.hidden_size_per_layer_input > 0:
            ple = self.hidden_size_per_layer_input
            self.per_layer_input_gate_weight = nn.Parameter(
                torch.empty(config.hidden_size, ple, dtype=config.torch_dtype)
            )
            self.per_layer_projection_weight = nn.Parameter(
                torch.empty(ple, config.hidden_size, dtype=config.torch_dtype)
            )
            for w in (
                self.per_layer_input_gate_weight,
                self.per_layer_projection_weight,
            ):
                set_weight_loader(w, _replicated_transposed_loader())
            self.post_per_layer_input_norm = Gemma4RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                config.torch_dtype,
            )
        else:
            self.per_layer_input_gate_weight = None
            self.per_layer_projection_weight = None
            self.post_per_layer_input_norm = None

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = self.self_attn.attn_layer_name
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def _dense_and_experts(
        self,
        residual: torch.Tensor,
        is_prefill: bool,
        positions: torch.Tensor | None = None,
        real_tokens: torch.Tensor | None = None,
        token_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``post_ffn_1(mlp(pre_ffn(x))) + post_ffn_2(experts(pre_ffn_2(x), router(x)))`` (Gemma 4 MoE layers).

        Prefill gathers the sequence-parallel shard once for both branches. Each branch leaves a partial sum per TP rank
        (the dense MLP shards I, the experts shard their I); one reduce-scatter (prefill) or all-reduce (decode) over
        ``[T, 2H]`` combines both before the per-branch norms, which need the full sums.
        """
        world_size = self.mlp.world_size
        tp_group = self.mlp.tp_group
        x = residual
        if is_prefill and world_size > 1:
            x = tp_group.all_gather(x, dim=0)
        dense = self.mlp(
            x,
            is_prefill=is_prefill,
            norm_weight=self.pre_feedforward_layernorm.weight,
            norm_eps=self.pre_feedforward_layernorm.variance_epsilon,
            collectives=False,
        )
        experts = self.moe(
            x,
            self.pre_feedforward_layernorm_2(x),
            is_prefill=is_prefill,
            positions=positions,
            **({"real_tokens": real_tokens} if real_tokens is not None else {}),
            **({"token_valid": token_valid} if token_valid is not None else {}),
        )
        hidden = dense.shape[-1]
        both = torch.cat([dense, experts.to(dense.dtype)], dim=-1)
        if world_size > 1:
            if is_prefill:
                both = tp_group.reduce_scatter(both, dim=0)
            else:
                both = tp_group.all_reduce(both)
        dense, experts = both[:, :hidden], both[:, hidden:]
        return self.post_feedforward_layernorm_1(
            dense
        ) + self.post_feedforward_layernorm_2(experts)

    def _fused_norm_residual(
        self, norm: Gemma4RMSNorm, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """Fused: residual + norm(hidden_states). Single memory pass."""
        if self.norm_offset:
            return residual + norm(hidden_states)
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + norm.variance_epsilon)
        return residual + (norm.weight * hidden_states.to(input_dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attn_metadata: object | None = None,
        per_layer_input: torch.Tensor | None = None,
        shared_kv: dict | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        # Attention with pre/post norms (post-norm + residual fused)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
            shared_kv=shared_kv,
        )
        hidden_states = self._fused_norm_residual(
            self.post_attention_layernorm, hidden_states, residual
        )

        # MLP with fused pre-norm + post norm + residual fused
        residual = hidden_states
        if self.moe is not None:
            # Packed prefill: positions restart per prompt, so the padding mask uses the real-token count.
            real_tokens = attn_metadata[self.self_attn.attn_layer_name].get(
                "packed_real_tokens"
            )
            packed = {"real_tokens": real_tokens} if real_tokens is not None else {}
            from .moe import MOE_DECODE

            if is_decode and MOE_DECODE == "sel":
                from .kernels.moe_sel_decode import token_valid_from_slots

                # Decode bucket padding rows (null-block slots) get zero affinities on the sel kernel path.
                meta = attn_metadata[self.self_attn.attn_layer_name]
                packed["token_valid"] = token_valid_from_slots(
                    meta["slot_mapping"].reshape(-1), meta["block_size"]
                )
            hidden_states = self._dense_and_experts(
                residual, is_prefill=not is_decode, positions=positions, **packed
            )
            hidden_states = residual + self.post_feedforward_layernorm(hidden_states)
        elif self.norm_offset:
            # Gemma 3: the pre-FFN norm stays in torch. Its 1 + w weight is float32, and the MLP kernel would apply
            # it in bf16 (1 + w rounds to 1 for small w).
            hidden_states = self.mlp(
                self.pre_feedforward_layernorm(hidden_states), is_prefill=not is_decode
            )
        else:
            hidden_states = self.mlp(
                hidden_states,
                is_prefill=not is_decode,
                norm_weight=self.pre_feedforward_layernorm.weight,
                norm_eps=self.pre_feedforward_layernorm.variance_epsilon,
            )
        if self.moe is None:
            hidden_states = self._fused_norm_residual(
                self.post_feedforward_layernorm, hidden_states, residual
            )

        # ---- Per-layer input injection (PLE), before the per-layer scalar ----
        if per_layer_input is not None and self.per_layer_input_gate_weight is not None:
            dtype = hidden_states.dtype
            gate = torch.matmul(hidden_states, self.per_layer_input_gate_weight)
            # tanh GELU written out (Dynamo does not trace F.gelu on the Neuron backend), rounded to the activation
            # dtype as HF gelu_pytorch_tanh is.
            gate = gelu_tanh(gate.float()).to(dtype)
            contribution = torch.matmul(
                gate * per_layer_input.to(dtype), self.per_layer_projection_weight
            )
            hidden_states = hidden_states + self.post_per_layer_input_norm(contribution)

        # Per-layer scalar
        if self.layer_scalar is not None:
            hidden_states = hidden_states * self.layer_scalar

        return hidden_states


def _replicated_transposed_loader(rows: int | None = None) -> SafetensorsWeightLoader:
    """Whole checkpoint Linear weight ``[out, in]`` on every rank, as ``[in, out]``.

    ``rows``: keep only the first ``rows`` output rows (the PLE projection under a GEMMA4_NUM_LAYERS truncation).
    """

    def transform(slices, rank):
        w = slices[0][:rows] if rows is not None else slices[0][:]
        return w.t()

    return SafetensorsWeightLoader(transform=transform)


def _vocab_sharded_loader(
    shard_size: int, num_shards: int, columns: int | None = None
) -> SafetensorsWeightLoader:
    """This rank's vocab rows of an embedding table, zero-padded to ``shard_size`` (the last rank).

    ``columns``: keep only the first ``columns`` columns (the packed PLE table under a GEMMA4_NUM_LAYERS
    truncation); None loads every column (the stock sharding loader).
    """
    base = sharding_weight_loader(
        shard_dim=0,
        shard_size=shard_size,
        num_shards=num_shards,
        is_storage_transposed=False,
        pad_shard=True,
    )
    if columns is None:
        return base

    def transform(slices, rank):
        start = (rank % num_shards) * shard_size
        rows = slices[0][start : start + shard_size, :columns]
        if rows.shape[0] < shard_size:
            rows = torch.nn.functional.pad(rows, (0, 0, 0, shard_size - rows.shape[0]))
        return rows

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Section 6: Model Backbone
# Scaled embeddings (sqrt(hidden_size)), heterogeneous layers.
# =============================================================================


class Gemma4Model(nn.Module):
    """Gemma4 transformer backbone."""

    def __init__(self, config: Gemma4Config):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        # Gemma 4 and Gemma 3: scale embedding output by sqrt(hidden_size).
        # The reference (HuggingFace) stores this as a bf16 buffer, causing
        # truncation (e.g., sqrt(5376)=73.32 -> bf16: 73.5). We replicate the
        # bf16 rounding on CPU to avoid .item() on meta tensors during init.
        self.embed_scale = (
            torch.tensor(
                config.hidden_size**0.5, dtype=config.torch_dtype, device="cpu"
            )
            .float()
            .item()
        )

        self.layers = nn.ModuleList(
            [
                Gemma4DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = Gemma4RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            torch.float32 if config.norm_offset else config.torch_dtype,
            fp32_scale=config.norm_offset,
        )

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

        # ---- Per-layer input embeddings (PLE; Gemma 4 E2B / E4B) ----
        # Computed once before the layer loop (transformers get_per_layer_inputs / project_per_layer_inputs):
        #   tok  = embed_tokens_per_layer(ids) * sqrt(P)                    [T, L, P]
        #   proj = norm(per_layer_model_projection(inputs_embeds) * H**-0.5) [T, L, P]
        #   ple  = (proj + tok) * 2**-0.5
        # The table ([vocab, L * P], 5.25 GiB on E4B) is vocab-sharded like the main embedding, with the same token
        # scatter in prefill. The projection ([H, L * P]) and its norm are replicated.
        self.hidden_size_per_layer_input = (
            getattr(config, "hidden_size_per_layer_input", 0) or 0
        )
        if self.hidden_size_per_layer_input > 0:
            num_layers = config.num_hidden_layers
            ple_total_dim = num_layers * self.hidden_size_per_layer_input
            # A GEMMA4_NUM_LAYERS truncation keeps the first num_layers slices of the packed checkpoint tensors.
            ckpt_layers = config.checkpoint_num_hidden_layers or num_layers
            truncate = ple_total_dim if ckpt_layers != num_layers else None
            self.vocab_size_per_layer_input = (
                getattr(config, "vocab_size_per_layer_input", None) or config.vocab_size
            )
            self.embed_tokens_per_layer = VocabDimShardedEmbedding(
                vocab_size=self.vocab_size_per_layer_input,
                embed_dim=ple_total_dim,
                dtype=config.torch_dtype,
                tp_group=self.tp_group.device_group,
            )
            set_weight_loader(
                self.embed_tokens_per_layer.weight,
                _vocab_sharded_loader(
                    self.embed_tokens_per_layer.vocab_size_per_rank,
                    self.world_size,
                    columns=truncate,
                ),
            )
            # sqrt(P) rounded to the model dtype, as the HF scaled embedding applies it (P = 256 is exact).
            self.embed_scale_per_layer = bf16_rounded_embed_scale(
                self.hidden_size_per_layer_input, config.torch_dtype
            )
            self.per_layer_model_projection_weight = nn.Parameter(
                torch.empty(config.hidden_size, ple_total_dim, dtype=config.torch_dtype)
            )
            set_weight_loader(
                self.per_layer_model_projection_weight,
                _replicated_transposed_loader(rows=truncate),
            )
            self.per_layer_projection_norm = Gemma4RMSNorm(
                self.hidden_size_per_layer_input,
                config.rms_norm_eps,
                config.torch_dtype,
            )
            self.per_layer_input_scale = float(2.0**-0.5)
            self.per_layer_projection_scale = float(config.hidden_size**-0.5)
        else:
            self.embed_tokens_per_layer = None
            self.per_layer_model_projection_weight = None
            self.per_layer_projection_norm = None
            self.vocab_size_per_layer_input = None

    def _compute_per_layer_input(
        self,
        input_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        rank: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """The per-layer input stream ``[T_local, L, P]``; None when the checkpoint has no PLE.

        ``hidden_states`` is the scaled token embedding that enters layer 0. In prefill both it and the PLE rows
        are token-sharded (``scatter_tokens``), so T_local is the local token count. Ids outside the PLE vocab get
        a zero table row (the sharded embedding masks them).
        """
        if self.embed_tokens_per_layer is None:
            return None
        num_layers = self.config.num_hidden_layers
        per_layer_dim = self.hidden_size_per_layer_input

        tok = self.embed_tokens_per_layer(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        t_local = tok.shape[0]
        tok = (tok * self.embed_scale_per_layer).view(
            t_local, num_layers, per_layer_dim
        )

        proj = torch.matmul(hidden_states, self.per_layer_model_projection_weight)
        proj = (proj * self.per_layer_projection_scale).view(
            t_local, num_layers, per_layer_dim
        )
        proj = self.per_layer_projection_norm(proj)
        return (proj + tok) * self.per_layer_input_scale

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Scale embedding output by sqrt(hidden_size)
        hidden_states = hidden_states * self.embed_scale

        # Per-layer input stream (None when hidden_size_per_layer_input is 0, as in the 31B checkpoint).
        # It is computed before the layer loop, from the scaled `hidden_states` that go into the first layer.
        per_layer_input = self._compute_per_layer_input(
            input_ids,
            hidden_states=hidden_states,
            is_prefill=is_prefill,
            rank=rank,
        )

        # KV sharing (E2B / E4B): each source layer puts (k, v, cache-write token) of this step here, keyed by
        # layer type, and the KV-shared layers of that type read it (transformers shared_kv_states). Empty and
        # unused for the 31B and Gemma 3.
        shared_kv: dict = {}

        # No shared position embeddings: each layer computes its own RoPE
        for layer_idx, decoder_layer in enumerate(self.layers):
            ple_slice = (
                per_layer_input[:, layer_idx, :]
                if per_layer_input is not None
                else None
            )
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=None,
                attn_metadata=attn_metadata,
                per_layer_input=ple_slice,
                shared_kv=shared_kv,
            )

        hidden_states = self.norm(hidden_states)

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states, []


# =============================================================================
# Section 7: Language Model Head
# Logit softcapping + tied embeddings.
# =============================================================================


class Gemma4ForCausalLM(nn.Module):
    """Gemma4 model with language modeling head.

    Includes final logit soft-capping: logits = cap * tanh(logits / cap)
    where cap = 30.0.
    """

    def __init__(self, config: Gemma4Config):
        super().__init__()
        self.config = config
        self.model = Gemma4Model(config)
        self.final_logit_softcapping = config.final_logit_softcapping

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # Tied embeddings: lm_head weight will be loaded from embed_tokens
        self.lm_head = nxdi_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    def _apply_logit_softcapping(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply final logit soft-capping: logits = cap * tanh(logits / cap)."""
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            logits = logits.float()
            logits = cap * torch.tanh(logits / cap)
        return logits

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError("Input Embedding as Inputs is Not Supported Yet.")

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states, _ = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        # Apply final logit soft-capping
        logits = self._apply_logit_softcapping(logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            rejection_sampled_tokens = rejection_sampler(
                spec_decode_metadata, sampled_tokens
            )
            return rejection_sampled_tokens

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Gemma4Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --

    def get_kv_spec(self):
        """Return per-layer KV cache specifications.

        Gemma4 has heterogeneous layers with different head_dim and KV heads:
        - SWA: head_dim=256, num_kv_heads=16 -> 2 per rank (TP=8), sliding_window=1024
        - Global: head_dim=512, num_kv_heads=4 -> 1 per rank (TP=8), full context
        """
        layers = []
        for i, layer in enumerate(self.model.layers):
            if layer.self_attn.kv_shared:
                # No cache of its own: it reads its source layer's (bind_kv_cache aliases it).
                continue
            layer_name = f"layers.{i}.self_attn"
            attn = layer.self_attn
            # Global DCP / K-only: a narrower declared row, so page unification gives this group a block of
            # D * kf times the tokens at the same page bytes (global_dcp.py).
            head_size = (
                GD.declared_head_size(attn.head_dim, attn.dcp, attn.konly)
                if attn.global_layout
                else attn.head_dim
            )
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=head_size,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    @staticmethod
    def _flat_kv(k, v, cache):
        """1-D view over the K and V planes (K then V, contiguous): the same shape as the compiler's base.

        One object per shared buffer: distinct overlapping inputs would be merged into a synthetic base.
        """
        assert v.storage_offset() == k.storage_offset() + k.numel(), (
            "K and V planes must be adjacent"
        )
        # Key on bytes, not on the layer's own shape: SWA ([N,4,32,256]) and global ([N,1,64,512])
        # layers over one buffer must get the SAME tensor object.
        key = (
            "flat",
            k.untyped_storage().data_ptr(),
            k.storage_offset(),
            2 * k.numel(),
            k.dtype,
        )
        if key not in cache:
            cache[key] = k.as_strided((2 * k.numel(),), (1,), k.storage_offset())
        return cache[key]

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        """Give every layer the flat tensor of its shared KV buffer, and nothing else.

        The per-layer K and V views are deliberately not kept: two overlapping views of different
        shapes over one buffer make the compiler write the buffer back in full on every cache write.
        """
        shared: dict = {}
        for i, layer in enumerate(self.model.layers):
            # A KV-shared layer binds its source layer's cache: the same flat tensor object.
            layer_name = layer.self_attn.attn_layer_name
            if layer_name not in kv_caches:
                raise Exception(f"KV cache for layer {layer_name} not initialized")
            k, v = kv_caches[layer_name][0], kv_caches[layer_name][1]
            attn = layer.self_attn
            attn.kv_flat = self._flat_kv(k, v, shared)
            attn.kv_dims = tuple(int(x) for x in k.shape)
            if attn.global_layout:
                if k.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    raise ValueError(
                        f"GEMMA4_GLOBAL_DCP / GEMMA4_KONLY_KV need a BF16 KV cache, got {k.dtype}"
                    )
                # The bound page is [n, 1, bs_g, head_size]; the kernels see it as rows of head_dim.
                attn.kv_dims, attn.kv_block_tokens, attn.kv_rows_per_page = (
                    GD.logical_kv_dims(k.shape, attn.head_dim, attn.dcp, attn.konly)
                )
            attn.cache_dtype = k.dtype
            attn.cache_num_blocks = int(k.shape[0])

    # -- Weight Loading --

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from checkpoint.

        Gemma 4 checkpoint keys are prefixed with 'model.language_model.'. Gemma 3 keys use
        'language_model.model.' (multimodal checkpoints on the Hub), 'model.language_model.' (transformers 5
        re-exports) or 'model.' (text-only); the prefix is detected from the checkpoint. Vision tower and
        projector tensors are never referenced, so they are not loaded.
        Key transformations:
          - Strip the text-decoder prefix
          - Fuse Q/K/V into QKV (with KV replication)
          - Copy K weights to V for Gemma 4 global layers (attention_k_eq_v)
          - Load QK norm weights (q_norm -> q_norm, k_norm -> k_norm)
          - Load layer_scalar per layer (Gemma 4)
          - Gemma 3: fold the RMSNorm 1 + w into the norm weights (float32)
          - Tied embeddings: lm_head from embed_tokens
        """
        tp_rank = self.rank
        tp_size = self.world_size
        config = self.config

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        if config.is_gemma3 and not checkpoint.is_dummy:
            prefix = detect_text_prefix(checkpoint.get_tensor_names())
        elif config.is_gemma3:
            prefix = "language_model.model."
        else:
            prefix = "model.language_model."
        self._checkpoint_prefix = prefix

        num_layers = len(self.model.layers)
        mappings = text_weight_mappings(
            num_layers,
            prefix,
            k_eq_v_layers=[
                i
                for i in range(num_layers)
                if config.attention_k_eq_v and config.is_global_layer(i)
            ],
            layer_scalar=config.use_layer_scalar,
            per_layer_input=(getattr(config, "hidden_size_per_layer_input", 0) or 0)
            > 0,
            kv_shared_layers=[
                i for i in range(num_layers) if config.is_kv_shared_layer(i)
            ],
            moe=bool(getattr(config, "enable_moe_block", False)),
        )

        load_result = checkpoint.load_sharded_pipelined(
            tp_rank, tp_size, self, mappings, device
        )
        rank_sharded = load_result.state_dict

        # Convert to model dtype (Gemma 3 norm weights: float32, then 1 + w)
        target_dtype = config.torch_dtype
        for name, tensor in rank_sharded.items():
            want = (
                torch.float32
                if (config.norm_offset and is_offset_norm(name))
                or is_float32_moe_param(name)
                else target_dtype
            )
            if tensor.dtype != want:
                rank_sharded[name] = tensor.to(want)
        if config.norm_offset:
            folded = fold_norm_offset(rank_sharded)
            expected = 6 * num_layers + 1
            if folded != expected and not checkpoint.is_dummy:
                raise RuntimeError(
                    f"Gemma 3: folded 1 + w into {folded} RMSNorm weights, expected {expected}"
                )
            unexpected = list(getattr(load_result, "unexpected_keys", None) or [])
            vision = [k for k in unexpected if k.startswith(VISION_PREFIXES)]
            logger.info(
                "Gemma 3 weight load: prefix=%r, %d norm weights folded (1 + w), %d vision/projector tensors "
                "not loaded, %d other unused tensors",
                prefix,
                folded,
                len(vision),
                len(unexpected) - len(vision),
            )

        self.load_state_dict(rank_sharded, strict=False, assign=True)

        self._load_kv_cache_scales(checkpoint, device)

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        """Load KV cache quantization scales from checkpoint if provided."""
        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()

        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn

            if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
                continue

            for scale_name in ("k_scale", "v_scale"):
                prefix = getattr(self, "_checkpoint_prefix", "model.language_model.")
                # A KV-shared layer reads its source layer's cache, so it uses the source's scales.
                key = f"{prefix}layers.{attn.kv_source_layer}.self_attn.{scale_name}"
                if key in checkpoint._tensor_name_to_file:
                    val = 1.0 / checkpoint._get_slice(key)[:].to(
                        dtype=torch.bfloat16, device=device
                    )
                else:
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))

            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()
