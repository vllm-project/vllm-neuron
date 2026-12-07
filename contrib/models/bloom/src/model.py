# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Bloom BF16 Implementation
=========================

Implementation of Bloom (for example bigscience/bloom-560m) for the Neuron
native backend. The layer structure follows the dense BF16 models of the
plugin (for example ``vllm_neuron/model/llama3``).

Supported parallelism: TP, SP.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Bloom-specific code.

ALIBI ON THE STANDARD ATTENTION KERNELS:
  Bloom adds a per-head linear bias ``slope_h * j`` to the score of key j.
  The prefill and decode NKI attention kernels have no ALiBi input. This
  model puts the bias into the QK dot product. Each head is padded from
  ``head_dim`` to 128 dims, and 5 pad dims hold the bias terms:

    input X'   = [LN(x), a, b, 0...]      a = pos // 256, b = pos % 256
    key   K'   = [k, a, a, b, b, 1, 0...]
    query Q'   = [q, 256*c_hi, 256*c_lo, c_hi, c_lo, -c*pos_q, 0...]
    value V'   = [v, 0...]

  Here c = slope / softmax_scale, and c_hi + c_lo is c split into two
  bfloat16 values. Thus ``Q'.K' = q.k + c * (pos_k - pos_q)``, and the
  scaled score is ``q.k / sqrt(d) + slope * (pos_k - pos_q)``. The term
  ``-slope * pos_q`` is the same for all keys of one query, so softmax
  removes it. It keeps the score small, which keeps the bfloat16 rounding
  small. The values a, b, c_hi and c_lo are exact in bfloat16 for each
  position below 65536.

  The QKV projection weights and biases make these dims. The KV cache stores
  K' with 128 dims, so the decode kernel reads the bias terms of each cached
  key. The output projection has zero rows for the pad dims.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

# Import nkilib after vllm_neuron: the vllm_neuron package sets its kernel
# environment defaults on import, before the first nkilib import.
from nkilib.core.utils.common_types import ActFnType

from .config import BloomConfig
from .factory import ALIBI_EXTRA_DIMS, PADDED_HEAD_DIM

# Width of the position features that go after the hidden state. At LNC 2 the
# decode kernel splits the input width over the two physical cores of a
# logical core, in groups of 128 columns, so the augmented hidden size must be
# a multiple of 256. A width of 256 gives 1024 + 256 = 1280, a multiple of 256
# that also suits LNC 1.
POSITION_FEATURE_WIDTH = 256
# Position split base: pos = a * 256 + b. Both a and b are exact in bfloat16.
POSITION_SPLIT_BASE = 256
# Maximum fused output width of one NF.qkv_proj kernel call. The prefill kernel
# (qkv_cte) keeps the output in the PSUM banks, and NF.qkv_proj selects the
# torch path for a wider weight.
QKV_PREFILL_MAX_COLS = 4096


def qkv_prefill_tiles(
    qkv_size: int, max_cols: int = QKV_PREFILL_MAX_COLS, align: int = PADDED_HEAD_DIM
) -> list[tuple[int, int]]:
    """Split the fused QKV columns into tiles for the prefill kernel.

    Each tile has a maximum of ``max_cols`` columns. Each tile boundary is on
    a head boundary (a multiple of ``align``).

    Example:
        >>> qkv_prefill_tiles(6144)
        [(0, 4096), (4096, 6144)]
        >>> qkv_prefill_tiles(3072)
        [(0, 3072)]
    """
    step = (max_cols // align) * align
    return [(s, min(s + step, qkv_size)) for s in range(0, qkv_size, step)]


# =============================================================================
# Section 1: ALiBi helpers
# <-- MODEL-SPECIFIC: ALiBi slopes and the augmented QKV/O-proj layout
# =============================================================================


def alibi_slopes(num_heads: int) -> torch.Tensor:
    """Return the fp32 ALiBi slope of each head (Press et al., the Bloom formula).

    Example:
        >>> alibi_slopes(16)[:2]
        tensor([0.7071, 0.5000])
    """
    closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
    base = 2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3)))
    slopes = [base ** (i + 1) for i in range(closest_power_of_2)]
    if closest_power_of_2 != num_heads:
        extra_base = 2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3)))
        num_remaining = min(closest_power_of_2, num_heads - closest_power_of_2)
        slopes += [extra_base ** (2 * i + 1) for i in range(num_remaining)]
    return torch.tensor(slopes, dtype=torch.float32)


def _split_hi_lo(
    values: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split fp32 values into a high part and a low part that are exact in dtype."""
    hi = values.to(dtype).to(torch.float32)
    lo = (values - hi).to(dtype).to(torch.float32)
    return hi, lo


def alibi_position_features(
    positions: torch.Tensor, dtype: torch.dtype, width: int = POSITION_FEATURE_WIDTH
) -> torch.Tensor:
    """Return the [T, width] position features that go after the hidden state.

    Column 0 holds ``pos // 256``. Column 1 holds ``pos % 256``. The other
    columns are zero.

    Example:
        >>> alibi_position_features(torch.tensor([0, 300]), torch.float32)[:, :2]
        tensor([[0., 0.],
                [1., 44.]])
    """
    pos = positions.to(torch.int32)
    high = torch.div(pos, POSITION_SPLIT_BASE, rounding_mode="floor")
    low = pos - high * POSITION_SPLIT_BASE
    features = torch.stack([high, low], dim=-1).to(dtype)
    pad = torch.zeros(pos.shape[0], width - 2, dtype=dtype, device=positions.device)
    return torch.cat([features, pad], dim=-1)


def build_augmented_qkv_weight(
    hf_weight: torch.Tensor,
    num_heads: int,
    rank: int,
    world_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the per-rank fused QKV weight with the ALiBi dims.

    Args:
        hf_weight: HF ``query_key_value.weight`` [3 * H, H]. The rows have the
            HF per-head layout (num_heads, 3, head_dim).
        num_heads: Total number of attention heads.
        rank: TP rank.
        world_size: TP size.
        dtype: Dtype of the result.

    Returns:
        Weight [H + POSITION_FEATURE_WIDTH, 3 * heads_per_rank * 128] in the layout
        [Q heads | K heads | V heads].

    Example:
        >>> w = torch.zeros(3 * 64, 64)
        >>> build_augmented_qkv_weight(w, 2, 0, 1, torch.float32).shape
        torch.Size([320, 768])
    """
    three_h, hidden = hf_weight.shape
    head_dim = hidden // num_heads
    heads_per_rank = num_heads // world_size
    heads = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
    softmax_scale = head_dim**-0.5

    w = torch.zeros(
        hidden + POSITION_FEATURE_WIDTH,
        3,
        heads_per_rank,
        PADDED_HEAD_DIM,
        dtype=torch.float32,
    )
    w_hf = hf_weight.to(torch.float32).view(num_heads, 3, head_dim, hidden)[heads]
    # [heads, 3, D, H] -> [H, 3, heads, D]
    w[:hidden, :, :, :head_dim] = w_hf.permute(3, 1, 0, 2)

    row_a, row_b = hidden, hidden + 1
    d = head_dim
    # K' dims: [a, a, b, b]. The bias adds the constant 1 at dim d + 4.
    w[row_a, 1, :, d + 0] = 1.0
    w[row_a, 1, :, d + 1] = 1.0
    w[row_b, 1, :, d + 2] = 1.0
    w[row_b, 1, :, d + 3] = 1.0
    # Q' dim d + 4: -c * pos_q = -256 * c * a - c * b.
    c = alibi_slopes(num_heads)[heads] / softmax_scale
    w[row_a, 0, :, d + 4] = -POSITION_SPLIT_BASE * c
    w[row_b, 0, :, d + 4] = -c

    return w.reshape(hidden + POSITION_FEATURE_WIDTH, -1).to(dtype)


def build_augmented_qkv_bias(
    hf_bias: torch.Tensor,
    num_heads: int,
    rank: int,
    world_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the per-rank fused QKV bias [1, 3 * heads_per_rank * 128].

    Example:
        >>> b = torch.zeros(3 * 64)
        >>> build_augmented_qkv_bias(b, 2, 0, 1, torch.float32).shape
        torch.Size([1, 768])
    """
    hidden = hf_bias.shape[0] // 3
    head_dim = hidden // num_heads
    heads_per_rank = num_heads // world_size
    heads = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
    softmax_scale = head_dim**-0.5

    b = torch.zeros(3, heads_per_rank, PADDED_HEAD_DIM, dtype=torch.float32)
    b_hf = hf_bias.to(torch.float32).view(num_heads, 3, head_dim)[heads]
    b[:, :, :head_dim] = b_hf.permute(1, 0, 2)

    d = head_dim
    c = alibi_slopes(num_heads)[heads] / softmax_scale
    c_hi, c_lo = _split_hi_lo(c, dtype)
    # Q' dims [256 * c_hi, 256 * c_lo, c_hi, c_lo] pair with K' dims [a, a, b, b].
    b[0, :, d + 0] = POSITION_SPLIT_BASE * c_hi
    b[0, :, d + 1] = POSITION_SPLIT_BASE * c_lo
    b[0, :, d + 2] = c_hi
    b[0, :, d + 3] = c_lo
    # K' dim d + 4 is the constant 1. It pairs with Q' dim d + 4 (-c * pos_q).
    b[1, :, d + 4] = 1.0

    return b.reshape(1, -1).to(dtype)


def build_padded_o_proj_weight(
    hf_weight: torch.Tensor,
    num_heads: int,
    rank: int,
    world_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the per-rank output projection [heads_per_rank * 128, H].

    The rows for the pad dims of each head are zero.

    Example:
        >>> w = torch.zeros(64, 64)
        >>> build_padded_o_proj_weight(w, 2, 0, 1, torch.float32).shape
        torch.Size([256, 64])
    """
    hidden = hf_weight.shape[0]
    head_dim = hidden // num_heads
    heads_per_rank = num_heads // world_size
    heads = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)

    w = torch.zeros(heads_per_rank, PADDED_HEAD_DIM, hidden, dtype=torch.float32)
    # HF dense.weight is [out, in]. The input index is head * head_dim + d.
    w_in_major = hf_weight.to(torch.float32).t().reshape(num_heads, head_dim, hidden)
    w[:, :head_dim, :] = w_in_major[heads]
    return w.reshape(heads_per_rank * PADDED_HEAD_DIM, hidden).to(dtype)


def _cast_loader(dtype: torch.dtype) -> SafetensorsWeightLoader:
    """Load one tensor unchanged, and cast it to dtype."""
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][:].to(dtype)
    )


# =============================================================================
# Section 2: Layer Normalization
# <-- MODEL-SPECIFIC: Bloom uses full LayerNorm with bias
# =============================================================================


class BloomLayerNorm(nn.Module):
    """LayerNorm with weight and bias (mean subtraction, not RMSNorm).

    The input and the output are BF16. The mean, the variance and the affine
    step use fp32, and the result rounds to BF16 once. That is the arithmetic
    of torch's LayerNorm on a BF16 tensor on CPU, which is how the HF BF16
    reference computes it. A few channels of the Bloom residual stream hold
    values about 100 times the RMS of the others, so a mean and a variance
    accumulated in BF16 lose precision.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.eps = eps
        set_weight_loader(self.weight, _cast_loader(dtype))
        set_weight_loader(self.bias, _cast_loader(dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            hidden_states.float(),
            self.weight.shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(hidden_states.dtype)


# =============================================================================
# Section 3: Attention
# Mixed: PARALLELISM (TP head sharding, SP, collectives) +
#        MODEL-SPECIFIC (MHA, QKV bias, dense bias, ALiBi through pad dims)
# =============================================================================


class BloomAttention(nn.Module):
    """Multi-head attention with ALiBi and TP head sharding.

    >>> PARALLELISM: TP <<<
    - Q/K/V heads are sharded across TP ranks (MHA, so K/V heads = Q heads)
    - Prefill: all-gather input -> QKV proj -> attention -> O proj -> reduce-scatter
    - Decode: fused megakernel with TP all-reduce

    <-- MODEL-SPECIFIC:
    - Fused QKV with bias, HF per-head (head, 3, d) layout
    - ALiBi through pad dims (see the module docstring), no RoPE
    - Dense output bias, added once after the TP reduction
    """

    def __init__(self, config: BloomConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        # The kernels see the padded head dim. The scale uses the real head dim.
        self.padded_head_dim = PADDED_HEAD_DIM
        self.scaling = config.head_dim**-0.5
        assert self.head_dim + ALIBI_EXTRA_DIMS <= self.padded_head_dim

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if self.num_attention_heads % self.world_size != 0:
            raise ValueError(
                f"Bloom n_head ({self.num_attention_heads}) does not divide by "
                f"tensor_parallel_size ({self.world_size}). Use a TP size that "
                "divides n_head."
            )

        # >>> PARALLELISM: Head sharding (MHA) <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        self.num_key_value_heads_per_rank = self.num_attention_heads_per_rank

        self.aug_hidden_size = self.hidden_size + POSITION_FEATURE_WIDTH
        q_size = self.num_attention_heads_per_rank * self.padded_head_dim
        qkv_size = 3 * q_size
        self.q_size = q_size
        self.qkv_split_indices = [q_size, 2 * q_size]
        # At TP1 the fused width is 6144, so the prefill uses two kernel calls.
        self.qkv_prefill_tiles = qkv_prefill_tiles(qkv_size)

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.aug_hidden_size, qkv_size, dtype=self.dtype)
        )
        self.qkv_proj_bias = nn.Parameter(torch.empty(1, qkv_size, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, self.hidden_size, dtype=self.dtype)
        )
        self.o_proj_bias = nn.Parameter(torch.empty(self.hidden_size, dtype=self.dtype))

        # KV caches bound externally via bind_kv_cache()
        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        """Attach the loaders that build the augmented per-rank tensors.

        >>> PARALLELISM: Each loader takes the heads of the current TP rank. <<<
        """
        n_head, world, dtype = self.num_attention_heads, self.world_size, self.dtype
        set_weight_loader(
            self.qkv_proj_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: build_augmented_qkv_weight(
                    slices[0][:], n_head, rank % world, world, dtype
                )
            ),
        )
        set_weight_loader(
            self.qkv_proj_bias,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: build_augmented_qkv_bias(
                    slices[0][:], n_head, rank % world, world, dtype
                )
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: build_padded_o_proj_weight(
                    slices[0][:], n_head, rank % world, world, dtype
                )
            ),
        )
        set_weight_loader(self.o_proj_bias, _cast_loader(dtype))

    def _augment(self, hidden_states: torch.Tensor, positions: torch.Tensor):
        """Append the ALiBi position features to the hidden state."""
        features = alibi_position_features(positions, hidden_states.dtype)
        return torch.cat([hidden_states, features], dim=-1)

    def _qkv_proj_prefill(self, x_aug: torch.Tensor) -> torch.Tensor:
        """Project the augmented prefill input [1, T, H'] to Q'|K'|V' [1, T, qkv].

        <-- MODEL-SPECIFIC: The head padding for ALiBi makes the fused width
        3 * heads_per_rank * 128. This is 6144 at TP1, and the kernel accepts a
        maximum of 4096. Thus each column tile is one NF.qkv_proj call. The
        tile results go together in the original column order.
        """
        if len(self.qkv_prefill_tiles) == 1:
            return NF.qkv_proj(
                hidden=x_aug, qkv_weights=self.qkv_proj_weight, bias=self.qkv_proj_bias
            )
        tiles = [
            NF.qkv_proj(
                hidden=x_aug,
                qkv_weights=self.qkv_proj_weight[:, start:end].contiguous(),
                bias=self.qkv_proj_bias[:, start:end].contiguous(),
            )
            for start, end in self.qkv_prefill_tiles
        ]
        return torch.cat(tiles, dim=-1)

    # -- Forward dispatch -----------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
    ):
        """Send the call to the prefill path or to the decode path.

        >>> PARALLELISM: Dispatch logic <<<
        - Prefill: all-gather for SP before attention, reduce-scatter after
        - Decode: fused megakernel, all-reduce after
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            output = self.forward_decode(hidden_states, positions, attn_metadata)
        else:
            # >>> PARALLELISM: All-gather from SP before attention <<<
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            output = self.forward_prefill(hidden_states, positions, attn_metadata)

        # <-- MODEL-SPECIFIC: Add the dense bias once, after the TP reduction.
        return output + self.o_proj_bias

    # -- Prefill path ---------------------------------------------------------

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        """Prefill: full-sequence attention with flash attention.

        Pipeline:
        1. Augmented QKV projection  >>> PARALLELISM: TP sharded heads <<<
           (one kernel call for each column tile, see _qkv_proj_prefill)
        2. KV cache update           >>> PARALLELISM: per-rank cache <<<
        3. Flash attention (ALiBi is in the pad dims)
        4. Output projection         >>> PARALLELISM: reduce-scatter after O proj <<<
        """
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        nh = self.num_attention_heads_per_rank
        dp = self.padded_head_dim

        # -- Step 1: QKV Projection -------------------------------------------
        x_aug = self._augment(hidden_states, positions).unsqueeze(0)
        qkv = self._qkv_proj_prefill(x_aug).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, nh, dp).transpose(0, 1)  # [Nh, T, Dp]
        k = k.view(tokens, nh, dp).transpose(0, 1)
        v = v.view(tokens, nh, dp).transpose(0, 1)

        # -- Step 2: Update KV Cache -----------------------------------------
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        k_flat = k.reshape(-1, dp).to(self.k_cache.dtype)
        v_flat = v.reshape(-1, dp).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            nh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nh)
        position_indices_for_put = position_indices.repeat(nh)

        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # -- Step 3: Attention ------------------------------------------------
        # The cached K' holds the ALiBi dims, so the segmented path also adds
        # the bias for the prior keys.
        if kv_segment_size:
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling,
                tp_q=True,
                tp_out=True,
            )  # [Nh, Dp, T]
        else:
            attn_output = NF.flash_attention(
                q.transpose(1, 2),  # [Nh, Dp, T]
                k.transpose(1, 2),  # [Nh, Dp, T]
                v,  # [Nh, T, Dp]
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )  # [Nh, Dp, T]

        # -- Step 4: Output Projection ----------------------------------------
        attn_output = attn_output.unsqueeze(0)  # [1, Nh, Dp, T]
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)  # [1, T, H]
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to return to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # -- Decode path ----------------------------------------------------------

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object,
    ):
        """Decode: fused megakernel for token generation.

        <-- MODEL-SPECIFIC: cos and sin are None, so the kernel skips RoPE.
        The ALiBi bias comes from the pad dims of Q' and of the cached K'.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens = hidden_states.shape[0]
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)

        x_aug = self._augment(hidden_states, positions)
        X = x_aug.view(B, S_decode, self.aug_hidden_size)

        pos_ids_kernel = positions.view(B, S_decode).to(torch.float32)

        # Pass the shared KV mapping of vLLM: the 2D block table [B, num_blocks]
        # and the slots [B, S]. NF.attention_decode builds the per-head mapping
        # of the kernel from them (build_per_head_block_table and
        # build_per_head_slot_mapping of vllm_neuron.model.kv_cache). A pad slot
        # (-1) stays out of range there, so its write does not reach a block of
        # a live sequence. Pass the bound 4D cache itself, because the kernel
        # writes the new K' and V' into it in place (update_cache=True).
        active_blocks_table = block_table
        kv_cache_update_idx = slot_mapping.view(B, S_decode).to(torch.uint32)

        # >>> PARALLELISM: Fused megakernel with TP-sharded weights <<<
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.aug_hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=self.qkv_proj_bias,
            rmsnorm_QK_pre_rope_enabled=False,
            rmsnorm_QK_post_rope_enabled=False,
            cos=None,
            sin=None,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            pos_ids=pos_ids_kernel,
            swa_start_pos_ids=None,
            softmax_scale=self.scaling,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            W_out=self.o_proj_weight,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
        )

        # >>> PARALLELISM: TP all-reduce after megakernel <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4: MLP (Dense, non-gated GELU)
# Mixed: PARALLELISM (TP intermediate sharding, SP collectives) +
#        MODEL-SPECIFIC (GELU tanh, biases)
# =============================================================================


class BloomMLP(nn.Module):
    """Dense non-gated MLP: dense_4h_to_h(gelu_tanh(dense_h_to_4h(x))).

    >>> PARALLELISM: TP <<<
    - dense_h_to_4h: hidden -> intermediate/TP per rank (bias sharded)
    - dense_4h_to_h: intermediate/TP -> hidden per rank
    - Prefill: all-gather before -> compute -> reduce-scatter after (SP)
    - Decode: compute -> all-reduce

    <-- MODEL-SPECIFIC: Prefill adds the dense_4h_to_h bias once after the TP
    reduction. Decode and the torch path add 1/TP of the bias on each rank
    before the reduction.
    """

    def __init__(self, config: BloomConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        dtype = config.torch_dtype
        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"Bloom MLP width ({config.intermediate_size}) does not divide by "
                f"tensor_parallel_size ({self.world_size}). Use a TP size that "
                "divides 4 * hidden_size."
            )
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.intermediate_size_per_rank, dtype=dtype
            )
        )
        self.up_proj_bias = nn.Parameter(
            torch.empty(1, self.intermediate_size_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank, config.hidden_size, dtype=dtype
            )
        )
        self.down_proj_bias = nn.Parameter(torch.empty(config.hidden_size, dtype=dtype))

        self._setup_weight_loaders(dtype)

    def _setup_weight_loaders(self, dtype: torch.dtype):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
        size, world = self.intermediate_size_per_rank, self.world_size
        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=size,
                num_shards=world,
                is_storage_transposed=True,
            ),
        )
        up_bias_loader = sharding_weight_loader(
            shard_dim=0, shard_size=size, num_shards=world
        )
        set_weight_loader(
            self.up_proj_bias,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: up_bias_loader.load(slices, rank)
                .unsqueeze(0)
                .to(dtype)
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=size,
                num_shards=world,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(self.down_proj_bias, _cast_loader(dtype))

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """
        >>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode <<<
        """
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        if not can_run_kernel(hidden_states):
            return self._forward_torch(hidden_states, is_prefill)

        # <-- MODEL-SPECIFIC: skip_gate gives act(up(x)). The gate weight is not
        # read by the computation; the call needs a tensor of the same shape.
        if is_prefill:
            output = NF.mlp(
                hidden_states,
                self.up_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                skip_gate=True,
                act_fn=ActFnType.GELU_Tanh_Approx,
                up_b=self.up_proj_bias,
            )
            if self.world_size > 1:
                output = self.tp_group.reduce_scatter(output, dim=0)
            return output + self.down_proj_bias

        # The decode kernel reads the dtype of all three biases, so give each
        # bias. The gate bias is not used, because skip_gate is set. Each rank
        # adds 1/TP of the down bias before the all-reduce. TP is a power of 2,
        # so the division is exact.
        output = NF.mlp(
            hidden_states,
            self.up_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            skip_gate=True,
            act_fn=ActFnType.GELU_Tanh_Approx,
            gate_b=self.up_proj_bias,
            up_b=self.up_proj_bias,
            down_b=(self.down_proj_bias / self.world_size).unsqueeze(0),
        )
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output

    def _forward_torch(
        self, hidden_states: torch.Tensor, is_prefill: bool
    ) -> torch.Tensor:
        """Torch path for CPU mode. It rounds to the model dtype only once.

        The projections and the TP reduction use fp32. Each rank adds 1/TP of
        the down bias before the reduction.
        """
        x = hidden_states.float()
        up = torch.addmm(self.up_proj_bias.float(), x, self.up_proj_weight.float())
        act = F.gelu(up, approximate="tanh")
        output = torch.addmm(
            (self.down_proj_bias.float() / self.world_size).unsqueeze(0),
            act,
            self.down_proj_weight.float(),
        )
        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)
        return output.to(hidden_states.dtype)


# =============================================================================
# Section 5: Decoder Layer
# =============================================================================


class BloomBlock(nn.Module):
    """Single Bloom transformer block.

    Architecture (MODEL-SPECIFIC):
        x -> LN -> Attention -> + residual -> LN -> MLP -> + residual
    The residual is the block input, or the LN output when
    apply_residual_connection_post_layernorm is True.
    """

    def __init__(self, config: BloomConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = BloomLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.post_attention_layernorm = BloomLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.self_attention = BloomAttention(config, layer_idx=layer_idx)
        self.mlp = BloomMLP(config)
        self.layer_idx = layer_idx
        self.post_ln_residual = config.apply_residual_connection_post_layernorm

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        # -- Self Attention ---------------------------------------------------
        normed = self.input_layernorm(hidden_states)
        residual = normed if self.post_ln_residual else hidden_states
        attn_output = self.self_attention(
            hidden_states=normed,
            positions=positions,
            attn_metadata=attn_metadata,
        )
        hidden_states = residual + attn_output

        # -- MLP Feed-Forward -------------------------------------------------
        normed = self.post_attention_layernorm(hidden_states)
        residual = normed if self.post_ln_residual else hidden_states
        hidden_states = residual + self.mlp(normed, is_prefill=not is_decode)

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# =============================================================================


class BloomModel(nn.Module):
    """Bloom transformer backbone.

    >>> PARALLELISM: SP (Sequence Parallelism) <<<
    During prefill:
    - After embedding: chunk sequence across TP ranks (each gets T/world_size)
    - After all layers: all-gather to reconstruct full sequence
    During decode:
    - No SP; all ranks process all tokens

    <-- MODEL-SPECIFIC: LayerNorm after the word embeddings.
    """

    def __init__(self, config: BloomConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"Bloom vocab_size ({config.vocab_size}) does not divide by "
                f"tensor_parallel_size ({self.world_size}). Use a TP size that "
                "divides vocab_size."
            )

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.word_embeddings_layernorm = BloomLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )

        self.layers = nn.ModuleList(
            [
                BloomBlock(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.ln_f = BloomLayerNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )

        embed_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.embed_tokens.vocab_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=False,
        )
        dtype = config.torch_dtype
        set_weight_loader(
            self.embed_tokens.weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: embed_loader.load(slices, rank).to(dtype)
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )
        hidden_states = self.word_embeddings_layernorm(hidden_states)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions=positions, attn_metadata=attn_metadata
            )

        hidden_states = self.ln_f(hidden_states)

        # >>> PARALLELISM: SP - all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


# =============================================================================
# Section 7: Language Model Head
# =============================================================================


class BloomForCausalLM(nn.Module):
    """Bloom model with language modeling head.

    >>> PARALLELISM: Column-parallel linear for LM head <<<

    <-- MODEL-SPECIFIC: Bloom ties the LM head to the word embeddings. The
    checkpoint has no lm_head key, so lm_head.weight loads from
    word_embeddings.weight.
    """

    def __init__(self, config: BloomConfig):
        super().__init__()
        self.config = config
        self.model = BloomModel(config)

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

        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        lm_head_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=config.vocab_size // self.world_size,
            num_shards=self.world_size,
            is_storage_transposed=False,
        )
        dtype = config.torch_dtype
        set_weight_loader(
            self.lm_head.weight,
            SafetensorsWeightLoader(
                transform=lambda slices, rank: lm_head_loader.load(slices, rank).to(
                    dtype
                )
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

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
            raise ValueError(
                "Bloom does not support inputs_embeds. Give input_ids instead."
            )

        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length ({T}) is not valid for SP. It must be larger than "
                f"world_size ({self.world_size}) and divide by world_size."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )

        logits = self.lm_head(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = BloomConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- KV Cache Management --------------------------------------------------
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attention
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    # The cache stores the padded K' and V' (128 dims).
                    head_size=attn.padded_head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the forward pass."
                )
            layer.self_attention.k_cache = kv_caches[layer_name][0]
            layer.self_attention.v_cache = kv_caches[layer_name][1]

    # -- Weight Loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str]:
        """Return the map from each parameter name to its HF checkpoint key.

        The HF Bloom checkpoint keys have no ``transformer.`` prefix.
        """
        mappings = {
            "model.embed_tokens.weight": "word_embeddings.weight",
            "model.word_embeddings_layernorm.weight": "word_embeddings_layernorm.weight",
            "model.word_embeddings_layernorm.bias": "word_embeddings_layernorm.bias",
            "model.ln_f.weight": "ln_f.weight",
            "model.ln_f.bias": "ln_f.bias",
            # <-- MODEL-SPECIFIC: Tied embeddings
            "lm_head.weight": "word_embeddings.weight",
        }
        for layer_id in range(len(self.model.layers)):
            p = f"model.layers.{layer_id}"
            c = f"h.{layer_id}"
            for norm in ("input_layernorm", "post_attention_layernorm"):
                mappings[f"{p}.{norm}.weight"] = f"{c}.{norm}.weight"
                mappings[f"{p}.{norm}.bias"] = f"{c}.{norm}.bias"
            attn_p, attn_c = f"{p}.self_attention", f"{c}.self_attention"
            mappings[f"{attn_p}.qkv_proj_weight"] = f"{attn_c}.query_key_value.weight"
            mappings[f"{attn_p}.qkv_proj_bias"] = f"{attn_c}.query_key_value.bias"
            mappings[f"{attn_p}.o_proj_weight"] = f"{attn_c}.dense.weight"
            mappings[f"{attn_p}.o_proj_bias"] = f"{attn_c}.dense.bias"
            mappings[f"{p}.mlp.up_proj_weight"] = f"{c}.mlp.dense_h_to_4h.weight"
            mappings[f"{p}.mlp.up_proj_bias"] = f"{c}.mlp.dense_h_to_4h.bias"
            mappings[f"{p}.mlp.down_proj_weight"] = f"{c}.mlp.dense_4h_to_h.weight"
            mappings[f"{p}.mlp.down_proj_bias"] = f"{c}.mlp.dense_4h_to_h.bias"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from the checkpoint.

        >>> PARALLELISM: Weight loaders handle TP sharding <<<
        <-- MODEL-SPECIFIC: Loaders build the augmented ALiBi QKV/O-proj tensors.
        """
        mappings = self.checkpoint_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)
