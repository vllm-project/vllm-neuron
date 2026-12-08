# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kimi-Linear Model
=================

<-- MODEL-SPECIFIC: Kimi-Linear-48B-A3B (``KimiLinearForCausalLM``).
Reference model: moonshotai/Kimi-Linear-48B-A3B-Base.

The model is a hybrid stack:

- KDA layers (Kimi delta attention). Each layer keeps a per-request state: a
  short-convolution window and a ``[d, d]`` delta-rule state for each head.
  The state lives in the recurrent cache of vLLM Neuron Model Runner V2: each
  KDA layer declares a ``RecurrentLayerSpec`` and reads and writes one state
  page per request with ``read_mamba_state_pages`` and
  ``write_mamba_state_pages``.
- MLA layers (multi-head latent attention, no RoPE). Each layer keeps a paged
  latent cache of ``kv_lora_rank + qk_rope_head_dim`` values for each token
  (512 latent + 64 key PE), declared as a key-only ``LayerSpec``.
- Layer 0 has a dense MLP. The other layers have a sigmoid-routed MoE with one
  shared expert.

>>> PARALLELISM <<<

- MLA heads and KDA heads are sharded across the TP group.
- With ``--enable-expert-parallel``, the routed experts use EP inside the TP
  group: each rank holds ``num_experts / EP`` experts. Without EP, each rank
  holds all experts with a TP-sharded intermediate dim.
- Each mixer and each MLP block ends with one float32 all-reduce. There is no
  sequence parallelism.

Kernels (each has a torch path, which CPU mode uses): ``NF.qkv_proj`` for the
fused input projections, ``NF.o_proj`` for the output projections, the KDA
recurrence kernel of ``kernels/kda_recurrent.py`` (``kda.py``), the nkilib
dense MLA latent attention kernel (``mla.py``), ``NF.mlp`` for the dense MLP
and the shared expert, and ``NF.moe_cte`` (prefill) and ``NF.moe_tkg``
(decode) for the routed experts.

The residual stream and the sublayer outputs stay in float32. Each norm gives
the model dtype to its sublayer, so the kernels get BF16 inputs.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Model-specific code.
"""

import logging

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    OProjAttentionLayout,
)
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.moe.moe_cte import _can_use_moe_cte_kernel
from vllm_neuron.functional.recurrent_state import (
    prepare_mamba_state_cache_access,
    read_mamba_state_pages,
    write_mamba_state_pages,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_ep_degree,
    get_neuron_ep_group,
    get_neuron_ep_rank,
    get_neuron_ep_tp_group,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import KimiLinearConfig, kda_recurrent_layer_spec, kda_state_layout
from .kda import kda_recurrent
from .mla import mla_dense_attention

logger = logging.getLogger(__name__)

# Parameters that the checkpoint stores in float32. The model keeps them in
# float32, so load_weights does not cast them to the model dtype.
_FP32_PARAM_SUFFIXES = ("A_log", "dt_bias", "e_score_correction_bias")

# The qkv_proj kernel takes a fused weight with a column count that is a
# multiple of this value. The model drops the output of the pad columns.
_QKV_COL_ALIGN = 8
# Token block size of the blockwise MoE prefill kernel (moe_cte).
_MOE_BLOCK_SIZE = 256
# The nkilib moe_cte shard_on_block kernel reads H in full 512-column tiles.
# Kimi-Linear has H 2304, so the last tile would read past the end of the
# tensor. The routed-expert weights get zero rows up to a multiple of 512.
_MOE_H_ALIGN = 512
# The MoE kernels need an expert intermediate dim for each rank that is a
# multiple of this value. Other dims run a dense torch path.
_MOE_KERNEL_I_ALIGN = 128

# The residual stream and each sublayer output stay in float32. A bf16
# residual rounds at each of the 54 residual additions.
_RESIDUAL_DTYPE = torch.float32


# =============================================================================
# Section 1: Helpers
# =============================================================================


def _tp_sum(group, partial: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Sum the rank partials of ``group`` in float32, then cast to ``dtype``.

    A bf16 all-reduce rounds the running sum to bf16 at each hop of the
    collective. The reference sums each row-parallel product in one float32
    accumulation, so the sum here is also float32 and rounds one time.

    Example:
        >>> import types
        >>> one_rank = types.SimpleNamespace(world_size=1)
        >>> _tp_sum(one_rank, torch.ones(2, dtype=torch.bfloat16), torch.bfloat16)
        tensor([1., 1.], dtype=torch.bfloat16)
    """
    total = partial.float()
    if group.world_size > 1:
        total = group.all_reduce(total)
    return total.to(dtype)


def _fused_projection(
    hidden_states: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Return ``hidden_states @ weight`` through ``NF.qkv_proj``."""
    return NF.qkv_proj(hidden=hidden_states.unsqueeze(0), qkv_weights=weight).squeeze(0)


def _output_projection(active: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return ``active @ weight`` through ``NF.o_proj``.

    ``active`` is ``[T, N * D]``. The function makes the ``[1, N, D, T]``
    layout that the kernel reads, with ``D`` = 128.
    """
    tokens, nd = active.shape
    d = min(128, nd)
    active4d = active.reshape(1, tokens, nd // d, d).permute(0, 2, 3, 1)
    out = NF.o_proj(active4d, weight, None, attention_layout=OProjAttentionLayout.BNdS)
    return out.reshape(tokens, -1)


def _aligned(width: int, align: int) -> int:
    return -(-width // align) * align


def validate_tp_size(config: KimiLinearConfig, tp_size: int, ep_degree: int) -> None:
    """Refuse a tensor-parallel or expert-parallel degree that does not shard the model.

    Raises:
        ValueError: A dimension does not divide by the degree.
    """
    checks = [
        ("num_attention_heads (MLA heads)", config.num_attention_heads, tp_size),
        ("linear_attn_config.num_heads (KDA heads)", config.kda_num_heads, tp_size),
        ("intermediate_size (dense MLP)", config.intermediate_size, tp_size),
        (
            "moe_intermediate_size * num_shared_experts (shared expert)",
            config.moe_intermediate_size * config.num_shared_experts,
            tp_size,
        ),
        ("vocab_size", config.vocab_size, tp_size),
        ("num_experts", config.num_experts, ep_degree),
    ]
    if ep_degree > tp_size or tp_size % ep_degree:
        raise ValueError(
            f"The EP degree {ep_degree} does not divide the tensor-parallel size "
            f"{tp_size}. Expert parallelism runs inside the TP group."
        )
    checks.append(
        (
            "moe_intermediate_size (routed experts)",
            config.moe_intermediate_size,
            tp_size // ep_degree,
        )
    )
    bad = [f"{name}={value}" for name, value, div in checks if value % div]
    if bad:
        raise ValueError(
            f"Tensor-parallel size {tp_size} with EP degree {ep_degree} does not "
            f"divide {', '.join(bad)}. Use a degree that divides each of them."
        )


# =============================================================================
# Section 2: RMS normalization
# <-- MODEL-SPECIFIC: the norm casts to the model dtype before the weight.
# =============================================================================


class KimiRMSNorm(nn.Module):
    """RMSNorm that gives the model dtype for each input dtype.

    For a BF16 input, the result is the same as the HF ``KimiLinearRMSNorm``.
    A float32 residual input also gives a BF16 result, so the sublayer kernels
    get BF16 inputs.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        normed = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * normed.to(self.weight.dtype)


# =============================================================================
# Section 3: MLA attention (absorbed latent form)
# =============================================================================


class KimiMLAAttention(nn.Module):
    """MLA attention in the absorbed latent form over the paged latent cache.

    <-- MODEL-SPECIFIC: no q LoRA, no RoPE (``mla_use_nope``), q head 192
    (nope 128 + pe 64), v head 128, latent 512.

    The loader folds ``W_UK`` into the query projection and ``W_UV`` into the
    output projection. One fused projection gives
    ``[q_lift (n * L) | q_pe (n * R) | latent (L) | k_pe (R)]``.

    Each step writes the cache entry ``[latent | k_pe]`` of each token, then
    each request attends to its own cache rows up to the position of each
    query. A prefill that starts after position 0 thus reads the cache of the
    earlier tokens.

    >>> PARALLELISM: Heads sharded across TP. The latent and k_pe columns are
    replicated. The output projection is row-parallel with one all-reduce. <<<
    """

    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.nope_dim = config.qk_nope_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.v_dim = config.v_head_dim
        self.latent_dim = config.kv_lora_rank
        self.entry_dim = self.latent_dim + self.rope_dim
        self.q_head_dim = self.nope_dim + self.rope_dim
        self.scaling = self.q_head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.heads_per_rank = self.num_heads // self.world_size

        n = self.heads_per_rank
        self.q_lift_cols = n * self.latent_dim
        self.q_pe_cols = n * self.rope_dim
        self.fused_cols = self.q_lift_cols + self.q_pe_cols + self.entry_dim
        self.fused_qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.fused_cols, dtype=self.dtype)
        )
        self.kv_a_layernorm = KimiRMSNorm(
            self.latent_dim, config.rms_norm_eps, self.dtype
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(n * self.latent_dim, self.hidden_size, dtype=self.dtype)
        )

        # Bound by bind_kv_cache: [num_blocks, 1, block_size, entry_dim].
        self.k_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        n = self.heads_per_rank
        hq = self.q_head_dim
        hkv = self.nope_dim + self.v_dim
        nope = self.nope_dim
        hidden = self.hidden_size
        latent = self.latent_dim
        dtype = self.dtype

        def fused_transform(slices, rank: int) -> torch.Tensor:
            # slices: [q_proj, kv_b_proj, kv_a_proj_with_mqa]
            q = slices[0][rank * n * hq : (rank + 1) * n * hq, :].float()
            q = q.reshape(n, hq, hidden)
            kv_b = slices[1][rank * n * hkv : (rank + 1) * n * hkv, :].float()
            w_uk = kv_b.reshape(n, hkv, latent)[:, :nope, :]
            # q_lift = (x @ Wq_nope^T) @ W_UK, so the folded weight is
            # Wq_nope^T @ W_UK for each head.
            q_lift_w = torch.einsum("ndh,ndl->hnl", q[:, :nope, :], w_uk)
            q_pe_w = q[:, nope:, :].permute(2, 0, 1)
            kv_a_w = slices[2][:].float().t()
            return torch.cat(
                [
                    q_lift_w.reshape(hidden, -1),
                    q_pe_w.reshape(hidden, -1),
                    kv_a_w,
                ],
                dim=1,
            ).to(dtype)

        def o_transform(slices, rank: int) -> torch.Tensor:
            # slices: [kv_b_proj, o_proj]
            kv_b = slices[0][rank * n * hkv : (rank + 1) * n * hkv, :].float()
            w_uv = kv_b.reshape(n, hkv, latent)[:, nope:, :]
            vd = hkv - nope
            w_o = slices[1][:, rank * n * vd : (rank + 1) * n * vd].float()
            w_o = w_o.reshape(hidden, n, vd)
            # out_h = latent_out_h @ W_UV_h^T, then o = sum_h out_h @ Wo_h^T.
            folded = torch.einsum("ndl,hnd->nlh", w_uv, w_o)
            return folded.reshape(n * latent, hidden).to(dtype)

        set_weight_loader(
            self.fused_qkv_weight, SafetensorsWeightLoader(transform=fused_transform)
        )
        set_weight_loader(
            self.o_proj_weight, SafetensorsWeightLoader(transform=o_transform)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Write the cache entries of this step and attend to each request's cache.

        Args:
            hidden_states: ``[T, H]`` normalized hidden states.
            positions: ``[T]`` int32 token positions.
            attn_metadata: Per-layer step metadata of the runner.
            valid: ``[T]`` bool, True for a real token.
        """
        if self.k_cache is None:
            raise RuntimeError(
                f"The latent cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache() before the forward."
            )
        meta = attn_metadata[self.layer_name]
        tokens = hidden_states.shape[0]
        n = self.heads_per_rank
        block_table = meta["block_table_tensor"]
        rows = block_table.shape[0]
        if tokens % rows:
            raise ValueError(
                f"The step has {tokens} tokens for {rows} requests. MLA needs the "
                "same padded length for each request. Speculative decoding is "
                "not supported for this model."
            )
        seq = tokens // rows

        fused = _fused_projection(hidden_states, self.fused_qkv_weight)
        q_lift, q_pe, latent, k_pe = torch.split(
            fused,
            [self.q_lift_cols, self.q_pe_cols, self.latent_dim, self.rope_dim],
            dim=-1,
        )
        q_lift = q_lift.reshape(tokens, n, self.latent_dim)
        q_pe = q_pe.reshape(tokens, n, self.rope_dim)
        latent = self.kv_a_layernorm(latent)

        # Step 1: Write the new cache entries. A pad slot goes to the null block.
        entry = torch.cat([latent, k_pe], dim=-1).to(self.k_cache.dtype)
        block_indices, position_indices = paged_slot_indices(
            meta["slot_mapping"], meta["block_size"], self.k_cache.shape[0]
        )
        head_indices = torch.zeros_like(block_indices)
        self.k_cache.index_put_((block_indices, head_indices, position_indices), entry)

        # Step 2: Each request reads its own blocks. A pad entry (-1) of the
        # block table reads the null block. The positions of a request are
        # consecutive from its first query, and the cache rows after its last
        # real token are set to zero in mla_dense_attention.
        num_valid = valid.reshape(rows, seq).to(torch.int32).sum(dim=1)
        outs = []
        for row in range(rows):
            lo = row * seq
            blocks = block_table[row].clamp(min=0)
            ctx = self.k_cache.index_select(0, blocks).reshape(-1, self.entry_dim)
            prior = positions[lo : lo + 1].reshape(1, 1).to(torch.int32)
            last = prior.reshape(1) + num_valid[row : row + 1] - 1
            outs.append(
                mla_dense_attention(
                    q_lift[lo : lo + seq],
                    q_pe[lo : lo + seq],
                    ctx[:, : self.latent_dim],
                    ctx[:, self.latent_dim :],
                    self.scaling,
                    prior,
                    last,
                )
            )
        attn = torch.cat(outs, dim=0) if rows > 1 else outs[0]
        # A pad token can read null-block rows. Its output is not used; set it
        # to zero so that no value that is not finite reaches the projection.
        attn = torch.where(valid.reshape(tokens, 1, 1), attn, torch.zeros_like(attn))

        out = _output_projection(
            attn.reshape(tokens, n * self.latent_dim).to(self.dtype),
            self.o_proj_weight,
        )
        return _tp_sum(self.tp_group, out, _RESIDUAL_DTYPE)


# =============================================================================
# Section 4: KDA attention (Kimi delta attention)
# =============================================================================


class KimiDeltaAttention(nn.Module):
    """KDA layer with a short convolution and an exact delta-rule recurrence.

    <-- MODEL-SPECIFIC: q/k/v short convolution (kernel 4, SiLU), per-channel
    log decay ``g = -exp(A_log) * softplus(f + dt_bias)``, write strength
    ``beta = sigmoid(b)``, L2-normed q and k, gated RMSNorm on the output.

    One fused projection gives ``[q | k | v | f_a | gate | b | pad]``. The
    loader folds the low-rank ``g_b @ g_a`` pair into one weight. The
    ``f_a`` part is the low-rank input of the decay gate. ``f_b`` applies
    after the fused projection in float32, see ``forward``.

    State (``config.kda_state_layout``, one page for each request, bound by
    ``bind_kv_cache``):

    - conv: the last ``K - 1`` inputs of the q, k and v convolutions,
      ``[K - 1, 3 * p]`` or ``[3 * p, K - 1]`` in the model dtype.
    - recurrent: ``[n, d, d]`` in float32.

    The step reads the page in ``recurrent_state_read_page_ids`` (zeros for a
    cold request) and writes the page in ``recurrent_state_write_page_ids``.
    A pad token gets zero gates and a zero input, so it does not change the
    state. A pad row writes the null page, which is discarded.

    >>> PARALLELISM: Heads sharded across TP. The output projection is
    row-parallel with one all-reduce. <<<
    """

    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.self_attn"
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_heads = config.kda_num_heads
        self.head_dim = config.kda_head_dim
        self.conv_size = config.kda_conv_size
        self.eps = config.rms_norm_eps

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.heads_per_rank = self.num_heads // self.world_size
        self.proj_per_rank = self.heads_per_rank * self.head_dim
        self.conv_dim = 3 * self.proj_per_rank

        p = self.proj_per_rank
        n = self.heads_per_rank
        # f_a_proj is [head_dim, H] and is not sharded. f_b_proj is
        # [num_heads * head_dim, head_dim] and is sharded by rows.
        self.f_rank = self.head_dim
        used = 4 * p + self.f_rank + n
        self.fused_cols = _aligned(used, _QKV_COL_ALIGN)
        self.fused_qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.fused_cols, dtype=self.dtype)
        )
        # [f_rank, p]: the checkpoint values of f_b_proj for this rank.
        self.f_b_weight = nn.Parameter(torch.empty(self.f_rank, p, dtype=self.dtype))
        # [conv_dim, K] depthwise weights in the order q | k | v.
        self.conv_weight = nn.Parameter(
            torch.empty(self.conv_dim, self.conv_size, dtype=self.dtype)
        )
        self.A_log = nn.Parameter(torch.empty(n, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(p, dtype=torch.float32))
        self.o_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.o_proj_weight = nn.Parameter(
            torch.empty(p, self.hidden_size, dtype=self.dtype)
        )

        # State geometry from the vLLM KDA calculator. The conv state shape
        # is [K - 1, conv_dim] or [conv_dim, K - 1]; the calculator decides.
        self.state_shapes, self.state_dtypes = kda_state_layout(config, self.world_size)
        conv_shape, rec_shape = self.state_shapes
        if sorted(conv_shape) != sorted((self.conv_dim, self.conv_size - 1)) or (
            rec_shape != (n, self.head_dim, self.head_dim)
        ):
            raise ValueError(
                f"The KDA state shapes {self.state_shapes} do not match {n} heads "
                f"of dim {self.head_dim} and a conv kernel of {self.conv_size}."
            )
        self.conv_channels_first = conv_shape[0] == self.conv_dim != conv_shape[1]

        # Bound by bind_kv_cache. The Model Runner V2 forward adapter finds the
        # recurrent cache owners by ``state_cache_bases``.
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        p = self.proj_per_rank
        n = self.heads_per_rank
        hidden = self.hidden_size
        r = self.f_rank
        pad = self.fused_cols - (4 * p + r + n)
        dtype = self.dtype

        def fused_transform(slices, rank: int) -> torch.Tensor:
            # slices: [q, k, v, f_a, g_a, g_b, b]
            rows = slice(rank * p, (rank + 1) * p)
            q = slices[0][rows, :].float()
            k = slices[1][rows, :].float()
            v = slices[2][rows, :].float()
            f_a = slices[3][:].float()
            if tuple(f_a.shape) != (r, hidden):
                raise ValueError(
                    f"f_a_proj has shape {tuple(f_a.shape)}. The expected shape is "
                    f"({r}, {hidden})."
                )
            g_w = slices[5][rows, :].float() @ slices[4][:].float()
            b = slices[6][rank * n : (rank + 1) * n, :].float()
            parts = [q, k, v, f_a, g_w, b]
            if pad:
                parts.append(torch.zeros(pad, hidden, dtype=torch.float32))
            return torch.cat(parts, dim=0).t().to(dtype)

        def f_b_transform(slices, rank: int) -> torch.Tensor:
            # slices: [f_b], [num_heads * head_dim, f_rank] -> [f_rank, p].
            return slices[0][rank * p : (rank + 1) * p, :].t()

        def conv_transform(slices, rank: int) -> torch.Tensor:
            # slices: [q_conv1d, k_conv1d, v_conv1d], each [D, 1, K] or [D, K].
            parts = [s[rank * p : (rank + 1) * p].reshape(p, -1) for s in slices]
            return torch.cat(parts, dim=0)

        def a_log_transform(slices, rank: int) -> torch.Tensor:
            # The checkpoint stores [1, 1, H, 1] or [H].
            return slices[0][:].float().reshape(-1)[rank * n : (rank + 1) * n]

        def dt_bias_transform(slices, rank: int) -> torch.Tensor:
            return slices[0][:].float().reshape(-1)[rank * p : (rank + 1) * p]

        def o_transform(slices, rank: int) -> torch.Tensor:
            return slices[0][:, rank * p : (rank + 1) * p].t()

        set_weight_loader(
            self.fused_qkv_weight, SafetensorsWeightLoader(transform=fused_transform)
        )
        set_weight_loader(
            self.f_b_weight, SafetensorsWeightLoader(transform=f_b_transform)
        )
        set_weight_loader(
            self.conv_weight, SafetensorsWeightLoader(transform=conv_transform)
        )
        set_weight_loader(
            self.A_log, SafetensorsWeightLoader(transform=a_log_transform)
        )
        set_weight_loader(
            self.dt_bias, SafetensorsWeightLoader(transform=dt_bias_transform)
        )
        set_weight_loader(
            self.o_proj_weight, SafetensorsWeightLoader(transform=o_transform)
        )

    # -- Recurrent state ------------------------------------------------------

    def _read_state(self, meta: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(conv [R, K - 1, C], recurrent [R, n, d, d])`` in float32.

        A cold or pad row reads zeros.
        """
        conv, rec = read_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_read_page_ids"].to(torch.int32),
            cold=meta["recurrent_state_cold"],
        )
        if self.conv_channels_first:
            conv = conv.transpose(1, 2)
        return conv.float(), rec.float()

    def _write_state(self, meta: dict, conv: torch.Tensor, rec: torch.Tensor) -> None:
        """Write the new state of each row to its write page. Page 0 is discarded.

        ``conv`` is ``[R, K - 1, C]``.
        """
        if self.conv_channels_first:
            conv = conv.transpose(1, 2)
        write_mamba_state_pages(
            self.state_cache_bases,
            self.state_cache_layout,
            meta["recurrent_state_write_page_ids"].to(torch.int32),
            (
                conv.to(self.state_dtypes[0]).contiguous(),
                rec.to(self.state_dtypes[1]).contiguous(),
            ),
        )

    # -- Forward --------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Mix the tokens of each request with the KDA recurrence.

        Args:
            hidden_states: ``[T, H]`` normalized hidden states.
            attn_metadata: Per-layer step metadata of the runner.
            valid: ``[T]`` bool, True for a real token. The runner puts the
                pad tokens of a request after its real tokens.
            is_prefill: True for a prefill step.
        """
        if not self.state_cache_bases:
            raise RuntimeError(
                f"The recurrent state of {self.layer_name} is not bound. Call "
                "bind_kv_cache() before the forward."
            )
        meta = attn_metadata[self.layer_name]
        tokens = hidden_states.shape[0]
        rows = meta["recurrent_state_read_page_ids"].shape[0]
        if tokens % rows or (not is_prefill and tokens != rows):
            raise ValueError(
                f"The step has {tokens} tokens for {rows} requests. KDA needs the "
                "same padded length for each request, and one token for each "
                "request in decode. Speculative decoding is not supported for "
                "this model."
            )
        seq = tokens // rows
        n = self.heads_per_rank
        d = self.head_dim
        p = self.proj_per_rank
        r = self.f_rank
        km1 = self.conv_size - 1
        device = hidden_states.device
        token_mask = valid.reshape(tokens, 1)

        fused = _fused_projection(hidden_states, self.fused_qkv_weight)
        # A pad token gets a zero convolution input, so its outputs stay finite.
        qkv = torch.where(token_mask, fused[:, : 3 * p].float(), 0.0)
        f_low = fused[:, 3 * p : 3 * p + r].float()
        gate = fused[:, 3 * p + r : 4 * p + r].float()
        b = fused[:, 4 * p + r : 4 * p + r + n].float()
        # Apply f_b in float32 to the low-rank f_a output: [T, d] @ [d, p] for
        # each rank. A folded bf16 weight f_b @ f_a would add one fixed rounding
        # error to f for each token, and the decay exp(g) multiplies the state
        # at each token, so the error would add up over the prefill.
        f = f_low @ self.f_b_weight.float()

        conv_prev, rec_prev = self._read_state(meta)
        conv_w = self.conv_weight.float()  # [conv_dim, K]
        if is_prefill:
            conv_rows, new_conv_rows = [], []
            num_valid = valid.reshape(rows, seq).to(torch.long).sum(dim=1)
            window_offsets = torch.arange(km1, device=device)
            for row in range(rows):
                x = qkv[row * seq : (row + 1) * seq]
                padded = torch.cat([conv_prev[row], x], dim=0)  # [K - 1 + S, C]
                conv_rows.append(
                    sum(
                        padded[j : j + seq] * conv_w[:, j]
                        for j in range(self.conv_size)
                    )
                )
                # The new window is the last K - 1 inputs up to the last real
                # token, also from the previous window for a short chunk.
                window_idx = num_valid[row] + window_offsets
                new_conv_rows.append(padded.index_select(0, window_idx))
            conv_out = torch.cat(conv_rows, dim=0) if rows > 1 else conv_rows[0]
            new_conv = torch.stack(new_conv_rows, dim=0)
        else:
            window = torch.cat([conv_prev, qkv.unsqueeze(1)], dim=1)  # [R, K, C]
            conv_out = (window * conv_w.t().unsqueeze(0)).sum(dim=1)
            new_conv = window[:, 1:]

        conv_out = F.silu(conv_out)
        q, k, v = conv_out.split(p, dim=-1)

        g = -torch.exp(self.A_log.float()).repeat_interleave(d) * F.softplus(
            f + self.dt_bias.float()
        )
        beta = torch.sigmoid(b)
        # A pad token must not change the state: exp(0) keeps it, and beta 0
        # writes nothing.
        g = torch.where(token_mask, g, 0.0)
        beta = torch.where(token_mask, beta, 0.0)

        q = q.reshape(tokens, n, d)
        k = k.reshape(tokens, n, d)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (d**-0.5)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        v = v.reshape(tokens, n, d)
        g = g.reshape(tokens, n, d)
        beta = beta.reshape(tokens, n)

        if is_prefill:
            out_rows, rec_rows = [], []
            for row in range(rows):
                sl = slice(row * seq, (row + 1) * seq)
                # [n, S, d] for one request.
                out_r, rec_r = kda_recurrent(
                    q[sl].transpose(0, 1),
                    k[sl].transpose(0, 1),
                    v[sl].transpose(0, 1),
                    g[sl].transpose(0, 1),
                    beta[sl].transpose(0, 1),
                    rec_prev[row],
                )
                out_rows.append(out_r.transpose(0, 1))
                rec_rows.append(rec_r)
            out = torch.cat(out_rows, dim=0) if rows > 1 else out_rows[0]
            rec_out = torch.stack(rec_rows, dim=0)
        else:
            # [R * n, 1, d]: each head of each request is one sequence.
            out, rec_out = kda_recurrent(
                q.reshape(tokens * n, 1, d),
                k.reshape(tokens * n, 1, d),
                v.reshape(tokens * n, 1, d),
                g.reshape(tokens * n, 1, d),
                beta.reshape(tokens * n, 1),
                rec_prev.reshape(tokens * n, d, d),
            )
            out = out.reshape(tokens, n, d)
            rec_out = rec_out.reshape(tokens, n, d, d)

        self._write_state(meta, new_conv, rec_out)

        # Gated RMSNorm: rmsnorm(o) * w * sigmoid(gate).
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * self.o_norm_weight.float()
        out = out * torch.sigmoid(gate.reshape(tokens, n, d))
        out = torch.where(token_mask.reshape(tokens, 1, 1), out, 0.0)

        out = _output_projection(
            out.reshape(tokens, p).to(self.dtype), self.o_proj_weight
        )
        return _tp_sum(self.tp_group, out, _RESIDUAL_DTYPE)


# =============================================================================
# Section 5: Dense MLP (layer 0 and the shared expert)
# =============================================================================


class KimiMLP(nn.Module):
    """SiLU-gated dense MLP.

    >>> PARALLELISM: Intermediate dim sharded across TP. The caller sums the
    rank partials. <<<
    """

    def __init__(self, config: KimiLinearConfig, intermediate_size: int):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.intermediate_size_per_rank = intermediate_size // self.world_size
        h = config.hidden_size
        i = self.intermediate_size_per_rank
        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(i, h, dtype=dtype))

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=i,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=i,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def partial(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the rank-partial output before the all-reduce."""
        return NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _tp_sum(self.tp_group, self.partial(hidden_states), _RESIDUAL_DTYPE)


# =============================================================================
# Section 6: MoE (sigmoid router with a selection bias, one shared expert)
# =============================================================================


class KimiSparseMoE(nn.Module):
    """Routed experts plus the shared expert.

    <-- MODEL-SPECIFIC: sigmoid router. The top-k selection uses the biased
    scores ``sigmoid(logits) + e_score_correction_bias``, and the weights use
    the unbiased scores ``sigmoid(logits)`` of the selected experts, as the
    transformers ``KimiLinearTopkRouter`` and the vLLM grouped top-k do.
    Renormalize with ``sum + 1e-20``, then scale by ``routed_scaling_factor``.

    >>> PARALLELISM: With EP, each rank holds its local experts, and the EP-TP
    sub-group shards their intermediate dim. Without EP, each rank holds all
    experts with a TP-sharded intermediate dim. The shared expert is
    TP-sharded. The routed and shared partials share one float32
    all-reduce. <<<

    Paths:
    - Expert intermediate dim per rank a multiple of 128 (for example EP 16 at
      TP 16): prefill ``NF.build_blockwise_mapping`` -> ``NF.moe_cte``
      (shard_on_block); decode ``NF.moe_tkg`` (all experts).
    - Other dims (for example TP 16 without EP, 64 per rank): a dense torch
      path over all local experts.
    """

    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: EP degree and the EP-TP sub-group <<<
        self.ep_degree = get_neuron_ep_degree()
        if self.ep_degree > 1:
            self.ep_rank = get_neuron_ep_rank()
            self.ep_tp_group = get_neuron_ep_tp_group()
        else:
            self.ep_rank = 0
            self.ep_tp_group = self.tp_group
        self.tp_degree = self.ep_tp_group.world_size
        self.ep_tp_rank = self.ep_tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_token
        self.routed_scaling_factor = config.routed_scaling_factor
        self.renormalize = config.moe_renormalize
        self.num_local_experts = self.num_experts // self.ep_degree
        self.intermediate_size_per_rank = config.moe_intermediate_size // self.tp_degree
        self.use_kernels = self.intermediate_size_per_rank % _MOE_KERNEL_I_ALIGN == 0

        dtype = config.torch_dtype
        h = self.hidden_size
        # The routed-expert weights use the padded H. The padded rows of
        # gate_up and the padded columns of down are zero.
        self.expert_hidden_size = _aligned(h, _MOE_H_ALIGN)
        e_l = self.num_local_experts
        i = self.intermediate_size_per_rank
        # >>> PARALLELISM: Router replicated on all ranks <<<
        self.gate_weight = nn.Parameter(torch.empty(self.num_experts, h, dtype=dtype))
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(e_l, self.expert_hidden_size, 2, i, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(e_l, i, self.expert_hidden_size, dtype=dtype)
        )

        self.shared_experts = KimiMLP(
            config, config.moe_intermediate_size * config.num_shared_experts
        )

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        e_lo = self.ep_rank * self.num_local_experts
        e_hi = e_lo + self.num_local_experts
        i = self.intermediate_size_per_rank
        i_lo = self.ep_tp_rank * i
        i_hi = i_lo + i
        h_extra = self.expert_hidden_size - self.hidden_size

        def gate_up_transform(slices, rank: int) -> torch.Tensor:
            # slices: [w1_0, w3_0, w1_1, w3_1, ...], each [I, H].
            experts = []
            for e in range(e_lo, e_hi):
                w1 = slices[2 * e][i_lo:i_hi, :]
                w3 = slices[2 * e + 1][i_lo:i_hi, :]
                experts.append(torch.stack([w1.t(), w3.t()], dim=1))
            # [E, H, 2, I] -> [E, H_pad, 2, I] with zero rows.
            return F.pad(torch.stack(experts, dim=0), (0, 0, 0, 0, 0, h_extra))

        def down_transform(slices, rank: int) -> torch.Tensor:
            # slices: [w2_0, w2_1, ...], each [H, I].
            # [E, I, H] -> [E, I, H_pad] with zero columns.
            return F.pad(
                torch.stack(
                    [slices[e][:, i_lo:i_hi].t() for e in range(e_lo, e_hi)], dim=0
                ),
                (0, h_extra),
            )

        def bias_transform(slices, rank: int) -> torch.Tensor:
            return slices[0][:].float()

        set_weight_loader(
            self.gate_up_proj_weight,
            SafetensorsWeightLoader(transform=gate_up_transform),
        )
        set_weight_loader(
            self.down_proj_weight, SafetensorsWeightLoader(transform=down_transform)
        )
        set_weight_loader(
            self.e_score_correction_bias,
            SafetensorsWeightLoader(transform=bias_transform),
        )

    # -- Router ---------------------------------------------------------------

    def _route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(topk_idx [T, K], dense affinities [T, E] fp32)``.

        The router runs in float32 on ``[T, E]`` logits, as the reference does.
        """
        logits = F.linear(hidden_states.float(), self.gate_weight.float())
        scores = torch.sigmoid(logits)
        choice = scores + self.e_score_correction_bias.float()
        topk_idx = torch.topk(choice, self.top_k, dim=-1).indices
        topk_weight = scores.gather(1, topk_idx)
        if self.top_k > 1 and self.renormalize:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        affinities = torch.zeros_like(scores).scatter(1, topk_idx, topk_weight)
        return topk_idx, affinities

    def _ep_rank_tensor(self) -> torch.Tensor:
        """Return the EP rank as a ``[1, 1]`` int32 runtime tensor.

        >>> PARALLELISM: SPMD <<< Read the rank from the stamped rank tensor
        of the EP group. A Python int gives one graph for each rank.
        """
        return get_neuron_ep_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)

    def _local_affinities(self, affinities: torch.Tensor) -> torch.Tensor:
        """Keep the affinity columns of this rank's experts."""
        if self.ep_degree == 1:
            return affinities
        local = (
            torch.arange(
                self.num_local_experts, device=affinities.device, dtype=torch.int32
            )
            + self._ep_rank_tensor().reshape(1) * self.num_local_experts
        )
        return NF.get_local_expert_affinities(affinities, local)

    # -- Routed experts -------------------------------------------------------

    def _pad_expert_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Pad ``[T, H]`` to ``[T, H_pad]`` with zeros for the expert weights."""
        h_extra = self.expert_hidden_size - self.hidden_size
        if h_extra == 0:
            return hidden_states
        return F.pad(hidden_states, (0, h_extra))

    def _unpad_expert_output(self, output: torch.Tensor) -> torch.Tensor:
        """Remove the padded H columns, which are zero.

        Return a contiguous tensor: the CPU all-reduce reads the raw buffer, so
        a strided column slice would give a wrong sum.
        """
        if self.expert_hidden_size == self.hidden_size:
            return output
        return output[:, : self.hidden_size].contiguous()

    def _routed_dense(self, x: torch.Tensor, affinities: torch.Tensor) -> torch.Tensor:
        """Run all local experts as dense matmuls in float32 (the torch path).

        An expert that the router does not select gets weight 0.
        """
        local = self._local_affinities(affinities)  # [T, E_L]
        w = self.gate_up_proj_weight.float()  # [E_L, H_pad, 2, I]
        gate = torch.einsum("th,ehi->tei", x.float(), w[:, :, 0, :])
        up = torch.einsum("th,ehi->tei", x.float(), w[:, :, 1, :])
        act = F.silu(gate) * up * local.unsqueeze(-1)
        return torch.einsum("tei,eih->th", act, self.down_proj_weight.float())

    def _routed_prefill(
        self, x: torch.Tensor, affinities: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Run the local experts with the blockwise moe_cte kernel."""
        local = self._local_affinities(affinities)
        use_kernel = _can_use_moe_cte_kernel(
            MoECTEImplementation.shard_on_block,
            x,
            self.gate_up_proj_weight,
            None,
            None,
        )
        # Give the kernel a float32 input. The kernel output dtype follows the
        # input, so each expert output and the reduce stay in float32. The
        # kernel casts the input back to bf16 on load, which is exact, and the
        # matmuls stay in bf16. The torch path keeps the model dtype, because
        # its einsum needs one dtype.
        moe_hidden = x.float() if use_kernel else x
        (
            affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=local,
            num_local_experts=self.num_local_experts,
            num_experts_per_token=self.top_k,
            block_size=_MOE_BLOCK_SIZE,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=valid,
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=moe_hidden,
            expert_affinities_masked=affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=_MOE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

    def _routed_decode(
        self, x: torch.Tensor, topk_idx: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Run the local experts with the all-expert moe_tkg kernel.

        The kernel reads the ``[T, E]`` affinities in the I/O dtype and slices
        them to the local experts with ``rank_id``.
        """
        return NF.moe_tkg(
            hidden_input=x,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            expert_affinities=affinities.to(x.dtype),
            expert_index=topk_idx.to(torch.int32),
            is_all_expert=True,
            rank_id=self._ep_rank_tensor()
            if self.ep_degree > 1
            else torch.zeros(1, 1, dtype=torch.int32, device=x.device),
            mask_unselected_experts=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
        )

    def forward(
        self, hidden_states: torch.Tensor, valid: torch.Tensor, is_prefill: bool
    ) -> torch.Tensor:
        topk_idx, affinities = self._route(hidden_states)
        x = self._pad_expert_hidden(hidden_states)
        if not self.use_kernels:
            routed = self._routed_dense(x, affinities)
        elif is_prefill:
            routed = self._routed_prefill(x, affinities, valid)
        elif can_run_kernel(x) and self.down_proj_weight.dtype == torch.bfloat16:
            routed = self._routed_decode(x, topk_idx, affinities)
        else:
            routed = self._routed_dense(x, affinities)
        routed = self._unpad_expert_output(routed)
        shared = self.shared_experts.partial(hidden_states)

        # Both outputs are rank partials of the TP group. Sum them in float32
        # with one all-reduce (see _tp_sum).
        return _tp_sum(self.tp_group, routed.float() + shared.float(), _RESIDUAL_DTYPE)


# =============================================================================
# Section 7: Decoder layer and backbone
# =============================================================================


class KimiDecoderLayer(nn.Module):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.is_kda = config.is_kda_layer(layer_idx)
        if self.is_kda:
            self.self_attn = KimiDeltaAttention(config, layer_idx)
        else:
            self.self_attn = KimiMLAAttention(config, layer_idx)
        if config.is_moe_layer(layer_idx):
            self.block_sparse_moe = KimiSparseMoE(config)
            self.mlp = None
        else:
            self.block_sparse_moe = None
            self.mlp = KimiMLP(config, config.intermediate_size)
        self.input_layernorm = KimiRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = KimiRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        # The residual and the sublayer outputs are _RESIDUAL_DTYPE. The norms
        # give the model dtype to the sublayers.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.is_kda:
            hidden_states = self.self_attn(
                hidden_states, attn_metadata, valid, is_prefill
            )
        else:
            hidden_states = self.self_attn(
                hidden_states, positions, attn_metadata, valid
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.block_sparse_moe is None:
            hidden_states = self.mlp(hidden_states)
        else:
            hidden_states = self.block_sparse_moe(hidden_states, valid, is_prefill)
        return residual + hidden_states


def layer_weight_mappings(
    layer: KimiDecoderLayer, param_prefix: str, hf_prefix: str
) -> dict[str, str | list[str]]:
    """<-- MODEL-SPECIFIC: map the parameters of one decoder layer to HF keys.

    Args:
        layer: The decoder layer.
        param_prefix: Prefix of the parameter names, for example
            ``"model.layers.3"``.
        hf_prefix: Prefix of the checkpoint keys, for example
            ``"model.layers.3"``.

    Returns:
        A dict from the parameter name to one checkpoint key or a list of keys.
    """
    mappings: dict[str, str | list[str]] = {}
    attn = f"{param_prefix}.self_attn"
    hf_attn = f"{hf_prefix}.self_attn"
    for norm in ("input_layernorm", "post_attention_layernorm"):
        mappings[f"{param_prefix}.{norm}.weight"] = f"{hf_prefix}.{norm}.weight"
    if layer.is_kda:
        mappings[f"{attn}.fused_qkv_weight"] = [
            f"{hf_attn}.{name}.weight"
            for name in (
                "q_proj",
                "k_proj",
                "v_proj",
                "f_a_proj",
                "g_a_proj",
                "g_b_proj",
                "b_proj",
            )
        ]
        mappings[f"{attn}.f_b_weight"] = f"{hf_attn}.f_b_proj.weight"
        mappings[f"{attn}.conv_weight"] = [
            f"{hf_attn}.{name}.weight" for name in ("q_conv1d", "k_conv1d", "v_conv1d")
        ]
        mappings[f"{attn}.A_log"] = f"{hf_attn}.A_log"
        mappings[f"{attn}.dt_bias"] = f"{hf_attn}.dt_bias"
        mappings[f"{attn}.o_norm_weight"] = f"{hf_attn}.o_norm.weight"
        mappings[f"{attn}.o_proj_weight"] = f"{hf_attn}.o_proj.weight"
    else:
        mappings[f"{attn}.fused_qkv_weight"] = [
            f"{hf_attn}.q_proj.weight",
            f"{hf_attn}.kv_b_proj.weight",
            f"{hf_attn}.kv_a_proj_with_mqa.weight",
        ]
        mappings[f"{attn}.kv_a_layernorm.weight"] = f"{hf_attn}.kv_a_layernorm.weight"
        mappings[f"{attn}.o_proj_weight"] = [
            f"{hf_attn}.kv_b_proj.weight",
            f"{hf_attn}.o_proj.weight",
        ]

    if layer.block_sparse_moe is not None:
        moe = f"{param_prefix}.block_sparse_moe"
        hf_moe = f"{hf_prefix}.block_sparse_moe"
        num_experts = layer.block_sparse_moe.num_experts
        mappings[f"{moe}.gate_weight"] = f"{hf_moe}.gate.weight"
        mappings[f"{moe}.e_score_correction_bias"] = (
            f"{hf_moe}.gate.e_score_correction_bias"
        )
        gate_up_keys = []
        for e in range(num_experts):
            gate_up_keys.append(f"{hf_moe}.experts.{e}.w1.weight")
            gate_up_keys.append(f"{hf_moe}.experts.{e}.w3.weight")
        mappings[f"{moe}.gate_up_proj_weight"] = gate_up_keys
        mappings[f"{moe}.down_proj_weight"] = [
            f"{hf_moe}.experts.{e}.w2.weight" for e in range(num_experts)
        ]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{moe}.shared_experts.{proj}_weight"] = (
                f"{hf_moe}.shared_experts.{proj}.weight"
            )
    else:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{param_prefix}.mlp.{proj}_weight"] = (
                f"{hf_prefix}.mlp.{proj}.weight"
            )
    return mappings


def cast_loaded_weights(
    state_dict: dict[str, torch.Tensor], dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Cast loaded tensors to the parameter dtypes of Kimi-Linear.

    The parameters in ``_FP32_PARAM_SUFFIXES`` keep float32. Each other tensor
    gets ``dtype``.
    """
    for name, tensor in state_dict.items():
        want = torch.float32 if name.endswith(_FP32_PARAM_SUFFIXES) else dtype
        if tensor.dtype != want:
            state_dict[name] = tensor.to(want)
    return state_dict


class KimiLinearModel(nn.Module):
    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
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
        self.layers = nn.ModuleList(
            [
                KimiDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = KimiRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        valid: torch.Tensor,
        is_prefill: bool,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )
        # The residual stream is float32. self.norm gives the model dtype to
        # the LM head.
        hidden_states = hidden_states.to(_RESIDUAL_DTYPE)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, attn_metadata, valid, is_prefill
            )
        return self.norm(hidden_states)


# =============================================================================
# Section 8: LM head, cache declaration and weight loading
# =============================================================================


class KimiLinearForCausalLM(nn.Module):
    """Kimi-Linear with a column-parallel LM head.

    <-- MODEL-SPECIFIC: untied LM head. KDA layers declare a recurrent state
    and MLA layers declare a key-only latent cache.
    """

    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        validate_tp_size(config, self.world_size, get_neuron_ep_degree())

        self.model = KimiLinearModel(config)
        # The recurrent groups have no KV slots, so the step reads the token
        # slots of the first MLA layer to tell real tokens from pad tokens.
        self.metadata_layer_name = f"layers.{config.mla_layer_ids[0]}.self_attn"

        neuron_config = config.neuron_config
        self.on_device_sampling_config = (
            neuron_config.on_device_sampling_config if neuron_config else None
        )
        debug_logits_enabled = (
            neuron_config is not None and neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            neuron_config is not None and neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: Column-parallel LM head <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None):
        return cls(KimiLinearConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if spec_decode_metadata is not None:
            raise ValueError(
                "Speculative decoding is not supported for Kimi-Linear. Remove "
                "the speculative config."
            )
        positions = positions.to(torch.int32)
        meta = attn_metadata[self.metadata_layer_name]
        max_query_len = meta["max_query_len"]
        is_prefill = max_query_len > meta["decode_token_threshold"]
        # A real token has a KV slot in a real block (block id >= 1). The
        # runner maps a pad token to the null block 0.
        valid = meta["slot_mapping"] >= meta["block_size"]

        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata,
            valid,
            is_prefill,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
        )

        # One-token decode is row-aligned, so the gather is skipped.
        if (
            not is_prefill
            and sampling_positions is not None
            and hidden_states.shape[0] == sampling_positions.shape[0]
        ):
            hidden_states_for_logits = hidden_states
        else:
            hidden_states_for_logits = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )

        logits = self.lm_head(hidden_states_for_logits)
        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    # -- KV cache and recurrent state ----------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Return a recurrent layer for each KDA layer and a key-only layer for each MLA layer."""
        layers = []
        for layer in self.model.layers:
            mixer = layer.self_attn
            if layer.is_kda:
                layers.append(
                    kda_recurrent_layer_spec(
                        mixer.layer_name, self.config, self.world_size
                    )
                )
            else:
                layers.append(
                    LayerSpec(
                        name=mixer.layer_name,
                        num_kv_heads=1,
                        head_size=mixer.entry_dim,
                        dtype=self.config.torch_dtype,
                        key_only=True,
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the latent caches of the MLA layers and the state pages of the KDA layers."""
        for layer in self.model.layers:
            mixer = layer.self_attn
            name = mixer.layer_name
            if name not in kv_caches:
                raise KeyError(f"KV cache for layer {name} is not initialized.")
            views = kv_caches[name]
            if not layer.is_kda:
                if len(views) != 1 or views[0].ndim != 4:
                    raise ValueError(
                        f"The cache of {name} has {len(views)} tensors. Give one "
                        "[blocks, 1, block_size, entry] key-only cache."
                    )
                mixer.k_cache = views[0]
                continue
            if len(views) != len(mixer.state_shapes):
                raise ValueError(
                    f"The cache of {name} has {len(views)} state views. Give "
                    f"{len(mixer.state_shapes)} views (conv, recurrent)."
                )
            for view, shape, dtype in zip(
                views, mixer.state_shapes, mixer.state_dtypes, strict=True
            ):
                if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                    raise ValueError(
                        f"The state view of {name} has the shape "
                        f"{tuple(view.shape[1:])} {view.dtype}. Use {tuple(shape)} "
                        f"{dtype}."
                    )
            bases, layout = prepare_mamba_state_cache_access(views)
            mixer.state_cache_bases = tuple(bases)
            mixer.state_cache_layout = layout

    # -- Weight loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str | list[str]]:
        """<-- MODEL-SPECIFIC: Kimi-Linear HF key to parameter mappings."""
        mappings: dict[str, str | list[str]] = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.norm.weight": "model.norm.weight",
            "lm_head.weight": "lm_head.weight",
        }
        for i, layer in enumerate(self.model.layers):
            mappings.update(
                layer_weight_mappings(layer, f"model.layers.{i}", f"model.layers.{i}")
            )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the TP and EP shard of each weight from the Kimi-Linear checkpoint.

        The float32 parameters (``A_log``, ``dt_bias``,
        ``e_score_correction_bias``) keep float32. Each other parameter is cast
        to the model dtype.

        Raises:
            RuntimeError: A parameter did not load.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        state = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict
        cast_loaded_weights(state, self.config.torch_dtype)
        self.load_state_dict(state, strict=False, assign=True)
        missing = [
            name
            for name, param in self.named_parameters()
            if name not in state or param.is_meta
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters did not load, for example "
                f"{missing[:4]}. Make sure that the checkpoint is complete."
            )

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Index the checkpoint for the CPU compile path. Read no weights."""
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
