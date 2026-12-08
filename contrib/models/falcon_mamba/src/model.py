# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
FalconMamba Implementation
==========================

Implementation of FalconMamba (``FalconMambaForCausalLM``, for example
tiiuae/falcon-mamba-7b) for the native Neuron route.

FalconMamba is a Mamba-1 model without attention. Each layer applies an
RMSNorm and a selective state space mixer, and adds a float32 residual:

    in_proj -> [x | z]
    x -> causal depthwise conv (K taps, bias) -> SiLU
    x_proj(x) -> [dt | B | C], each with a weightless RMSNorm
    dt -> dt_proj (+ bias) -> softplus
    y = selective_scan(x, dt, A, B, C) + D * x
    out_proj(y * SiLU(z))

The mixer keeps two recurrent states for each request:

- The conv state: the last ``conv_kernel - 1`` mixer inputs before the
  convolution.
- The SSM state: the float32 state of the selective scan, with the shape
  [channels, state_size].

PRECISION:
  The serving dtype is BF16. The mixer rounds to BF16 at the points where the
  HF ``FalconMambaMixer`` in BF16 rounds: the in_proj, conv, x_proj, norm,
  dt_proj, time step and out_proj outputs, and the scan state before the
  contraction with C. A matmul sums in float32 and rounds one time. A
  row-parallel projection sums its partial products and its all-reduce in
  float32, then rounds one time, as one unsharded matmul does. The scan, the
  softplus and the norms compute in float32, as HF does.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    FalconMamba-specific code.

PARALLELISM SHARDING (tensor parallel):
  in_proj    column parallel. The x half and the z half are each sharded.
  conv1d     sharded on the channel dimension.
  x_proj     row parallel, then all-reduce. Each rank gets the full dt/B/C.
  dt_proj    column parallel on the channel dimension.
  A, D       sharded on the channel dimension.
  out_proj   row parallel, then all-reduce.
  embedding  vocab sharded. lm_head is vocab sharded.

STATE CONTRACT (see ``state_cache.py``):
  - Each mixer declares one paged cache (``LayerSpec``). The state of a
    request is in the first block of the request.
  - A prefill step has one request. A prefill that starts at position 0
    starts from a zero state. A prefill that starts later (the next chunk of
    a chunked prefill) continues from the state in the cache.
  - Right padding: a padding token has slot -1 or a slot in the null block 0.
    The mixer sets dt to 0 at a padding token, so the state does not change,
    and the mixer output is 0 there.
  - A decode token at position 0 is the first token of a new request. The
    mixer starts it from a zero state.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed._functional_collectives import all_reduce
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import FalconMambaConfig
from .mamba_ops import (
    exp_nonpositive,
    linear_recurrence,
    scan_operands,
    time_step_softplus,
)
from .state_cache import (
    STATE_BLOCK_SIZE,
    STATE_HEAD_SIZE,
    read_state,
    state_block_ids,
    state_cache_heads,
    write_state,
)


def mixer_layer_name(layer_idx: int) -> str:
    """Return the cache layer name of the mixer in layer ``layer_idx``."""
    return f"backbone.layers.{layer_idx}.mixer"


# =============================================================================
# Section 1: RMS Normalization
# <-- MODEL-SPECIFIC: HF FalconMambaRMSNorm and FalconMambaWeightlessRMSNorm
# =============================================================================


class FalconMambaRMSNorm(nn.Module):
    """RMSNorm with the HF FalconMamba precision.

    The normalization uses float32. The result goes back to the input dtype
    before the multiplication with the weight. A float32 input (the residual
    stream before ``norm_f``) gives a float32 output.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        variance = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * h.to(input_dtype)


def weightless_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize the last dimension in float32 and round to the dtype of ``x``.

    Example:
        >>> x = torch.tensor([[3.0, 4.0]])
        >>> weightless_rms_norm(x, 0.0)
        tensor([[0.8485, 1.1314]])
    """
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return h.to(x.dtype)


# =============================================================================
# Section 2: FalconMamba mixer
# =============================================================================


class FalconMambaMixer(nn.Module):
    """FalconMamba selective state space mixer with its state in a paged cache.

    >>> PARALLELISM: channels (intermediate_size) are sharded over TP <<<
    """

    def __init__(self, config: FalconMambaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_name = mixer_layer_name(layer_idx)
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"intermediate_size {config.intermediate_size} is not divisible "
                f"by the tensor parallel size {self.world_size}. Use a tensor "
                "parallel size that divides intermediate_size."
            )
        if config.use_bias:
            raise NotImplementedError(
                "use_bias=True is not supported. The in_proj and out_proj "
                "projections of this implementation have no bias."
            )
        if config.hidden_act != "silu":
            raise NotImplementedError(
                f"hidden_act {config.hidden_act!r} is not supported. "
                "This implementation supports silu only."
            )

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.channels_per_rank = config.intermediate_size // self.world_size
        self.state_size = config.state_size
        self.conv_kernel = config.conv_kernel
        self.time_step_rank = config.time_step_rank
        self.rms_eps = config.mixer_rms_eps
        self.cache_heads = state_cache_heads(
            self.channels_per_rank, self.state_size, self.conv_kernel
        )

        c = self.channels_per_rank
        dtype = self.dtype

        # <-- MODEL-SPECIFIC: in_proj gives [x | z]. Each rank holds its slice of
        # x and its slice of z, stacked as [x_r | z_r].
        self.in_proj_weight = nn.Parameter(
            torch.empty(2 * c, self.hidden_size, dtype=dtype)
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(c, 1, self.conv_kernel, dtype=dtype)
        )
        self.conv1d_bias = (
            nn.Parameter(torch.zeros(c, dtype=dtype)) if config.use_conv_bias else None
        )
        # >>> PARALLELISM: row parallel x_proj. The all-reduce gives the full
        # dt/B/C on each rank. <<<
        self.x_proj = neuron_nn.RowParallelLinear(
            config.intermediate_size,
            self.time_step_rank + 2 * self.state_size,
            bias=False,
            dtype=dtype,
            tp_group=self.tp_group.device_group,
        )
        self.dt_proj_weight = nn.Parameter(
            torch.empty(c, self.time_step_rank, dtype=dtype)
        )
        self.dt_proj_bias = nn.Parameter(torch.zeros(c, dtype=dtype))
        # A = -exp(A_log) in float32. The loader computes it on the host from
        # A_log in the serving dtype, as HF computes it from its A_log
        # parameter. A device exp can add an error to each value.
        self.A = nn.Parameter(torch.empty(c, self.state_size, dtype=torch.float32))
        self.D = nn.Parameter(torch.ones(c, dtype=dtype))
        self.out_proj = neuron_nn.RowParallelLinear(
            config.intermediate_size,
            self.hidden_size,
            bias=False,
            dtype=dtype,
            tp_group=self.tp_group.device_group,
        )

        # The paged state cache. bind_kv_cache sets it.
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self) -> None:
        c = self.channels_per_rank
        full = self.intermediate_size
        world_size = self.world_size
        dtype = self.dtype

        def in_proj_transform(slices, rank: int) -> torch.Tensor:
            shard = rank % world_size
            x_part = slices[0][shard * c : (shard + 1) * c, :]
            z_part = slices[0][full + shard * c : full + (shard + 1) * c, :]
            return torch.cat([x_part, z_part], dim=0)

        def a_transform(slices, rank: int) -> torch.Tensor:
            shard = rank % world_size
            a_log = slices[0][shard * c : (shard + 1) * c, :]
            return -torch.exp(a_log.to(dtype).to(torch.float32))

        set_weight_loader(
            self.in_proj_weight, SafetensorsWeightLoader(transform=in_proj_transform)
        )
        set_weight_loader(self.A, SafetensorsWeightLoader(transform=a_transform))
        channel_params = [
            self.conv1d_weight,
            self.dt_proj_weight,
            self.dt_proj_bias,
            self.D,
        ]
        if self.conv1d_bias is not None:
            channel_params.append(self.conv1d_bias)
        for param in channel_params:
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=0, shard_size=c, num_shards=world_size
                ),
            )

    # -- Shared pieces --------------------------------------------------------

    def _round(self, x: torch.Tensor) -> torch.Tensor:
        """Round to the serving dtype."""
        return x.to(self.dtype)

    def _row_parallel(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Apply a row parallel projection and round the result one time.

        HF does one BF16 matmul, which sums in float32 and rounds the output
        one time. A TP split rounds each partial sum to BF16, and the
        all-reduce rounds the sum again. Compute and reduce the partial sums
        in float32, then round to the model dtype.
        """
        # >>> PARALLELISM: row parallel matmul, then a float32 all-reduce <<<
        out = F.linear(x.to(torch.float32), layer.weight.to(torch.float32))
        if layer.tp_size > 1:
            out = all_reduce(out, reduceOp="sum", group=layer.tp_group)
        return self._round(out)

    def _in_proj(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return ``x`` and ``z``, each [T, c] in the model dtype."""
        xz = F.linear(hidden_states, self.in_proj_weight)
        return torch.split(xz, [self.channels_per_rank] * 2, dim=-1)

    def _conv_activation(self, conv: torch.Tensor) -> torch.Tensor:
        """Add the bias to a float32 conv sum, round it, then apply SiLU.

        HF uses ``F.conv1d`` with the bias, which sums in float32 and rounds
        one time.
        """
        if self.conv1d_bias is not None:
            conv = conv + self.conv1d_bias.to(torch.float32)
        return F.silu(self._round(conv))

    def _ssm_params(
        self, x_conv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return dt [T, c], B [T, N] and C [T, N] in the model dtype."""
        x_dbl = self._row_parallel(self.x_proj, x_conv)
        dt_low, B, C = torch.split(
            x_dbl, [self.time_step_rank, self.state_size, self.state_size], dim=-1
        )
        # <-- MODEL-SPECIFIC: FalconMamba weightless RMSNorm on dt, B and C.
        dt_low = weightless_rms_norm(dt_low, self.rms_eps)
        B = weightless_rms_norm(B, self.rms_eps)
        C = weightless_rms_norm(C, self.rms_eps)
        # HF applies dt_proj without its bias, then adds the bias and the
        # softplus in the model dtype.
        dt = F.linear(dt_low, self.dt_proj_weight)
        dt = self._round(dt.to(torch.float32) + self.dt_proj_bias.to(torch.float32))
        dt = self._round(time_step_softplus(dt))
        return dt, B, C

    def _contract(
        self, states: torch.Tensor, C: torch.Tensor, dim: int
    ) -> torch.Tensor:
        """Return the sum over the state index ``dim`` of ``state * C``.

        HF rounds the float32 state to the model dtype before the contraction
        with C, sums in float32, and rounds the result one time.

        Args:
            states: float32 states.
            C: C in the model dtype, broadcastable to ``states``.
            dim: The state index dimension.
        """
        products = self._round(states).to(torch.float32) * C.to(torch.float32)
        return self._round(products.sum(dim=dim))

    def _read_state(
        self, blocks: torch.Tensor, keep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the states of ``blocks``. A row with ``keep`` 0 gets zeros."""
        ssm, conv = read_state(
            self.k_cache,
            self.v_cache,
            blocks,
            self.channels_per_rank,
            self.state_size,
            self.conv_kernel,
        )
        keep = keep.to(torch.float32)[:, None, None]
        return ssm * keep, conv * keep

    # -- Prefill --------------------------------------------------------------

    def forward_prefill(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, meta: dict
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        k = self.conv_kernel
        c = self.channels_per_rank
        n = self.state_size
        # The Neuron scheduler puts one request in each prefill step. Row 0 of
        # the block table is that request.
        blocks = state_block_ids(meta["block_table_tensor"][:1], self.k_cache.shape[0])

        # Real tokens are at the start. A padding token has slot -1 or a slot
        # in the null block 0.
        real_mask = meta["slot_mapping"][:T] >= meta["block_size"]
        num_real = real_mask.to(torch.int64).sum()

        # A prefill that starts after position 0 continues the request.
        ssm0, conv0 = self._read_state(blocks, positions[:1] > 0)

        x, z = self._in_proj(hidden_states)

        # <-- MODEL-SPECIFIC: causal depthwise convolution over the conv state
        # and the new inputs, summed in float32.
        window = torch.cat([conv0[0], x.to(torch.float32)], dim=0)
        w = self.conv1d_weight[:, 0, :].transpose(0, 1).to(torch.float32)  # [k, c]
        conv = window[0:T] * w[0]
        for j in range(1, k):
            conv = conv + window[j : j + T] * w[j]
        x_conv = self._conv_activation(conv)  # [T, c]

        dt, B, C = self._ssm_params(x_conv)
        # A zero time step at a padding token keeps the state unchanged.
        dt = dt * real_mask[:, None].to(dt.dtype)

        # The recurrence runs over [N * c] rows and T steps.
        decay, data = scan_operands(
            x_conv.transpose(0, 1).unsqueeze(0),
            dt.transpose(0, 1).unsqueeze(0),
            self.A,
            B.transpose(0, 1).unsqueeze(0),
        )
        initial = ssm0.permute(0, 2, 1).reshape(1, n * c, 1)
        states, final_state = linear_recurrence(
            decay.reshape(1, n * c, T), data.reshape(1, n * c, T), initial
        )
        states = states.reshape(n, c, T)
        y = self._contract(states, C.transpose(0, 1)[:, None, :], dim=0)  # [c, T]
        y = y.transpose(0, 1)  # [T, c]

        # <-- MODEL-SPECIFIC: HF adds D * x and applies the gate in float32 in
        # the prefill (its D is float32 there), and rounds once.
        g = (
            y.to(torch.float32) + x_conv.to(torch.float32) * self.D.to(torch.float32)
        ) * (F.silu(z).to(torch.float32))
        out = self._row_parallel(self.out_proj, self._round(g))
        out = out * real_mask[:, None].to(out.dtype)

        # The new conv state is the last k-1 real inputs of the window.
        tail_index = num_real + torch.arange(k - 1, device=x.device)
        conv_state = torch.index_select(window, 0, tail_index)
        ssm_state = final_state.reshape(n, c).transpose(0, 1).unsqueeze(0)
        write_state(
            self.k_cache, self.v_cache, blocks, ssm_state, conv_state.unsqueeze(0)
        )
        return out

    # -- Decode ---------------------------------------------------------------

    def forward_decode(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, meta: dict
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        block_table = meta["block_table_tensor"]
        if block_table.shape[0] != num_tokens:
            raise ValueError(
                f"FalconMamba decode has {num_tokens} tokens and "
                f"{block_table.shape[0]} block table rows. Give each request "
                "exactly one decode token."
            )
        blocks = state_block_ids(block_table, self.k_cache.shape[0])

        # A token at position 0 starts a new request. Start it from zero.
        ssm_state, conv_state = self._read_state(blocks, positions != 0)

        x, z = self._in_proj(hidden_states)

        window = torch.cat([conv_state, x.to(torch.float32).unsqueeze(1)], dim=1)
        w = self.conv1d_weight[:, 0, :].transpose(0, 1).to(torch.float32)  # [k, c]
        conv = (window * w.unsqueeze(0)).sum(dim=1)
        x_conv = self._conv_activation(conv)  # [b, c]

        dt, B, C = self._ssm_params(x_conv)

        # One step of the recurrence, as HF selective_state_update.
        dt_f = dt.to(torch.float32)[:, :, None]  # [b, c, 1]
        decay = exp_nonpositive(dt_f * self.A[None])  # [b, c, N]
        data = (dt_f * B.to(torch.float32)[:, None, :]) * x_conv.to(torch.float32)[
            :, :, None
        ]
        new_state = ssm_state * decay + data
        y = self._contract(new_state, C[:, None, :], dim=-1)  # [b, c]

        # <-- MODEL-SPECIFIC: HF selective_state_update adds D * x and applies
        # the gate in the model dtype (its D is the BF16 parameter there).
        y = self._round(y + self._round(x_conv * self.D))
        g = self._round(y * F.silu(z))
        out = self._row_parallel(self.out_proj, g)

        write_state(self.k_cache, self.v_cache, blocks, new_state, window[:, 1:])
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        if self.k_cache is None or self.v_cache is None:
            raise RuntimeError(
                f"The state cache of {self.layer_name} is not bound. "
                "Call bind_kv_cache before the forward pass."
            )
        meta = attn_metadata[self.layer_name]
        if is_prefill:
            return self.forward_prefill(hidden_states, positions, meta)
        return self.forward_decode(hidden_states, positions, meta)


# =============================================================================
# Section 3: Block and backbone
# =============================================================================


class FalconMambaBlock(nn.Module):
    """RMSNorm, mixer and a float32 residual (HF FalconMambaBlock)."""

    def __init__(self, config: FalconMambaConfig, layer_idx: int):
        super().__init__()
        self.residual_in_fp32 = config.residual_in_fp32
        self.dtype = config.torch_dtype
        self.norm = FalconMambaRMSNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.mixer = FalconMambaMixer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
    ) -> torch.Tensor:
        residual = hidden_states
        # <-- MODEL-SPECIFIC: HF rounds the residual to the model dtype before
        # the norm.
        h = self.norm(hidden_states.to(self.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
        h = self.mixer(h, positions, attn_metadata, is_prefill)
        return residual + h


class FalconMambaModel(nn.Module):
    def __init__(self, config: FalconMambaConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embeddings = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embeddings.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embeddings.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            [FalconMambaBlock(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm_f = FalconMambaRMSNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        is_prefill: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # No sequence parallelism: each rank embeds every token.
        hidden_states = self.embeddings(input_ids, scatter_tokens=False, rank=rank)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, attn_metadata, is_prefill)
        # The residual stream is float32, so norm_f returns float32, as in HF.
        return self.norm_f(hidden_states)


# =============================================================================
# Section 4: Language model head
# =============================================================================


class FalconMambaForCausalLM(nn.Module):
    def __init__(self, config: FalconMambaConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size {config.vocab_size} is not divisible by the tensor "
                f"parallel size {self.world_size}. Use a tensor parallel size "
                "that divides vocab_size."
            )
        self.backbone = FalconMambaModel(config)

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

        # >>> PARALLELISM: column-parallel (vocab sharded) LM head <<<
        # <-- MODEL-SPECIFIC: falcon-mamba-7b has its own lm_head.weight. A
        # checkpoint with tie_word_embeddings loads it from the embedding.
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

    @staticmethod
    def _is_prefill(attn_metadata: dict) -> bool:
        meta = attn_metadata[mixer_layer_name(0)]
        return meta["max_query_len"] > meta["decode_token_threshold"]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Input embeddings are not supported. Give input_ids instead."
            )
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Speculative decoding is not supported for FalconMamba. "
                "Disable speculative decoding."
            )

        positions = positions.to(torch.int32)
        is_prefill = self._is_prefill(attn_metadata)

        hidden_states = self.backbone(
            input_ids, positions, attn_metadata, is_prefill, rank=rank
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        # HF casts the float32 norm output to the lm_head dtype.
        logits = self.lm_head(hidden_states.to(self.config.torch_dtype))

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            if self.world_size > 1:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        torch_dtype: torch.dtype | None = None,
    ) -> "FalconMambaForCausalLM":
        config = FalconMambaConfig.from_configs(
            hf_config, neuron_config, torch_dtype=torch_dtype
        )
        return cls(config)

    # -- State cache management ----------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare one paged cache for each mixer. The state uses its blocks."""
        return KVSpec(
            layers=[
                LayerSpec(
                    name=layer.mixer.layer_name,
                    num_kv_heads=layer.mixer.cache_heads,
                    head_size=STATE_HEAD_SIZE,
                    dtype=self.config.torch_dtype,
                )
                for layer in self.backbone.layers
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer in self.backbone.layers:
            mixer = layer.mixer
            name = mixer.layer_name
            if name not in kv_caches:
                raise RuntimeError(
                    f"The state cache of layer {name} is not initialized. "
                    "Check get_kv_spec."
                )
            caches = kv_caches[name]
            if len(caches) != 2:
                raise RuntimeError(
                    f"Layer {name} received {len(caches)} cache tensors. The "
                    "mixer needs a K and a V tensor."
                )
            expected = (mixer.cache_heads, STATE_BLOCK_SIZE, STATE_HEAD_SIZE)
            for tensor in caches:
                if tuple(tensor.shape[1:]) != expected:
                    raise ValueError(
                        f"Layer {name} received a cache tensor with the shape "
                        f"{tuple(tensor.shape)}. The state layout needs "
                        f"[blocks, {expected[0]}, {expected[1]}, {expected[2]}]. "
                        f"Pass --block-size {STATE_BLOCK_SIZE}."
                    )
            mixer.k_cache, mixer.v_cache = caches

    # -- Weight loading -------------------------------------------------------

    def checkpoint_mappings(self) -> dict[str, str]:
        """Map each parameter name to its HF checkpoint key.

        A parameter without an entry has the name of its checkpoint key.
        """
        mappings: dict[str, str] = {}
        for i in range(len(self.backbone.layers)):
            p = mixer_layer_name(i)
            mappings[f"{p}.in_proj_weight"] = f"{p}.in_proj.weight"
            mappings[f"{p}.conv1d_weight"] = f"{p}.conv1d.weight"
            if self.config.use_conv_bias:
                mappings[f"{p}.conv1d_bias"] = f"{p}.conv1d.bias"
            mappings[f"{p}.dt_proj_weight"] = f"{p}.dt_proj.weight"
            mappings[f"{p}.dt_proj_bias"] = f"{p}.dt_proj.bias"
            mappings[f"{p}.A"] = f"{p}.A_log"
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "backbone.embeddings.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # The loader casts each tensor to the dtype of its parameter: A is
        # float32, and the other weights use the serving dtype.
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_mappings(), device
        ).state_dict
        missing, unexpected = self.load_state_dict(
            rank_sharded, strict=False, assign=True
        )
        if missing or unexpected:
            raise RuntimeError(
                f"Weight loading is not complete. Missing: {missing}. "
                f"Unexpected: {unexpected}."
            )
