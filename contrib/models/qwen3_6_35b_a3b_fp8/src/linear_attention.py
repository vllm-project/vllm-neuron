# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Gated DeltaNet linear attention for Qwen3.6 MoE.

<-- MODEL-SPECIFIC:
- in_proj_qkv -> causal depthwise conv1d (kernel 4) -> SiLU.
- q and k get an l2 norm. Each key head serves two value heads.
- Gated delta rule: chunked form in prefill, one recurrent step in decode.
- RMSNormGated with z, then out_proj.

Kernels (``nkilib.experimental.gdn``):
- Prefill: ``gdn_conv1d_prefill`` for the conv and SiLU, then ``gdn_cte``
  for the chunked delta rule in fp32. The kernel takes the key heads without
  GQA expansion and applies the q scale on device.
- Decode: ``gdn_conv1d_decode``, then ``gdn_tkg``. ``gdn_tkg`` also does the
  l2 norm, the gates and RMSNormGated (eps 1e-6).
- Both phases: ``NF.qkv_proj`` (the nkilib qkv kernel) gives one fused
  input projection [qkv | z | b | a]. ``NF.o_proj`` (the
  output_projection_cte kernel) gives out_proj.
- The PyTorch path runs when a kernel predicate is False, for example on
  CPU. See ``_use_conv_kernel`` and ``_use_core_kernel``.

State storage:
- The model owns two state tensors for each layer, with one row per KV
  cache block and one extra scratch row. A request uses the row of the
  first block in its block table. Prefix caching must be off, so that a
  block belongs to one request only.
- The conv state holds the last (kernel - 1) conv inputs.
- The recurrent state is fp32 [value heads, key dim, value dim].

>>> PARALLELISM: TP <<<
- Each rank holds num_key_heads / TP key heads and the matching value heads.
- Prefill: all-gather (SP) -> layer -> reduce-scatter.
- Decode: layer -> all-reduce.
"""

import torch
import torch.nn.functional as F
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.experimental.gdn import (
    CHUNK as GDN_CHUNK,
)
from nkilib.experimental.gdn import (
    MAX_HEAD_DIM as GDN_MAX_HEAD_DIM,
)
from nkilib.experimental.gdn import (
    build_mask_pack,
    gdn_conv1d_decode,
    gdn_conv1d_prefill,
    gdn_cte,
    gdn_tkg,
)
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader

from .attention import project_in, project_out
from .config import Qwen36MoeConfig
from .layers import (
    causal_depthwise_conv,
    chunk_gated_delta_rule,
    gated_rms_norm,
    l2norm,
    recurrent_gated_delta_step,
    stable_softplus,
)
from .weights import (
    col_range_loader,
    grouped_rows_loader,
    padded_rows,
    vector_ranges_loader,
)

# The chunk length of the PyTorch prefill path.
CHUNK = 64

# The compute dtype of gdn_cte. fp32 keeps the precision of the PyTorch path.
# The kernel also supports bf16, but bf16 adds rounding in the chunk matmuls.
GDN_PREFILL_DTYPE = torch.float32
# gdn_tkg applies RMSNormGated with this fixed eps.
GDN_TKG_EPS = 1e-6
# Keep the fp32 conv tiles of gdn_conv1d_prefill inside SBUF.
GDN_CONV_MAX_TOKENS = 8192


def _grid() -> int:
    return 1 if envs.VLLM_NEURON_CPU_MODE else get_logical_nc_config()


def _where_valid(valid: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return ``y`` with 0 at each position where ``valid`` is False."""
    return torch.where(valid, y, torch.zeros_like(y))


class Qwen36GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen36MoeConfig, layer_idx: int, meta_layer: str):
        super().__init__()
        self.layer_idx = layer_idx
        self.meta_layer = meta_layer
        self.dtype = config.torch_dtype
        self.eps = config.rms_norm_eps
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        tp = self.world_size
        if config.linear_num_key_heads % tp != 0:
            raise ValueError(
                f"linear_num_key_heads ({config.linear_num_key_heads}) is not "
                f"divisible by TP ({tp}). Use a TP degree that divides it."
            )
        self.dk = config.linear_key_head_dim
        self.dv = config.linear_value_head_dim
        self.kh = config.linear_num_key_heads // tp
        self.vh = config.linear_num_value_heads // tp
        self.ratio = self.vh // self.kh
        self.key_dim_total = config.linear_num_key_heads * self.dk
        self.kernel = config.linear_conv_kernel_dim
        self.conv_dim = 2 * self.kh * self.dk + self.vh * self.dv
        h = config.hidden_size

        def param(*shape, dtype=self.dtype):
            return nn.Parameter(torch.empty(*shape, dtype=dtype))

        # One fused input weight with the columns [qkv | z | b | a | 0]. The
        # zero columns pad the width to a multiple of 128.
        self.in_splits = [self.conv_dim, self.vh * self.dv, self.vh, self.vh]
        self.in_proj_weight = param(h, padded_rows(sum(self.in_splits)))
        self.conv1d_weight = param(self.conv_dim, 1, self.kernel)
        self.A_log = param(self.vh)
        self.dt_bias = param(self.vh)
        self.norm_weight = param(self.dv)
        self.out_proj_weight = param(self.vh * self.dv, h)

        self.conv_state = None
        self.rec_state = None
        self.mask_pack = None
        self.set_checkpoint_format(config.fp8_block_size is not None)

    def set_checkpoint_format(self, fp8: bool) -> None:
        """Set the weight loaders for an FP8 block-scale or a BF16 checkpoint."""
        self.num_mats = 2 if fp8 else 1
        self._setup_weight_loaders()

    def _conv_ranges(self, rank: int) -> list[tuple[int, int]]:
        kd, vd = self.kh * self.dk, self.vh * self.dv
        total = self.key_dim_total
        return [
            (rank * kd, (rank + 1) * kd),
            (total + rank * kd, total + (rank + 1) * kd),
            (2 * total + rank * vd, 2 * total + (rank + 1) * vd),
        ]

    def _setup_weight_loaders(self):
        vd, vh, dt = self.vh * self.dv, self.vh, self.dtype

        def value_rows(rank):
            return [(rank * vd, (rank + 1) * vd)]

        def head_rows(rank):
            return [(rank * vh, (rank + 1) * vh)]

        def value_cols(rank):
            return (rank * vd, (rank + 1) * vd)

        # The mapping gives in_proj_qkv, in_proj_z (FP8 in the FP8
        # checkpoint), then in_proj_b and in_proj_a (bf16), in this order.
        def in_parts(rank):
            parts = [(0, r) for r in self._conv_ranges(rank)]
            parts += [(1, r) for r in value_rows(rank)]
            parts += [(2, r) for r in head_rows(rank)]
            parts += [(3, r) for r in head_rows(rank)]
            return parts

        nm = self.num_mats
        loaders = {
            self.in_proj_weight: grouped_rows_loader(in_parts, [nm, nm, 1, 1], dt),
            self.conv1d_weight: vector_ranges_loader(self._conv_ranges, dt),
            self.A_log: vector_ranges_loader(head_rows, dt),
            self.dt_bias: vector_ranges_loader(head_rows, dt),
            self.out_proj_weight: col_range_loader(value_cols, dt),
        }
        for p, loader in loaders.items():
            set_weight_loader(p, loader)

    # -- State ---------------------------------------------------------------

    def allocate_state(self, num_blocks: int, device) -> None:
        slots = num_blocks + 1
        self.scratch_slot = num_blocks
        self.conv_state = torch.zeros(
            slots, self.conv_dim, self.kernel - 1, dtype=self.dtype, device=device
        )
        self.rec_state = torch.zeros(
            slots, self.vh, self.dk, self.dv, dtype=torch.float32, device=device
        )
        # The gdn_cte kernel reads this constant mask pack.
        self.mask_pack = torch.from_numpy(build_mask_pack()).to(device)

    def _slots(self, block_table: torch.Tensor) -> torch.Tensor:
        """Return the state row of each request: its first block, or scratch."""
        first = block_table[:, 0].to(torch.int64)
        scratch = torch.full_like(first, self.scratch_slot)
        return torch.where(first > 0, first, scratch)

    # -- Shared math ---------------------------------------------------------

    def _project_in(self, x: torch.Tensor):
        """Return mixed qkv [T, C], z [T, VH * Dv], b [T, VH] and a [T, VH]."""
        y = project_in(x, self.in_proj_weight)
        return torch.split(y[:, : sum(self.in_splits)], self.in_splits, dim=-1)

    def _gates(self, b: torch.Tensor, a: torch.Tensor):
        beta = torch.sigmoid(b).float()
        a = a.float()
        g = -self.A_log.float().exp() * stable_softplus(a + self.dt_bias.float())
        return g, beta

    def _split_raw(self, conv_out: torch.Tensor):
        """Split [T, C] conv output into q, k [T, KH, Dk] and v [T, VH, Dv]."""
        t = conv_out.shape[0]
        kd = self.kh * self.dk
        q, k, v = torch.split(conv_out, [kd, kd, self.vh * self.dv], dim=-1)
        q = q.reshape(t, self.kh, self.dk)
        k = k.reshape(t, self.kh, self.dk)
        return q, k, v.reshape(t, self.vh, self.dv)

    def _split_qkv(self, conv_out: torch.Tensor):
        """Split [T, C] conv output into fp32 l2-normed q, k [T, KH, Dk] and v."""
        q, k, v = self._split_raw(conv_out)
        return l2norm(q.float()), l2norm(k.float()), v.float()

    def _expand(self, q: torch.Tensor, k: torch.Tensor):
        """Give each value head its key head. Scale q for the PyTorch rule."""
        q = q.repeat_interleave(self.ratio, dim=1) * (self.dk**-0.5)
        return q, k.repeat_interleave(self.ratio, dim=1)

    def _project_out(self, normed, x) -> torch.Tensor:
        # Give an fp32 partial. The TP collective then adds the ranks in fp32.
        t = x.shape[0]
        out = normed.to(self.dtype).reshape(t, self.vh * self.dv)
        return project_out(out, self.out_proj_weight)

    def _output(self, core, z, x) -> torch.Tensor:
        t = x.shape[0]
        z = z.reshape(t * self.vh, self.dv)
        core = core.to(self.dtype).reshape(t * self.vh, self.dv)
        out = gated_rms_norm(core, z, self.norm_weight, self.eps)
        return self._project_out(out, x)

    # -- Kernel predicates ---------------------------------------------------

    def _use_conv_kernel(self, x: torch.Tensor, tokens: int) -> bool:
        return can_run_kernel(x) and tokens <= GDN_CONV_MAX_TOKENS

    def _use_core_kernel(self, x: torch.Tensor, is_decode: bool) -> bool:
        if not can_run_kernel(x):
            return False
        if self.dk > GDN_MAX_HEAD_DIM or self.dv > GDN_MAX_HEAD_DIM:
            return False
        # gdn_tkg fuses RMSNormGated with a fixed eps.
        return not is_decode or self.eps == GDN_TKG_EPS

    # -- Conv ----------------------------------------------------------------

    def _conv_prefill(self, conv_in: torch.Tensor, hist: torch.Tensor):
        """Return the conv output [C, T] for the inputs [C, T]."""
        tokens = conv_in.shape[-1] + self.kernel - 1
        w = self.conv1d_weight[:, 0, :]
        if not self._use_conv_kernel(conv_in, tokens):
            return causal_depthwise_conv(conv_in, hist, w)
        # The kernel pads with zeros on the left. Put the history in front of
        # the inputs, and remove the history outputs after the kernel.
        src = torch.cat((hist.to(conv_in.dtype), conv_in), dim=-1)
        out, _ = wrap_nki(gdn_conv1d_prefill)[_grid()](
            mixed=src.unsqueeze(0).contiguous(),
            conv_weight=w.contiguous(),
        )
        return out[0, :, self.kernel - 1 :]

    def _conv_decode(self, mixed: torch.Tensor, hist: torch.Tensor):
        """Return the conv output [B, C] and the new history [B, C, K-1]."""
        full = torch.cat((hist.to(mixed.dtype), mixed.unsqueeze(-1)), dim=-1)
        w = self.conv1d_weight[:, 0, :]
        if not self._use_conv_kernel(mixed, self.kernel):
            wf = w.float()
            conv = F.silu((full.float() * wf.unsqueeze(0)).sum(-1).to(mixed.dtype))
            return conv, full[..., 1:]
        # The kernel drops the first state column. Give it a zero column, so
        # that the window is the history and the new token.
        pad = torch.zeros_like(hist[..., 0:1]).to(mixed.dtype)
        state = torch.cat((pad, hist.to(mixed.dtype)), dim=-1)
        out, new_state = wrap_nki(gdn_conv1d_decode)[_grid()](
            x=mixed.unsqueeze(-1).contiguous(),
            conv_state=state.contiguous(),
            conv_weight=w.contiguous(),
        )
        return out[..., 0], new_state[..., 1:]

    # -- Delta rule ----------------------------------------------------------

    def _core_prefill_kernel(self, q, k, v, g, beta, rec):
        """Run gdn_cte. q, k: [T, KH, Dk] l2-normed, v: [T, VH, Dv]."""
        t = q.shape[0]
        pad = (GDN_CHUNK - t % GDN_CHUNK) % GDN_CHUNK

        def heads_first(y):
            y = F.pad(y.transpose(0, 1), (0, 0, 0, pad))
            return y.unsqueeze(0).to(GDN_PREFILL_DTYPE).contiguous()

        def gates(y):
            y = F.pad(y.transpose(0, 1), (0, pad))
            return y.unsqueeze(0).float().contiguous()

        out, state = wrap_nki(gdn_cte)[_grid()](
            query=heads_first(q),
            key=heads_first(k),
            value=heads_first(v),
            g_log=gates(g),
            beta=gates(beta),
            scale=self.dk**-0.5,
            mask_pack=self.mask_pack,
            recurrent_state=rec.unsqueeze(0).contiguous(),
        )
        return out[0, :, :t].transpose(0, 1), state[0]

    # -- Forward -------------------------------------------------------------

    def forward(self, hidden_states, positions, cos_sin, attn_metadata, is_decode):
        meta = attn_metadata[self.meta_layer]
        if is_decode:
            out = self._forward_decode(hidden_states.to(self.dtype), meta)
            if self.world_size > 1:
                out = self.tp_group.all_reduce(out)
            return out
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        out = self._forward_prefill(hidden_states.to(self.dtype), positions, meta)
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out

    def _prefill_prior(self, meta, slot):
        """Return the conv history and the recurrent state that the prefill
        continues: the saved state after an earlier chunk, else zeros."""
        # Use index_select with a 1-element index. A 0-d tensor index makes
        # Dynamo read the value as a Python integer, and tracing then fails.
        cached = meta.get("cached_seq_len")
        hist = torch.index_select(self.conv_state, 0, slot)[0]
        rec = torch.index_select(self.rec_state, 0, slot)[0]
        if cached is None:
            return torch.zeros_like(hist), torch.zeros_like(rec)
        has_prior = cached.reshape(-1)[0:1].to(torch.int64) > 0
        hist = torch.where(has_prior.view(1, 1), hist, torch.zeros_like(hist))
        rec = torch.where(has_prior.view(1, 1, 1), rec, torch.zeros_like(rec))
        return hist, rec

    def _forward_prefill(self, x, positions, meta):
        t = x.shape[0]
        # Prefill holds one request. Padded tokens break the run of positions.
        steps = torch.arange(t, device=x.device, dtype=positions.dtype)
        valid = positions == positions[0:1] + steps
        num_valid = valid.to(torch.int64).sum()

        slot = self._slots(meta["block_table_tensor"][0:1])
        hist, rec = self._prefill_prior(meta, slot)

        # Mask the padded tokens with torch.where. A multiplication by 0 keeps
        # a NaN or an inf of a padded token.
        mixed, z, b, a = self._project_in(x)
        mixed = _where_valid(valid.view(t, 1), mixed)
        conv_in = mixed.transpose(0, 1)
        conv_out = self._conv_prefill(conv_in, hist).transpose(0, 1)
        q, k, v = self._split_qkv(conv_out)
        g, beta = self._gates(b, a)
        g, beta = (_where_valid(valid.view(t, 1), y) for y in (g, beta))
        q, k, v = (_where_valid(valid.view(t, 1, 1), y) for y in (q, k, v))

        if self._use_core_kernel(x, is_decode=False):
            core, final = self._core_prefill_kernel(q, k, v, g, beta, rec)
        else:
            q, k = self._expand(q, k)
            pad = (CHUNK - t % CHUNK) % CHUNK
            q, k, v = (F.pad(y.transpose(0, 1), (0, 0, 0, pad)) for y in (q, k, v))
            g, beta = (F.pad(y.transpose(0, 1), (0, pad)) for y in (g, beta))
            core, final = chunk_gated_delta_rule(q, k, v, g, beta, rec, CHUNK)
            core = core[:, :t].transpose(0, 1)

        # Keep the last (kernel - 1) valid conv inputs as the new conv state.
        full = torch.cat((hist.to(mixed.dtype), conv_in), dim=-1)
        keep = num_valid + torch.arange(self.kernel - 1, device=x.device)
        new_hist = torch.index_select(full, 1, keep)
        self.conv_state.index_put_((slot,), new_hist.unsqueeze(0).to(hist.dtype))
        self.rec_state.index_put_((slot,), final.unsqueeze(0))
        return self._output(core, z, x)

    def _forward_decode(self, x, meta):
        block_table = meta["block_table_tensor"]
        b = block_table.shape[0]
        if x.shape[0] != b:
            raise ValueError(
                f"Decode got {x.shape[0]} tokens for {b} requests. "
                "Linear attention supports one token for each request in "
                "decode. Disable speculative decoding."
            )
        slots = self._slots(block_table)
        hist = torch.index_select(self.conv_state, 0, slots)
        rec = torch.index_select(self.rec_state, 0, slots)
        mixed, z, gate_b, gate_a = self._project_in(x)
        conv, new_hist = self._conv_decode(mixed, hist)
        self.conv_state.index_put_((slots,), new_hist.to(hist.dtype))

        if not self._use_core_kernel(x, is_decode=True):
            q, k, v = self._split_qkv(conv)
            q, k = self._expand(q, k)
            g, beta = self._gates(gate_b, gate_a)
            out, new_rec = recurrent_gated_delta_step(q, k, v, g, beta, rec)
            self.rec_state.index_put_((slots,), new_rec)
            return self._output(out, z, x)

        # gdn_tkg takes raw q and k, and the raw gate inputs. The value head
        # cycles fastest in the BH axis, as in the state rows.
        bh = b * self.vh
        q, k, v = self._split_raw(conv)
        q = q.repeat_interleave(self.ratio, dim=1).reshape(bh, self.dk)
        k = k.repeat_interleave(self.ratio, dim=1).reshape(bh, self.dk)
        z = z.reshape(bh, self.dv)
        normed, new_rec = wrap_nki(gdn_tkg)[_grid()](
            q=q.to(self.dtype).contiguous(),
            k=k.to(self.dtype).contiguous(),
            v=v.reshape(bh, self.dv).to(self.dtype).contiguous(),
            b=gate_b.float().reshape(bh).contiguous(),
            a=gate_a.float().reshape(bh).contiguous(),
            A_log=self.A_log.float().contiguous(),
            dt_bias=self.dt_bias.float().contiguous(),
            z=z.to(self.dtype).contiguous(),
            norm_weight=self.norm_weight.float().contiguous(),
            state_in=rec.reshape(bh, self.dk, self.dv).contiguous(),
        )
        new_rec = new_rec.reshape(b, self.vh, self.dk, self.dv)
        self.rec_state.index_put_((slots,), new_rec)
        return self._project_out(normed, x)
