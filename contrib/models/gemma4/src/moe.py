# SPDX-License-Identifier: Apache-2.0
"""Routed experts of the Gemma 4 mixture-of-experts layers (gemma-4-26B-A4B).

Every 26B-A4B layer runs the dense GeGLU MLP and, next to it, 128 routed experts (top-8, GeGLU, intermediate 704). The
layer (``model.Gemma4DecoderLayer``) combines them as transformers ``Gemma4TextDecoderLayer`` does::

    m = mlp(pre_feedforward_layernorm(residual))
    e = experts(pre_feedforward_layernorm_2(residual), router(residual))
    h = residual + post_feedforward_layernorm(post_feedforward_layernorm_1(m) + post_feedforward_layernorm_2(e))

This module holds the router and the experts.

- Router (transformers ``Gemma4TextRouter``), in torch: RMSNorm without a weight on the raw residual, times
  ``router.scale * H**-0.5``, projection to E logits, float32 softmax, top-k, renormalize over the top-k, times
  ``router.per_expert_scale`` of the selected experts. The router weights are held in float32 (the checkpoint stores
  them in bf16, so this is exact) and it runs in float32; ``GEMMA4_MOE_ROUTER=hf`` rounds the intermediates to the model
  dtype as transformers does in a bf16 model. Output: ``[T, E]`` float32 affinities (zero off the top-k), ``[T, K]``
  indices.
- Experts: TP shards the intermediate dimension (704 / 4 = 176 per rank at TP 4); every rank holds all experts. One
  weight layout serves every path: ``gate_up [E, H_p, 2, I_p]`` and ``down [E, I_p, H_p]``, H zero-padded to a multiple of
  ``GEMMA4_MOE_HIDDEN_TILE`` (default 512: 2816 -> 3072, which the prefill kernel needs) and I to at least 128. The loader
  splits the checkpoint's fused ``gate_up_proj [E, 2I, H]`` into gate and up before slicing I. Each rank returns a partial
  sum; the layer reduces it together with the dense MLP's.
- Decode: ``NF.moe_tkg`` with the GELU-tanh gate and POST_SCALE affinities; selective (only the routed experts are
  loaded) while ``T * K / E`` is below ``GEMMA4_MOE_SELECTIVE_THRESHOLD`` (default 1.0, the threshold of the plugin's
  MoE models), all experts above it. Opt-in ``GEMMA4_MOE_DECODE=sel``: ``kernels/moe_sel_decode.py``, which loads
  only the routed experts at every T up to 128 (each expert once per step, however many tokens share it).
- Prefill: ``NF.build_blockwise_mapping`` + the vendored GELU-tanh ``moe_cte`` shard_on_block kernel
  (``kernels/moe_prefill.py``; nkilib 2.34 ``moe_cte`` has no GELU branch and returns NaN). Block size 128 up to 1024
  tokens, 256 above.
- Torch path (``torch_ops.geglu_experts_torch``, every expert on every token): CPU mode without the NKI simulator, and
  any shape or LNC the kernels do not take. ``NF.moe_cte``'s own torch fallback rejects GELU-tanh, and ``NF.moe_tkg``
  has none.
"""

import logging
import os

import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

from .torch_ops import (
    expert_shard_rows,
    geglu_experts_torch,
    moe_padded_sizes,
    moe_router_torch,
    pack_expert_down,
    pack_expert_gate_up,
    prefill_padding_mask,
)

logger = logging.getLogger(__name__)

# Prefill experts: "auto" (the GELU moe_cte kernel where it applies, else torch), "cte", "tkg" (NF.moe_tkg, all experts on
# every token; about 16x the expert compute of cte at top-8 of 128) or "torch".
MOE_PREFILL = os.environ.get("GEMMA4_MOE_PREFILL", "auto").strip().lower()
# Decode experts: "auto" (NF.moe_tkg where it applies, else torch), "tkg", "torch" or "sel" (opt-in:
# kernels/moe_sel_decode.py, only the routed experts at every decode T up to 128, where it applies, else as "auto").
MOE_DECODE = os.environ.get("GEMMA4_MOE_DECODE", "auto").strip().lower()
# T * K / E at or above which decode runs every expert instead of the routed ones.
MOE_SELECTIVE_THRESHOLD = float(os.environ.get("GEMMA4_MOE_SELECTIVE_THRESHOLD", "1.0"))
# H padding of the expert weights. 512: the moe_cte kernel reads whole 512-column tiles. 128 leaves 2816 unpadded (8 %
# fewer expert bytes) but then prefill cannot use moe_cte.
MOE_HIDDEN_TILE = int(os.environ.get("GEMMA4_MOE_HIDDEN_TILE", "512"))
# Prefill block size (tokens per expert block): 0 = 128 up to 1024 tokens, 256 above.
MOE_BLOCK_SIZE = int(os.environ.get("GEMMA4_MOE_BLOCK_SIZE", "0"))
# Router precision: "fp32" (default) or "hf" (the bf16 roundings of transformers in a bf16 model).
MOE_ROUTER = os.environ.get("GEMMA4_MOE_ROUTER", "fp32").strip().lower()
# Prefill kernel: sum a token's routed-expert outputs in float32 ("fp32", default) or in bf16 ("bf16").
MOE_CTE_ACC = os.environ.get("GEMMA4_MOE_CTE_ACC", "fp32").strip().lower()

_PREFILL_CHOICES = ("auto", "cte", "tkg", "torch")
_DECODE_CHOICES = ("auto", "tkg", "torch", "sel")
_ROUTER_CHOICES = ("fp32", "hf")
# Selective moe_tkg (routed experts only) takes at most 128 tokens; the all-expert mode tiles any T (simulator: T 512).
_TKG_SELECTIVE_MAX_TOKENS = 128
_CTE_SMALL_BLOCK_MAX_TOKENS = 1024


def _cte_tokens(tokens: int) -> int:
    """Token count the prefill kernel path runs at: the next power of two (at least 128) up to 2048, else the next
    multiple of 128. The serving buckets (512, 1024, 2048, 4096, ...) are unchanged."""
    if tokens <= 2048:
        return max(128, 1 << (tokens - 1).bit_length())
    return -(-tokens // 128) * 128


def _check_env():
    for name, value, choices in (
        ("GEMMA4_MOE_PREFILL", MOE_PREFILL, _PREFILL_CHOICES),
        ("GEMMA4_MOE_DECODE", MOE_DECODE, _DECODE_CHOICES),
        ("GEMMA4_MOE_ROUTER", MOE_ROUTER, _ROUTER_CHOICES),
        ("GEMMA4_MOE_CTE_ACC", MOE_CTE_ACC, ("fp32", "bf16")),
    ):
        if value not in choices:
            raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    if MOE_HIDDEN_TILE not in (128, 512):
        raise ValueError(
            f"GEMMA4_MOE_HIDDEN_TILE must be 128 or 512, got {MOE_HIDDEN_TILE}"
        )


def _gate_up_loader(intermediate_size, num_shards, padded_hidden, padded_inter):
    """Checkpoint ``experts.gate_up_proj [E, 2I, H]`` -> this rank's ``[E, H_p, 2, I_p]``."""

    def transform(slices, rank):
        start, shard = expert_shard_rows(intermediate_size, rank, num_shards)
        gate = slices[0][:, start : start + shard, :]
        up = slices[0][
            :, intermediate_size + start : intermediate_size + start + shard, :
        ]
        return pack_expert_gate_up(gate, up, padded_hidden, padded_inter)

    return SafetensorsWeightLoader(transform=transform)


def _down_loader(intermediate_size, num_shards, padded_hidden, padded_inter):
    """Checkpoint ``experts.down_proj [E, H, I]`` -> this rank's ``[E, I_p, H_p]``."""

    def transform(slices, rank):
        start, shard = expert_shard_rows(intermediate_size, rank, num_shards)
        return pack_expert_down(
            slices[0][:, :, start : start + shard], padded_hidden, padded_inter
        )

    return SafetensorsWeightLoader(transform=transform)


def _float32_loader():
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:].float())


class Gemma4MoE(nn.Module):
    """Router and routed experts of one Gemma 4 MoE layer; ``forward`` returns this rank's partial expert output."""

    # Parameters kept in float32 whatever the model dtype (load_weights does not cast them).
    FLOAT32_PARAMS = ("router_proj_weight", "router_scale", "per_expert_scale")

    def __init__(self, config, layer_idx: int):
        super().__init__()
        _check_env()
        self.layer_idx = layer_idx
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k_experts
        self.eps = config.rms_norm_eps
        self.dtype = config.torch_dtype
        self.intermediate_size = config.moe_intermediate_size
        if self.intermediate_size % self.world_size:
            raise ValueError(
                f"Gemma 4 MoE: moe_intermediate_size={self.intermediate_size} is not divisible by TP={self.world_size}"
            )
        self.intermediate_size_per_rank = self.intermediate_size // self.world_size
        self.padded_hidden_size, self.padded_intermediate_size = moe_padded_sizes(
            self.hidden_size, self.intermediate_size_per_rank, MOE_HIDDEN_TILE
        )
        E, H = self.num_experts, self.hidden_size
        H_p, I_p = self.padded_hidden_size, self.padded_intermediate_size

        self.router_proj_weight = nn.Parameter(
            torch.empty(E, H, dtype=torch.float32), requires_grad=False
        )
        self.router_scale = nn.Parameter(
            torch.ones(H, dtype=torch.float32), requires_grad=False
        )
        self.per_expert_scale = nn.Parameter(
            torch.ones(E, dtype=torch.float32), requires_grad=False
        )
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(E, H_p, 2, I_p, dtype=self.dtype), requires_grad=False
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(E, I_p, H_p, dtype=self.dtype), requires_grad=False
        )

        for p in (self.router_proj_weight, self.router_scale, self.per_expert_scale):
            set_weight_loader(p, _float32_loader())
        set_weight_loader(
            self.gate_up_proj_weight,
            _gate_up_loader(self.intermediate_size, self.world_size, H_p, I_p),
        )
        set_weight_loader(
            self.down_proj_weight,
            _down_loader(self.intermediate_size, self.world_size, H_p, I_p),
        )

        if layer_idx == 0:
            logger.info(
                "Gemma 4 MoE: %d experts, top-%d, I %d per rank (padded %d), H %d (padded %d); prefill=%s decode=%s "
                "router=%s",
                E,
                self.top_k,
                self.intermediate_size_per_rank,
                I_p,
                H,
                H_p,
                MOE_PREFILL,
                MOE_DECODE,
                MOE_ROUTER,
            )

    # -- router --

    def route(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Affinities ``[T, E]`` (float32) and indices ``[T, K]`` (int32) from the raw residual."""
        return moe_router_torch(
            residual,
            self.router_proj_weight,
            self.router_scale,
            self.per_expert_scale,
            self.top_k,
            self.eps,
            hf_rounding_dtype=self.dtype if MOE_ROUTER == "hf" else None,
        )

    # -- path selection --

    @staticmethod
    def _lnc() -> int:
        # The process LNC also in CPU mode, so NEURON_LOGICAL_NC_CONFIG=2 runs the LNC-2 prefill kernel in the simulator.
        return get_logical_nc_config()

    def _tkg_kernel_ok(self, x: torch.Tensor) -> bool:
        return (
            can_run_kernel(x)
            and self.down_proj_weight.dtype == torch.bfloat16
            and self.padded_hidden_size % 128 == 0
            and self.padded_intermediate_size >= 128
        )

    def _sel_kernel_ok(self, x: torch.Tensor) -> bool:
        from .kernels.moe_sel_decode import supported

        return (
            can_run_kernel(x)
            and self.down_proj_weight.dtype == torch.bfloat16
            and supported(
                x.shape[0],
                self.padded_hidden_size,
                self.padded_intermediate_size,
                self.num_experts,
            )
        )

    def _cte_kernel_ok(self, x: torch.Tensor) -> bool:
        return (
            can_run_kernel(x)
            and self._lnc() == 2
            and self.down_proj_weight.dtype == torch.bfloat16
            and self.padded_hidden_size % 512 == 0
            and self.padded_intermediate_size >= 128
            and self.padded_intermediate_size % 16 == 0
        )

    def _warn_fallback(self, what: str):
        if self.layer_idx == 0:
            logger.warning(
                "Gemma 4 MoE: %s runs on the torch path (every expert on every token)",
                what,
            )

    def prefill_path(self, x: torch.Tensor) -> str:
        if MOE_PREFILL == "torch":
            return "torch"
        if MOE_PREFILL == "tkg":
            if can_run_kernel(x) and self.down_proj_weight.dtype == torch.bfloat16:
                return "tkg"
        elif self._cte_kernel_ok(x):
            return "cte"
        if MOE_PREFILL != "auto" or can_run_kernel(x):
            self._warn_fallback(
                f"prefill (GEMMA4_MOE_PREFILL={MOE_PREFILL}, {x.shape[0]} tokens, LNC {self._lnc()})"
            )
        return "torch"

    def decode_path(self, x: torch.Tensor) -> str:
        if MOE_DECODE == "sel" and self._sel_kernel_ok(x):
            return "sel"
        if MOE_DECODE != "torch" and self._tkg_kernel_ok(x):
            return "tkg"
        if MOE_DECODE != "auto" or can_run_kernel(x):
            if MOE_DECODE != "torch":
                self._warn_fallback(f"decode ({x.shape[0]} tokens)")
        return "torch"

    # -- forward --

    def forward(
        self,
        residual: torch.Tensor,
        expert_input: torch.Tensor,
        is_prefill: bool,
        positions: torch.Tensor | None = None,
        real_tokens: torch.Tensor | None = None,
        token_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """This rank's partial expert output ``[T, H]``.

        ``residual``: the raw residual (router input), ``expert_input``: ``pre_feedforward_layernorm_2(residual)``; both
        hold every token (the layer all-gathers the prefill shard first). ``positions``: ``[T]`` positions of those
        tokens (prefill). ``token_valid``: ``[T]`` bool, False on decode bucket padding rows (passed only with
        ``GEMMA4_MOE_DECODE=sel``).

        On the ``moe_cte`` prefill path, bucket padding rows get zero affinities (``prefill_padding_mask``), so they
        take no expert block, as the plugin's gpt-oss model does with ``padding_mask``. Routed like real rows, the
        hundreds of identical padding rows of a short prompt fill blocks that the kernel runs next to the real tokens'
        blocks, and on trn2 that made the real rows' expert output change from run to run (Task 048). The torch and
        moe_tkg paths compute each row on its own, so padding cannot reach a real row there and their graphs are left
        unchanged. A NaN row (garbage in unused padding) gets zero affinities: NaN != 0 would route it to every expert
        and overflow the blockwise mapping.
        """
        affinities, expert_index = self.route(residual)
        affinities = torch.where(affinities == affinities, affinities, 0.0)
        x = expert_input.to(self.dtype)
        if self.padded_hidden_size > self.hidden_size:
            x = nn.functional.pad(x, (0, self.padded_hidden_size - self.hidden_size))

        path = self.prefill_path(x) if is_prefill else self.decode_path(x)
        if path == "sel":
            from .kernels.moe_sel_decode import moe_sel_decode, zero_padding_rows

            if token_valid is not None:
                # Padding rows route to no expert, so they load no expert weights.
                affinities = zero_padding_rows(affinities, token_valid)

            # Every rank holds all experts (I-sharding), so the expert group is 0. The affinities are passed
            # in bf16 (moe_tkg takes them in float32).
            rank_id = torch.zeros((1, 1), dtype=torch.int32, device=x.device)
            out = moe_sel_decode(
                x,
                self.gate_up_proj_weight,
                self.down_proj_weight,
                affinities,
                rank_id,
                self.top_k,
                self._lnc(),
            )
        elif path == "cte":
            if real_tokens is not None:
                # Packed prefill: the first real_tokens rows are real, the rest is bucket padding.
                rows = torch.arange(
                    x.shape[0], device=x.device, dtype=real_tokens.dtype
                )
                real = rows < real_tokens.reshape(1)
                affinities = affinities * real.to(affinities.dtype).unsqueeze(1)
            elif positions is not None:
                real = prefill_padding_mask(positions.reshape(-1))
                affinities = affinities * real.to(affinities.dtype).unsqueeze(1)
            out = self._experts_cte(x, affinities)
        elif path == "tkg":
            use_all = (
                is_prefill
                or x.shape[0] > _TKG_SELECTIVE_MAX_TOKENS
                or x.shape[0] * self.top_k / self.num_experts >= MOE_SELECTIVE_THRESHOLD
            )
            out = self._experts_tkg(x, affinities, expert_index, use_all)
        else:
            out = geglu_experts_torch(
                x, self.gate_up_proj_weight, self.down_proj_weight, affinities
            )
        return out[:, : self.hidden_size]

    def _experts_tkg(self, x, affinities, expert_index, use_all_experts: bool):
        """``NF.moe_tkg``: the routed experts of each token (fp32 affinities, in-range indices), or every expert."""
        rank_id = None
        if use_all_experts:
            # Every rank holds all experts (I-sharding), so the local expert range starts at 0.
            expert_index = torch.zeros_like(expert_index)
            rank_id = torch.zeros((1, 1), dtype=torch.int32, device=x.device)
        return NF.moe_tkg(
            hidden_input=x,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            expert_affinities=affinities,
            expert_index=expert_index,
            is_all_expert=use_all_experts,
            rank_id=rank_id,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.GELU_Tanh_Approx,
        )

    def _block_size(self, tokens: int) -> int:
        if MOE_BLOCK_SIZE:
            return MOE_BLOCK_SIZE
        return 128 if tokens <= _CTE_SMALL_BLOCK_MAX_TOKENS else 256

    def _experts_cte(self, x, affinities):
        """Blockwise prefill over the routed experts only (vendored GELU-tanh moe_cte shard_on_block)."""
        from .kernels.moe_prefill import moe_cte_gelu

        tokens = x.shape[0]
        # Zero rows of zero affinity (they take no expert block), dropped after: the kernel works on whole 128-row token
        # tiles, and the mapping kernel of NF.build_blockwise_mapping flattens in rows of min(128, T // 16), which must
        # divide its output length (a power of two up to 2048 tokens, a multiple of 128 above).
        pad = _cte_tokens(tokens) - tokens
        if pad:
            x = nn.functional.pad(x, (0, 0, 0, pad))
            affinities = nn.functional.pad(affinities, (0, 0, 0, pad))
        block_size = self._block_size(tokens)
        affinities_masked, token_position_to_id, block_to_expert, _ = (
            NF.build_blockwise_mapping(
                expert_affinities=affinities,
                num_local_experts=self.num_experts,
                num_experts_per_token=self.top_k,
                block_size=block_size,
                moe_group=self.tp_group,
                tp_degree=self.world_size,
            )
        )
        return moe_cte_gelu(
            x,
            affinities_masked,
            self.gate_up_proj_weight,
            self.down_proj_weight,
            token_position_to_id,
            block_to_expert,
            block_size,
            self._lnc(),
            fp32_accumulation=MOE_CTE_ACC == "fp32",
        )[:tokens]
