# SPDX-License-Identifier: Apache-2.0
"""Synthetic Kimi-like hybrid (recurrent + attention) model for Model Runner V2 tests.

The model has no weights and no matrix multiplications. Each output token is an
exact function of the token history of the request (see ``hybrid_reference``).
Each recurrent layer keeps its hash and its token windows in the paged
recurrent state cache. A salt pattern over the global (unsharded) element index
marks each state element. Each attention layer keeps the token and the position
of each key in a key-only (MLA-like latent) paged KV cache. Each step checks
each cache value that it reads. A wrong page, a stale page, a partial copy, or a
wrong tensor-parallel slice gives ``FAIL_TOKEN`` or a token that is different
from ``expected_continuation``.

The layout is like Kimi Linear. Each recurrent layer has a fused q/k/v
convolution state in bfloat16 and a float32 recurrent state of 16 heads. Each
attention layer keeps one replicated latent vector per token. The state tensors
come from the config, so the test can change the geometry.

The forward is a static graph. It uses only tensor operations, float32 integer
arithmetic below ``2**24``, and power-of-two moduli. Model Runner V2 compiles
it like a real model.

WARNING: Testing only. Not for production inference. The registry adds it only
with ``VLLM_NEURON_SYNTHETIC_MODEL=1``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
from torch import nn

from vllm_neuron.model.kv_cache import (
    RECURRENT_STATE_CHECKPOINT_EACH_TOKEN,
    KVSpec,
    LayerSpec,
    RecurrentLayerSpec,
    paged_slot_indices,
)

from . import hybrid_reference as ref

logger = logging.getLogger(__name__)

SYNTHETIC_HYBRID_MODEL_PATH = str(Path(__file__).parent / "synthetic_hybrid_config")

_TORCH_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
# A float32 hash element holds a 16-bit value. A bfloat16 element holds a byte.
_FP32_STATE_MOD = 65536
_BYTE_MOD = 256
_MAX_CONTEXT = ref.MAX_POSITIONS + 1
# Sum a long axis in blocks of this many entries. Each block sum of values
# below 4096 stays below 2**24.
_SCAN_BLOCK = 4096


def _fmod(x: torch.Tensor, modulus: int) -> torch.Tensor:
    """Return ``x mod modulus`` for a power-of-two modulus, exactly."""
    return x - torch.floor(x * (1.0 / modulus)) * modulus


def _exact_cumsum(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Return the cumulative sum of integer values in ``[0, 4096)``, exactly.

    A compiler can lower a cumulative sum to a matrix multiplication with
    bfloat16 inputs. Sum the low and the high bytes separately, so that each
    input is exact in bfloat16. Give a maximum of 4096 entries along ``dim``.
    Then each partial sum stays below ``2**24``.
    """
    low = _fmod(values, 256)
    high = torch.floor(values * (1.0 / 256))
    return torch.cumsum(low, dim=dim) + 256.0 * torch.cumsum(high, dim=dim)


def _blocked_mod_cumsum(values: torch.Tensor, modulus: int) -> torch.Tensor:
    """Return the cumulative sum along dim 1 mod ``modulus``, exactly.

    ``values`` has the shape ``[rows, n]`` and holds integers in
    ``[0, modulus)``. The function sums blocks of ``_SCAN_BLOCK`` entries.
    Then it adds the sum of the blocks before, with each block sum reduced mod
    ``modulus`` first.
    """
    rows, length = values.shape
    if length <= _SCAN_BLOCK:
        return _fmod(_exact_cumsum(values, dim=1), modulus)
    blocks = -(-length // _SCAN_BLOCK)
    padded = torch.nn.functional.pad(values, (0, blocks * _SCAN_BLOCK - length))
    padded = padded.reshape(rows, blocks, _SCAN_BLOCK)
    inner = _fmod(_exact_cumsum(padded, dim=2), modulus)
    totals = inner[:, :, -1]
    before = _fmod(_exact_cumsum(totals, dim=1) - totals, modulus)
    out = _fmod(inner + before[:, :, None], modulus)
    return out.reshape(rows, blocks * _SCAN_BLOCK)[:, :length]


def _blocked_any_cumsum(flags: torch.Tensor) -> torch.Tensor:
    """Return whether a flag at or before each entry of dim 1 is set.

    ``flags`` has the shape ``[rows, n]`` and holds 0 or 1.
    """
    rows, length = flags.shape
    if length <= _SCAN_BLOCK:
        return _exact_cumsum(flags, dim=1) > 0
    blocks = -(-length // _SCAN_BLOCK)
    padded = torch.nn.functional.pad(flags, (0, blocks * _SCAN_BLOCK - length))
    padded = padded.reshape(rows, blocks, _SCAN_BLOCK)
    inner = _exact_cumsum(padded, dim=2)
    totals = (inner[:, :, -1] > 0).to(flags.dtype)
    before = _exact_cumsum(totals, dim=1) - totals
    out = (inner + before[:, :, None]) > 0
    return out.reshape(rows, blocks * _SCAN_BLOCK)[:, :length]


def _term_rec(
    tokens: torch.Tensor, positions: torch.Tensor, layer: int
) -> torch.Tensor:
    weight = _fmod(_fmod(positions, 256) * 37.0 + 11.0, 256) + 1.0
    return _fmod(weight * (tokens + float(ref.recurrent_salt(layer))), ref.HASH_MOD)


def _term_att(
    tokens: torch.Tensor, positions: torch.Tensor, layer: int
) -> torch.Tensor:
    weight = _fmod(_fmod(positions, 256) * 29.0 + 5.0, 256) + 1.0
    return _fmod(weight * (tokens + float(ref.attention_salt(layer))), ref.HASH_MOD)


def _fold(mix: torch.Tensor) -> torch.Tensor:
    y = _fmod(mix, ref.HASH_MOD)
    hi = torch.floor(y * (1.0 / ref.OUTPUT_TOKEN_RANGE))
    return ref.OUTPUT_TOKEN_BASE + _fmod(y + hi * 37.0, ref.OUTPUT_TOKEN_RANGE)


def _mix(
    spec: ref.HybridSpec,
    hashes: dict[int, torch.Tensor],
    windows: dict[tuple[int, int], torch.Tensor],
    digests: dict[int, torch.Tensor],
    positions: torch.Tensor,
) -> torch.Tensor:
    """Return the output token of each state, as float32 (see ``output_token``)."""
    mix = _fmod(_fmod(positions, ref.HASH_MOD) * 13.0, ref.HASH_MOD)
    for layer in spec.recurrent_layers:
        mix = mix + _fmod(
            hashes[layer] * float(ref.hash_multiplier(layer)), ref.HASH_MOD
        )
        for index, state in enumerate(spec.states):
            if state.kind != "conv":
                continue
            window = windows[(layer, index)]
            for tap in range(state.window):
                mix = mix + _fmod(
                    window[..., tap] * float(ref.window_multiplier(layer, index, tap)),
                    ref.HASH_MOD,
                )
    for layer in spec.attention_layers:
        mix = mix + _fmod(
            digests[layer] * float(ref.digest_multiplier(layer)), ref.HASH_MOD
        )
    return _fold(mix)


def _local_index_map(
    local_shape: tuple[int, ...],
    global_shape: tuple[int, ...],
    tp_dim: int | None,
    tp_pieces: tuple[int, ...] | None,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(A, B)``: the global flat index of a local element is ``A + rank * B``."""
    grids = torch.meshgrid(
        *(torch.arange(n, dtype=torch.int64, device="cpu") for n in local_shape),
        indexing="ij",
    )
    strides = [math.prod(global_shape[k + 1 :]) for k in range(len(global_shape))]
    base = torch.zeros(local_shape, dtype=torch.int64, device="cpu")
    step = torch.zeros(local_shape, dtype=torch.int64, device="cpu")
    for dim, grid in enumerate(grids):
        if dim != tp_dim or tp_size == 1:
            base = base + grid * strides[dim]
            continue
        pieces = tp_pieces or (global_shape[dim],)
        global_offset = 0
        local_offset = 0
        mapped = torch.zeros_like(grid)
        width = torch.zeros_like(grid)
        for piece in pieces:
            local_width = piece // tp_size
            inside = (grid >= local_offset) & (grid < local_offset + local_width)
            mapped = torch.where(inside, grid - local_offset + global_offset, mapped)
            width = torch.where(inside, torch.full_like(grid, local_width), width)
            global_offset += piece
            local_offset += local_width
        base = base + mapped * strides[dim]
        step = step + width * strides[dim]
    return base.to(torch.float32), step.to(torch.float32)


def _head_table(num_kv_heads: int, tp_size: int) -> tuple[int, list[list[int]]]:
    """Return the local KV heads and the global head of each local head per rank.

    With more ranks than KV heads, each rank keeps a copy of one head, as a
    replicated MLA latent cache does.
    """
    if tp_size <= num_kv_heads:
        if num_kv_heads % tp_size:
            raise ValueError(
                f"num_key_value_heads={num_kv_heads} does not divide by the "
                f"tensor-parallel size {tp_size}. Select a compatible size."
            )
        local = num_kv_heads // tp_size
        return local, [
            [rank * local + i for i in range(local)] for rank in range(tp_size)
        ]
    return 1, [[rank * num_kv_heads // tp_size] for rank in range(tp_size)]


def _tp_world_size() -> int:
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_world_size,
        )

        return get_tensor_model_parallel_world_size()
    except (AssertionError, RuntimeError, ValueError, ImportError):
        return 1


def _config_dict(hf_config: Any) -> dict:
    if hasattr(hf_config, "to_dict"):
        return hf_config.to_dict()
    if isinstance(hf_config, dict):
        return dict(hf_config)
    raise TypeError(
        f"The synthetic hybrid config has the type {type(hf_config).__name__}. "
        "Give a dict or a config object with a to_dict() method."
    )


def _check_page_alignment(shapes, dtypes) -> None:
    """Refuse a state order whose offsets in a page do not align to the dtypes."""
    offset = 0
    for shape, dtype in zip(shapes, dtypes, strict=True):
        size = torch.empty((), dtype=dtype).element_size()
        if offset % size:
            raise ValueError(
                f"The recurrent layout puts a {dtype} state at byte {offset}. "
                "Order the states so that each offset aligns to its dtype."
            )
        offset += math.prod(shape) * size
    largest = max(torch.empty((), dtype=d).element_size() for d in dtypes)
    if offset % largest:
        raise ValueError(
            f"The recurrent layout has a {offset}-byte page that does not align "
            f"to {largest} bytes. Change a state shape."
        )


def build_kv_spec(spec: ref.HybridSpec, tp_size: int) -> KVSpec:
    """Return the per-rank cache specification of the synthetic hybrid model.

    Args:
        spec: The synthetic hybrid layer structure.
        tp_size: The tensor-parallel size.

    Returns:
        One ``RecurrentLayerSpec`` or key-only ``LayerSpec`` for each decoder
        layer.

    Example:
        >>> spec = ref.HybridSpec.from_config(SYNTHETIC_HYBRID_MODEL_PATH)
        >>> [type(layer).__name__ for layer in build_kv_spec(spec, 8).layers][:4]
        ['RecurrentLayerSpec', 'RecurrentLayerSpec', 'RecurrentLayerSpec', 'LayerSpec']
    """
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    spec.validate(tp_size)
    local_heads, _ = _head_table(spec.num_kv_heads, tp_size)
    shapes = tuple(state.local_shape(tp_size) for state in spec.states)
    dtypes = tuple(_TORCH_DTYPES[state.dtype] for state in spec.states)
    _check_page_alignment(shapes, dtypes)
    layers: list = []
    for layer, kind in enumerate(spec.layers):
        if kind == ref.ATTENTION:
            layers.append(
                LayerSpec(
                    name=f"layers.{layer}.self_attn",
                    num_kv_heads=local_heads,
                    head_size=spec.head_dim,
                    dtype=torch.bfloat16,
                    key_only=True,
                )
            )
            continue
        layers.append(
            RecurrentLayerSpec(
                name=f"layers.{layer}.linear_attn",
                state_shapes=shapes,
                state_dtypes=dtypes,
                state_names=tuple(state.name for state in spec.states),
                # vLLM serves the Kimi delta attention with this backend.
                state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
                state_tp_replicated=tp_size > 1
                and all(state.tp_dim is None for state in spec.states),
                state_num_prefill_checkpoint_blocks=1,
                state_prefill_checkpoint_alignment=spec.prefill_checkpoint_alignment,
            )
        )
    return KVSpec(layers=layers)


class _RunnerConfig:
    """Give the runner the config fields it reads, and forward the rest to the spec."""

    def __init__(self, spec, torch_dtype):
        self._spec = spec
        self.torch_dtype = torch_dtype

    def __getattr__(self, name):
        return getattr(self._spec, name)


class _RecurrentCache(nn.Module):
    """Hold the bound state cache of one recurrent layer.

    The runner forward adapter finds this module by ``state_cache_bases``.
    """

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None
        self.state_cache_group: int | None = None


class _AttentionCache(nn.Module):
    """Hold the bound KV cache of one attention layer.

    The runner forward adapter finds this module by ``k_cache`` and ``v_cache``.
    A key-only layer keeps ``v_cache`` at ``None``.
    """

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None


class _StateCodec:
    """Static salt and index tensors of one rank, for each cached tensor."""

    def __init__(self, spec: ref.HybridSpec, tp_size: int) -> None:
        self.spec = spec
        self.tp_size = tp_size
        self.local_heads, self.head_table = _head_table(spec.num_kv_heads, tp_size)
        self.tensors: dict[str, torch.Tensor] = {}
        for index, state in enumerate(spec.states):
            if state.kind == "hash":
                base, step = _local_index_map(
                    state.local_shape(tp_size),
                    state.shape,
                    state.tp_dim,
                    state.tp_pieces,
                    tp_size,
                )
                base, step = base.reshape(-1), step.reshape(-1)
            else:
                # Map the local channels of a (channels, window) state.
                split = state.tp_dim == 0
                base, step = _local_index_map(
                    (state.local_shape(tp_size)[0],),
                    (state.shape[0],),
                    0 if split else None,
                    state.tp_pieces if split else None,
                    tp_size,
                )
            self.tensors[f"{index}.A"] = base
            self.tensors[f"{index}.B"] = step
        self.tensors["heads"] = torch.tensor(
            self.head_table, dtype=torch.float32, device="cpu"
        )
        self.device = torch.device("cpu")

    def to(self, device: torch.device) -> None:
        self.tensors = {k: v.to(device) for k, v in self.tensors.items()}
        self.device = device

    def _global_index(self, index: int, rank: torch.Tensor) -> torch.Tensor:
        return self.tensors[f"{index}.A"] + rank * self.tensors[f"{index}.B"]

    def hash_salt(self, index: int, layer: int, rank: torch.Tensor) -> torch.Tensor:
        """Return the salt of each flat element of one float32 hash state."""
        g = self._global_index(index, rank)
        return _fmod(
            _fmod(g, 4096) * 13.0
            + torch.floor(g * (1.0 / 4096)) * 7.0
            + float(layer * 911 + index * 97 + 5),
            _FP32_STATE_MOD,
        )

    def conv_salt(
        self, index: int, layer: int, state: ref.StateSpec, rank: torch.Tensor
    ) -> torch.Tensor:
        """Return the ``[window, channels]`` salt of one bfloat16 convolution state."""
        gc = self._global_index(index, rank)
        taps = torch.arange(state.window, dtype=torch.float32, device=gc.device)
        channel_part = _fmod(gc, 256) * 5.0 + torch.floor(gc * (1.0 / 256)) * 3.0
        return _fmod(
            channel_part[None, :]
            + taps[:, None] * 61.0
            + float(layer * 29 + index * 11 + 2),
            _BYTE_MOD,
        )

    def key_salt(self, layer: int, rank: torch.Tensor) -> torch.Tensor:
        """Return the ``[local_heads, head_dim]`` key salt of one attention layer."""
        heads = torch.index_select(
            self.tensors["heads"], 0, rank.reshape(-1)[:1].to(torch.int64)
        ).reshape(-1)
        dims = torch.arange(
            self.spec.head_dim, dtype=torch.float32, device=heads.device
        )
        return _fmod(
            heads[:, None] * 17.0 + dims[None, :] * 7.0 + float(layer * 31 + 3),
            _BYTE_MOD,
        )


def _token_valid_mask(
    positions: torch.Tensor, row_active: torch.Tensor
) -> torch.Tensor:
    """Mark the real tokens of a runner-padded ``[rows, seq]`` batch.

    Real positions are consecutive. The runner pads a row with its last
    position or with zero.
    """
    seq = positions.shape[1]
    index = torch.arange(seq, dtype=positions.dtype, device=positions.device)
    expected = positions[:, :1] + index[None, :]
    return (positions == expected) & row_active[:, None]


class SyntheticHybridNeuronModel(nn.Module):
    """Synthetic hybrid model that implements the Model Runner V2 interfaces.

    WARNING: Not for production inference. The registry adds it only with
    ``VLLM_NEURON_SYNTHETIC_MODEL=1``.
    """

    # vLLM reads these class attributes to configure a hybrid model.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True
    supports_mamba_prefix_caching: ClassVar[Literal[True]] = True
    is_text_generation_model: ClassVar[bool] = True
    # The model writes one recurrent state per verified token when the verify
    # metadata asks for it, so Model Runner V2 can serve MTP with it.
    supports_recurrent_state_checkpoints: ClassVar[Literal[True]] = True
    neuron_compile_fullgraph = True

    def __init__(
        self,
        spec: ref.HybridSpec | None = None,
        neuron_config=None,
        *,
        tp_size: int | None = None,
        use_tp_collectives: bool | None = None,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        # vLLM finds a generative model by the ``vllm_config`` keyword of
        # ``__init__``. Without it, vLLM selects the pooling runner for an
        # architecture name that ends in "Model".
        del prefix
        super().__init__()
        if spec is None:
            if vllm_config is None:
                raise ValueError(
                    "SyntheticHybridNeuronModel got no spec and no vllm_config. "
                    "Give a HybridSpec or a vllm_config."
                )
            spec = ref.HybridSpec.from_config(
                _config_dict(vllm_config.model_config.hf_config)
            )
        self.spec = spec
        self.tp_size = _tp_world_size() if tp_size is None else tp_size
        spec.validate(self.tp_size)
        self.use_tp_collectives = (
            self.tp_size > 1 if use_tp_collectives is None else use_tp_collectives
        )
        # The runner reads config.hidden_size and config.torch_dtype. The draft
        # precompile makes its hidden-state placeholder from them. step()
        # returns bfloat16 hidden states.
        self.config = _RunnerConfig(spec, torch.bfloat16)
        self.neuron_config = neuron_config
        self.on_device_sampling = (
            neuron_config is None
            or getattr(neuron_config, "on_device_sampling_config", None) is not None
        )
        self.gather_logits = bool(
            neuron_config is not None
            and (
                getattr(neuron_config, "max_logprobs", 0) != 0
                or getattr(neuron_config, "debug_logits_dir", None) is not None
            )
        )
        self.return_mtp_hidden_states = False
        self.kv_spec = build_kv_spec(spec, self.tp_size)
        self.codec = _StateCodec(spec, self.tp_size)
        self.recurrent = nn.ModuleDict()
        self.attention = nn.ModuleDict()
        for layer, kind in enumerate(spec.layers):
            if kind == ref.ATTENTION:
                self.attention[str(layer)] = _AttentionCache(
                    f"layers.{layer}.self_attn"
                )
            else:
                self.recurrent[str(layer)] = _RecurrentCache(
                    f"layers.{layer}.linear_attn"
                )
        self._groups: list[tuple[tuple[torch.Tensor, ...], list[int]]] = []

    # ── Construction and vLLM class hooks ─────────────────────────────────

    @classmethod
    def from_configs(cls, hf_config, neuron_config=None) -> SyntheticHybridNeuronModel:
        """Build the model from the HF config and the Neuron config."""
        return cls(ref.HybridSpec.from_config(_config_dict(hf_config)), neuron_config)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config) -> list:
        """Return the per-rank state geometry of each recurrent layer.

        The platform aligns the attention block to the largest state page.
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        spec = ref.HybridSpec.from_config(
            _config_dict(vllm_config.model_config.hf_config)
        )
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return [
            MambaSpec(
                block_size=-1,
                shapes=layer.state_shapes,
                dtypes=layer.state_dtypes,
                mamba_type=layer.state_backend_type,
                num_prefill_checkpoint_blocks=layer.state_num_prefill_checkpoint_blocks,
                prefill_checkpoint_alignment=layer.state_prefill_checkpoint_alignment,
                num_heads=layer.state_num_heads,
                tokens_per_state=layer.state_tokens_per_state,
                tp_replicated=layer.state_tp_replicated,
            )
            for layer in build_kv_spec(spec, tp_size).layers
            if isinstance(layer, RecurrentLayerSpec)
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        """Return the state shapes of the first recurrent layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        """Return the state dtypes of the first recurrent layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

    def load_weights(
        self, model_name_or_path: str, device=None, download_dir=None
    ) -> None:
        """Load nothing. Move the static salt tables to the device."""
        del model_name_or_path, download_dir
        if device is not None:
            self.codec.to(torch.device(device))

    def enable_mtp_hidden_states(self) -> None:
        """Return the per-token state as hidden states, for the MTP draft."""
        self.return_mtp_hidden_states = True

    def get_kv_spec(self) -> KVSpec:
        """Return the per-rank cache specification."""
        return self.kv_spec

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the attention key views and the recurrent state views."""
        from vllm_neuron.functional.recurrent_state import (
            prepare_mamba_state_cache_access,
        )

        groups: dict[tuple, int] = {}
        self._groups = []
        device = None
        for layer_spec in self.kv_spec.layers:
            views = kv_caches.get(layer_spec.name)
            if views is None:
                raise KeyError(f"The cache for {layer_spec.name} is not initialized.")
            layer = int(layer_spec.name.split(".")[1])
            device = views[0].device
            if isinstance(layer_spec, RecurrentLayerSpec):
                if len(views) != len(layer_spec.state_shapes):
                    raise ValueError(
                        f"The cache for {layer_spec.name} has {len(views)} state "
                        f"views. Give {len(layer_spec.state_shapes)} views."
                    )
                for view, shape, dtype in zip(
                    views, layer_spec.state_shapes, layer_spec.state_dtypes, strict=True
                ):
                    if tuple(view.shape[1:]) != tuple(shape) or view.dtype != dtype:
                        raise ValueError(
                            f"The state view of {layer_spec.name} has the shape "
                            f"{tuple(view.shape[1:])} {view.dtype}. Use "
                            f"{tuple(shape)} {dtype}."
                        )
                bases, layout = prepare_mamba_state_cache_access(views)
                cache = self.recurrent[str(layer)]
                cache.state_cache_bases = tuple(bases)
                cache.state_cache_layout = layout
                key = tuple((b.device, b.untyped_storage()._cdata) for b in bases)
                if key not in groups:
                    groups[key] = len(self._groups)
                    self._groups.append((tuple(bases), []))
                cache.state_cache_group = groups[key]
                self._groups[groups[key]][1].append(layer)
                continue
            # LayerSpec.key_only: a key-only layer gets a 1-element list.
            if len(views) != 1:
                raise ValueError(
                    f"The cache for {layer_spec.name} has {len(views)} tensors, "
                    "but a key-only layer needs 1. Bind the key cache only."
                )
            cache = self.attention[str(layer)]
            cache.k_cache = views[0]
            if cache.k_cache.ndim != 4 or cache.k_cache.shape[1:] != (
                self.codec.local_heads,
                cache.k_cache.shape[2],
                self.spec.head_dim,
            ):
                raise ValueError(
                    f"The key cache of {layer_spec.name} has the shape "
                    f"{tuple(cache.k_cache.shape)}. Use [blocks, "
                    f"{self.codec.local_heads}, block_size, {self.spec.head_dim}]."
                )
        if device is not None and device != self.codec.device:
            self.codec.to(device)
        logger.info(
            "[SyntheticHybrid] bind_kv_cache: %s, tp=%d, %d recurrent layers in "
            "%d pools, %d attention layers.",
            self.spec.name,
            self.tp_size,
            len(self.recurrent),
            len(self._groups),
            len(self.attention),
        )

    # ── Forward ───────────────────────────────────────────────────────────

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return zero embeddings. The model reads the token IDs directly."""
        return torch.zeros(
            input_ids.shape[0], self.spec.hidden_size, device=input_ids.device
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return zero logits. The forward calculates the logits itself."""
        return torch.zeros(
            hidden_states.shape[0], self.spec.vocab_size, device=hidden_states.device
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        attn_metadata: dict[str, dict[str, Any]] | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        spec_decode_metadata=None,
        **kwargs: Any,
    ):
        """Run one step and return the sampled tokens or the logits."""
        del logit_mask, kwargs
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "The synthetic hybrid model has no in-model rejection sampler. "
                "Serve it on Model Runner V2, which verifies the drafts outside "
                "the model."
            )
        if attn_metadata is None:
            raise ValueError(
                "The synthetic hybrid model got no attn_metadata. Give the "
                "cache metadata of the runner in attn_metadata."
            )
        tokens, hidden = self.step(input_ids, positions, attn_metadata, rank)
        flat_tokens = tokens.reshape(-1)
        if sampling_positions is not None:
            sampled = torch.index_select(
                flat_tokens, 0, sampling_positions.to(torch.int64)
            )
        else:
            sampled = flat_tokens
        logits = None
        if self.gather_logits or not self.on_device_sampling or sampling_params is None:
            logits = (
                torch.nn.functional.one_hot(
                    sampled.to(torch.int64), self.spec.vocab_size
                ).to(torch.float32)
                * 30.0
            )
        if sampling_params is None:
            if self.return_mtp_hidden_states:
                return logits, hidden
            return logits
        sampled = sampled.to(torch.int32)
        if self.return_mtp_hidden_states:
            return sampled, hidden, logits
        return sampled, logits

    def step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict[str, dict[str, Any]],
        rank: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run each layer, update the caches, and return tokens and hidden states.

        Returns:
            ``[rows, seq]`` int64 output tokens and ``[rows * seq, hidden]``
            bfloat16 hidden states.
        """
        spec = self.spec
        first = attn_metadata[self.recurrent[str(spec.recurrent_layers[0])].name]
        rows = first["block_table_tensor"].shape[0]
        if input_ids.numel() % rows:
            raise ValueError(
                f"The token count {input_ids.numel()} does not divide by the "
                f"request count {rows}. Pad each request equally."
            )
        seq = input_ids.numel() // rows
        device = input_ids.device
        rank_f = (
            torch.zeros(1, dtype=torch.float32, device=device)
            if rank is None
            else rank.reshape(-1)[:1].to(torch.float32)
        )
        tok = input_ids.reshape(rows, seq).to(torch.float32)
        pos_i = positions.reshape(rows, seq)
        pos = pos_i.to(torch.float32)
        write_valid = first["recurrent_state_write_valid_mask"].to(torch.bool)
        valid = _token_valid_mask(pos_i, write_valid.any(dim=1))
        valid_f = valid.to(torch.float32)
        n_valid = valid.to(torch.int64).sum(dim=1)
        # k_j: the token count after token j. A padded token repeats the last.
        token_index = torch.arange(seq, dtype=torch.int64, device=device)
        k_after = torch.minimum(token_index[None, :] + 1, n_valid[:, None])
        fail_token = valid & (tok == float(ref.FAIL_TOKEN))
        fail_seen = _exact_cumsum(fail_token.to(torch.float32), dim=1)

        read_states = self._read_recurrent(attn_metadata, rows, device)
        read_fail = torch.zeros(rows, dtype=torch.bool, device=device)
        poison0 = torch.zeros(rows, dtype=torch.bool, device=device)
        hash_k: dict[int, torch.Tensor] = {}
        windows_k: dict[tuple[int, int], torch.Tensor] = {}
        for layer in spec.recurrent_layers:
            meta = attn_metadata[self.recurrent[str(layer)].name]
            warm = meta["recurrent_state_read_valid"].to(torch.bool) & ~meta[
                "recurrent_state_cold"
            ].to(torch.bool)
            h0, p0, windows0, ok = self._decode_layer(layer, read_states[layer], rank_f)
            init = torch.full_like(h0, float(ref.initial_hash(layer)))
            h0 = torch.where(warm, h0, init)
            poison0 = poison0 | (warm & p0)
            read_fail = read_fail | (warm & ~ok)
            terms = _term_rec(tok, pos, layer) * valid_f
            cum = _blocked_mod_cumsum(terms, ref.HASH_MOD)
            hash_k[layer] = _fmod(
                torch.cat((h0[:, None], h0[:, None] + cum), dim=1), ref.HASH_MOD
            )
            for index, window0 in windows0.items():
                window0 = torch.where(warm[:, None], window0, torch.zeros_like(window0))
                width = window0.shape[1]
                padded = torch.cat((window0, tok * valid_f), dim=1)
                gather = (
                    torch.arange(seq + 1, dtype=torch.int64, device=device)[:, None]
                    + torch.arange(width, dtype=torch.int64, device=device)[None, :]
                )
                windows_k[(layer, index)] = padded[:, gather]  # [rows, seq + 1, width]
        poison_k = torch.cat(
            (
                poison0[:, None],
                poison0[:, None] | (fail_seen > 0),
            ),
            dim=1,
        )

        digests: dict[int, torch.Tensor] = {}
        attn_fail = torch.zeros(rows, seq, dtype=torch.bool, device=device)
        for layer in spec.attention_layers:
            cache = self.attention[str(layer)]
            meta = attn_metadata[cache.name]
            digest, bad = self._attention(layer, cache, meta, tok, pos, pos_i, rank_f)
            digests[layer] = digest
            attn_fail = attn_fail | bad

        self._write_recurrent(
            attn_metadata, hash_k, windows_k, poison_k, n_valid, rank_f
        )

        def at_token(values: torch.Tensor) -> torch.Tensor:
            if values.ndim == 2:
                return torch.gather(values, 1, k_after)
            index = k_after[:, :, None].expand(-1, -1, values.shape[2])
            return torch.gather(values, 1, index)

        hashes_j = {layer: at_token(values) for layer, values in hash_k.items()}
        windows_j = {key: at_token(values) for key, values in windows_k.items()}
        poison_j = at_token(poison_k.to(torch.float32)) > 0
        out = _mix(spec, hashes_j, windows_j, digests, pos)
        fail = poison_j | attn_fail | read_fail[:, None]
        hidden = self._encode_hidden(hashes_j, windows_j, digests, pos, fail)
        if self.use_tp_collectives:
            out, fail, hidden = self._tp_consensus(out, fail, hidden)
        out = torch.where(fail, torch.full_like(out, float(ref.FAIL_TOKEN)), out)
        hidden = hidden.reshape(rows * seq, -1).to(torch.bfloat16)
        return out.to(torch.int64), hidden

    # ── Recurrent state cache ─────────────────────────────────────────────

    def _read_recurrent(
        self, attn_metadata, rows: int, device
    ) -> dict[int, list[torch.Tensor]]:
        """Read each recurrent layer before a write, with one call per pool."""
        from vllm_neuron.functional.recurrent_state import (
            read_mamba_state_pages_grouped,
        )

        states: dict[int, list[torch.Tensor]] = {}
        for bases, layers in self._groups:
            reads = []
            for layer in layers:
                cache = self.recurrent[str(layer)]
                meta = attn_metadata[cache.name]
                page_ids = meta["recurrent_state_read_page_ids"].to(torch.int32)
                if page_ids.shape != (rows, 1):
                    raise ValueError(
                        f"The read pages of {cache.name} have the shape "
                        f"{tuple(page_ids.shape)}. Use ({rows}, 1)."
                    )
                cold = meta["recurrent_state_cold"].to(torch.bool)
                reads.append((cache.state_cache_layout, page_ids, cold))
            for layer, pages in zip(
                layers, read_mamba_state_pages_grouped(bases, tuple(reads)), strict=True
            ):
                states[layer] = pages
        if len(states) != len(self.recurrent):
            raise RuntimeError(
                "The recurrent caches are not bound. Call bind_kv_cache()."
            )
        return states

    def _decode_layer(self, layer: int, pages: list[torch.Tensor], rank_f):
        """Decode the read state of one layer and check that it is consistent.

        Returns:
            ``(hash, poison, windows, ok)``. ``windows`` maps a conv state index
            to its ``[rows, window]`` tokens.
        """
        rows = pages[0].shape[0]
        ok = torch.ones(rows, dtype=torch.bool, device=pages[0].device)
        stored = None
        windows: dict[int, torch.Tensor] = {}
        for index, (state, page) in enumerate(
            zip(self.spec.states, pages, strict=True)
        ):
            values = page.to(torch.float32)
            if state.kind == "hash":
                salt = self.codec.hash_salt(index, layer, rank_f)
                h = _fmod(values.reshape(rows, -1) - salt[None, :], _FP32_STATE_MOD)
                value = h[:, 0]
                ok = ok & (h == value[:, None]).all(dim=1)
                ok = ok & (value < 2 * ref.HASH_MOD)
                if stored is not None:
                    ok = ok & (value == stored)
                stored = value
            else:
                salt = self.codec.conv_salt(index, layer, state, rank_f)
                # [rows, channels, window] -> [rows, window, channels]
                taps = values.transpose(1, 2)
                decoded = _fmod(taps - salt[None], _BYTE_MOD)
                high = decoded.amax(dim=2)
                low = decoded.amin(dim=2)
                ok = ok & (high == low).all(dim=1)
                windows[index] = high
        poison = stored >= ref.HASH_MOD
        return stored - poison.to(torch.float32) * ref.HASH_MOD, poison, windows, ok

    def _encode_layer(
        self, layer, hashes, windows, poison, rank_f
    ) -> list[torch.Tensor]:
        """Encode ``[rows, C]`` states of one layer as ``[rows, C, *shape]`` tensors."""
        stored = hashes + poison.to(torch.float32) * ref.HASH_MOD
        out = []
        for index, state in enumerate(self.spec.states):
            dtype = _TORCH_DTYPES[state.dtype]
            if state.kind == "hash":
                salt = self.codec.hash_salt(index, layer, rank_f)
                value = _fmod(stored[..., None] + salt, _FP32_STATE_MOD)
                local = state.local_shape(self.tp_size)
                out.append(value.reshape(*stored.shape, *local).to(dtype))
            else:
                salt = self.codec.conv_salt(index, layer, state, rank_f)
                value = _fmod(windows[index][..., None] + salt, _BYTE_MOD)
                # [r, C, window, channels] -> [r, C, channels, window]
                out.append(value.transpose(-1, -2).contiguous().to(dtype))
        return out

    def _write_recurrent(
        self, attn_metadata, hash_k, windows_k, poison_k, n_valid, rank_f
    ) -> None:
        """Write the output checkpoints of each recurrent layer, one call per pool."""
        from vllm_neuron.functional.recurrent_state import (
            write_mamba_state_pages_grouped,
        )

        for bases, layers in self._groups:
            updates = []
            for layer in layers:
                cache = self.recurrent[str(layer)]
                meta = attn_metadata[cache.name]
                page_ids = meta["recurrent_state_write_page_ids"].to(torch.int32)
                columns = self._checkpoint_counts(
                    cache.name, meta, page_ids.shape[1], n_valid
                )
                index = columns.clamp(min=0, max=hash_k[layer].shape[1] - 1)
                hashes = torch.gather(hash_k[layer], 1, index)
                poison = torch.gather(poison_k.to(torch.float32), 1, index) > 0
                windows = {}
                for (w_layer, w_index), values in windows_k.items():
                    if w_layer != layer:
                        continue
                    expand = index[:, :, None].expand(-1, -1, values.shape[2])
                    windows[w_index] = torch.gather(values, 1, expand)
                states = self._encode_layer(layer, hashes, windows, poison, rank_f)
                updates.append((cache.state_cache_layout, page_ids, tuple(states)))
            write_mamba_state_pages_grouped(bases, tuple(updates))

    @staticmethod
    def _checkpoint_counts(
        name: str, meta, num_columns: int, n_valid: torch.Tensor
    ) -> torch.Tensor:
        """Return the token count of the state that each write column keeps.

        Follow the recurrent metadata contract of ``kv_cache.py``. A verify
        step keeps the state after token ``j`` in column ``j``. An aligned
        prefill with a checkpoint keeps the state after ``offset`` tokens in
        column 0 and the final state in column 1. Another step keeps the final
        state in its one column.
        """
        each_token = meta.get(RECURRENT_STATE_CHECKPOINT_EACH_TOKEN, False)
        if not isinstance(each_token, bool):
            raise TypeError(f"{name}: the per-token checkpoint flag is not a bool.")
        offsets = meta.get("recurrent_state_prefill_checkpoint_offsets")
        if each_token and offsets is not None:
            raise ValueError(f"{name}: the metadata asks for two checkpoint modes.")
        final = n_valid[:, None]
        if each_token:
            column = torch.arange(num_columns, dtype=torch.int64, device=n_valid.device)
            return torch.minimum(column[None, :] + 1, final)
        if offsets is not None:
            if num_columns != 2:
                raise ValueError(
                    f"{name}: a prefill checkpoint step has {num_columns} write "
                    "columns. Use one checkpoint column and one final column."
                )
            checkpoint = torch.minimum(offsets.reshape(-1, 1).to(torch.int64), final)
            return torch.cat((checkpoint, final), dim=1)
        if num_columns != 1:
            raise ValueError(
                f"{name}: a step without checkpoints has {num_columns} write "
                "columns. Use one column."
            )
        return final

    # ── Attention cache ───────────────────────────────────────────────────

    def _attention(self, layer, cache, meta, tok, pos, pos_i, rank_f):
        """Write the keys of this step, then check each key that each token reads.

        Returns:
            ``[rows, seq]`` digests and failure flags.
        """
        k_cache = cache.k_cache
        if k_cache is None:
            raise RuntimeError(f"The KV cache of {cache.name} is not bound.")
        block_size = meta["block_size"]
        block_table = meta["block_table_tensor"]
        slot_mapping = meta["slot_mapping"]
        if k_cache.shape[2] != block_size:
            raise ValueError(
                f"{cache.name}: the metadata block size {block_size} is different "
                f"from the cache block size {k_cache.shape[2]}."
            )
        rows, seq = tok.shape
        heads, dim = self.codec.local_heads, self.spec.head_dim
        salt = self.codec.key_salt(layer, rank_f)  # [heads, dim]
        dims = torch.arange(dim, device=tok.device)
        flat_tok = tok.reshape(-1, 1, 1)
        flat_pos = pos.reshape(-1, 1, 1)
        # Dimensions 1, 2 and 3 keep the position bytes. The others keep the token.
        payload = torch.where(
            dims[None, None, :] == 1,
            _fmod(flat_pos, 256),
            torch.where(
                dims[None, None, :] == 2,
                _fmod(torch.floor(flat_pos * (1.0 / 256)), 256),
                torch.where(
                    dims[None, None, :] == 3,
                    torch.floor(flat_pos * (1.0 / 65536)),
                    flat_tok,
                ),
            ),
        )
        key = _fmod(payload + salt[None], _BYTE_MOD)  # [T, heads, dim]
        blocks, offsets = paged_slot_indices(
            slot_mapping.reshape(-1).to(torch.int64), block_size, k_cache.shape[0]
        )
        num_tokens = blocks.shape[0]
        head_index = torch.arange(heads, dtype=torch.int64, device=tok.device).repeat(
            num_tokens
        )
        blocks = blocks.repeat_interleave(heads)
        offsets = offsets.repeat_interleave(heads)
        k_cache.index_put_(
            (blocks, head_index, offsets), key.reshape(-1, dim).to(k_cache.dtype)
        )

        valid_blocks = (block_table > 0) & (block_table < k_cache.shape[0])
        safe = torch.where(valid_blocks, block_table, torch.zeros_like(block_table)).to(
            torch.int64
        )
        width = safe.shape[1]
        context = width * block_size
        if context > _MAX_CONTEXT:
            raise ValueError(
                f"{cache.name}: the block table covers {context} positions. The "
                f"synthetic hybrid model supports a maximum of {_MAX_CONTEXT}."
            )
        # Read one (block, head, slot) row for each context position. Make
        # the slot IDs from the block table and split them as the write above
        # does. Two index forms cause a problem: a gather of whole blocks, and
        # a slot index that is a constant pattern. With each form, neuronx-cc
        # puts the slot axis on the partitions for the checks below. It then
        # copies the complete cache to a transposed HBM temporary in each
        # step. With a large KV cache, the NEFF does not load. Keep the three index axes
        # adjacent: an index with a slice between two index tensors also
        # transposes the cache.
        in_block = torch.arange(block_size, dtype=torch.int64, device=tok.device)
        read_slots = safe[:, :, None] * block_size + in_block
        read_slots = read_slots.reshape(rows, context)
        slot_block, slot_pos = paged_slot_indices(
            read_slots, block_size, k_cache.shape[0]
        )
        slot_block, slot_pos = slot_block[:, :, None], slot_pos[:, :, None]
        slot_head = torch.arange(heads, dtype=torch.int64, device=tok.device)
        slot_head = slot_head[None, None, :]
        # [rows, context, heads, dim]
        keys = k_cache[slot_block, slot_head, slot_pos].to(torch.float32)
        decoded = _fmod(keys - salt[None, None], _BYTE_MOD)
        token_dims = (dims != 1) & (dims != 2) & (dims != 3)
        key_token = decoded[:, :, 0, 0]  # [rows, context]
        same_token = (
            torch.where(
                token_dims[None, None, None, :],
                decoded == key_token[:, :, None, None],
                torch.ones_like(decoded, dtype=torch.bool),
            )
            .all(dim=3)
            .all(dim=2)
        )
        key_pos = (
            decoded[..., 1] + 256.0 * decoded[..., 2] + 65536.0 * decoded[..., 3]
        )  # [rows, context, heads]
        key_index = torch.arange(context, dtype=torch.float32, device=tok.device)
        right_pos = (key_pos == key_index[None, :, None]).all(dim=2)
        good = (
            same_token & right_pos & valid_blocks.repeat_interleave(block_size, dim=1)
        )
        good_f = good.to(torch.float32)
        terms = _term_att(key_token, key_index[None, :], layer) * good_f
        cum_terms = _blocked_mod_cumsum(terms, ref.HASH_MOD)
        any_bad = _blocked_any_cumsum(1.0 - good_f).to(torch.float32)
        query = pos_i.to(torch.int64)
        in_range = (query >= 0) & (query < context)
        query = query.clamp(min=0, max=context - 1)
        digest = _fmod(torch.gather(cum_terms, 1, query), ref.HASH_MOD)
        bad = (torch.gather(any_bad, 1, query) > 0) | ~in_range
        valid_rows = _token_valid_mask(
            pos_i, torch.ones(rows, dtype=torch.bool, device=tok.device)
        )
        return digest, bad & valid_rows

    # ── Outputs ───────────────────────────────────────────────────────────

    def _encode_hidden(self, hashes, windows, digests, pos, fail) -> torch.Tensor:
        """Encode the state of each token as ``[rows, seq, hidden]`` float32 bytes."""
        fields = [
            _fmod(pos, 256),
            _fmod(torch.floor(pos * (1.0 / 256)), 256),
            torch.floor(pos * (1.0 / 65536)),
            fail.to(torch.float32),
        ]
        for layer in self.spec.recurrent_layers:
            fields.append(_fmod(hashes[layer], 256))
            fields.append(torch.floor(hashes[layer] * (1.0 / 256)))
            for index, state in enumerate(self.spec.states):
                if state.kind == "conv":
                    window = windows[(layer, index)]
                    fields.extend(window[..., tap] for tap in range(state.window))
        for layer in self.spec.attention_layers:
            fields.append(_fmod(digests[layer], 256))
            fields.append(torch.floor(digests[layer] * (1.0 / 256)))
        hidden = torch.stack(fields, dim=-1)
        pad = self.spec.hidden_size - hidden.shape[-1]
        return torch.nn.functional.pad(hidden, (0, pad))

    def _tp_consensus(self, out, fail, hidden):
        """Make each rank give the same token, and FAIL when the ranks disagree.

        The all-reduce sums each token and its square. The sums are
        ``tp * out`` and ``tp * out**2`` only when each rank has the same
        token, so two opposite deviations cannot cancel.
        """
        from vllm.distributed.parallel_state import get_tp_group

        packed = torch.cat(
            (
                out[..., None],
                (out * out)[..., None],
                fail.to(torch.float32)[..., None],
                hidden,
            ),
            dim=-1,
        )
        total = get_tp_group().all_reduce(packed)
        tp = float(self.tp_size)
        disagree = (
            (total[..., 0] != out * tp)
            | (total[..., 1] != out * out * tp)
            | (total[..., 2] > 0)
        )
        hidden = total[..., 3:] * (1.0 / tp)
        hidden = torch.where(disagree[..., None], torch.zeros_like(hidden), hidden)
        return out, fail | disagree, hidden


def decode_hidden(spec: ref.HybridSpec, hidden: torch.Tensor):
    """Decode the ``[rows, hidden]`` per-token states that the target encoded.

    Returns:
        ``(position, fail, hashes, windows, digests)`` as float32 tensors.
    """
    values = hidden.to(torch.float32)
    position = values[:, 0] + 256.0 * values[:, 1] + 65536.0 * values[:, 2]
    fail = values[:, 3] > 0
    column = 4
    hashes: dict[int, torch.Tensor] = {}
    windows: dict[tuple[int, int], torch.Tensor] = {}
    digests: dict[int, torch.Tensor] = {}
    for layer in spec.recurrent_layers:
        hashes[layer] = values[:, column] + 256.0 * values[:, column + 1]
        column += 2
        for index, state in enumerate(spec.states):
            if state.kind == "conv":
                windows[(layer, index)] = values[:, column : column + state.window]
                column += state.window
    for layer in spec.attention_layers:
        digests[layer] = values[:, column] + 256.0 * values[:, column + 1]
        column += 2
    return position, fail, hashes, windows, digests


class SyntheticHybridMTPNeuronModel(nn.Module):
    """Synthetic MTP draft of :class:`SyntheticHybridNeuronModel`.

    The draft decodes the per-token state of the target from the target
    hidden states. It advances that state with each draft token and proposes
    the true next token of the target. At the positions where ``wrong_draft``
    applies, it proposes a wrong token. The verify step must then accept only
    the prefix before it and keep the recurrent checkpoint of the last accepted
    token.

    It reads the layer structure from the target in ``alias_target_head``.

    WARNING: Not for production inference. The registry adds it only with
    ``VLLM_NEURON_SYNTHETIC_MODEL=1``.
    """

    shared_target_weights: tuple[str, ...] = ()
    max_speculative_tokens = 8

    def __init__(
        self,
        hf_config: dict | None = None,
        start_layer_idx: int = 0,
        neuron_config=None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        del prefix
        super().__init__()
        if hf_config is None:
            if vllm_config is None:
                raise ValueError(
                    "SyntheticHybridMTPNeuronModel got no draft config and no "
                    "vllm_config. Give the draft config or a vllm_config."
                )
            hf_config = _config_dict(
                vllm_config.speculative_config.draft_model_config.hf_config
            )
        self.start_layer_idx = start_layer_idx
        self.attn_layer_name = f"layers.{start_layer_idx}.self_attn"
        self.tp_size = _tp_world_size()
        num_kv_heads = int(hf_config.get("num_key_value_heads", 1))
        self.local_heads, _ = _head_table(num_kv_heads, self.tp_size)
        self.head_dim = int(hf_config.get("head_dim", 8))
        self.hidden_size = int(hf_config["hidden_size"])
        self.num_speculative_tokens = 1
        self.kv_fill_only = False
        self.neuron_config = neuron_config
        self.attention = _AttentionCache(self.attn_layer_name)
        self.__dict__["_spec"] = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return zero embeddings. The draft reads the target hidden states."""
        return torch.zeros(
            input_ids.shape[0], self.hidden_size, device=input_ids.device
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Return no logits. The draft forward proposes tokens directly."""
        del hidden_states
        return None

    @classmethod
    def from_configs(cls, config, start_layer_idx: int, neuron_config=None):
        """Build the draft. Its attention layer index is ``start_layer_idx``."""
        return cls(_config_dict(config), start_layer_idx, neuron_config)

    def load_weights(self, checkpoint_path: str, device=None, cache_dir=None) -> None:
        """Load nothing. The draft has no weights."""
        del checkpoint_path, device, cache_dir

    def alias_target_head(self, target_model: nn.Module) -> None:
        """Read the layer structure of the target. The draft shares no weights."""
        spec = getattr(target_model, "spec", None)
        if not isinstance(spec, ref.HybridSpec):
            raise ValueError(
                "The synthetic MTP draft needs a SyntheticHybridNeuronModel target."
            )
        if spec.hidden_size != self.hidden_size:
            raise ValueError(
                f"The draft hidden size {self.hidden_size} is different from the "
                f"target hidden size {spec.hidden_size}."
            )
        self.__dict__["_spec"] = spec

    def get_kv_spec(self) -> KVSpec:
        """Declare the draft attention cache. The draft does not read it."""
        return KVSpec(
            layers=[
                LayerSpec(
                    name=self.attn_layer_name,
                    num_kv_heads=self.local_heads,
                    head_size=self.head_dim,
                    dtype=torch.bfloat16,
                )
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the draft attention cache."""
        views = kv_caches.get(self.attn_layer_name)
        if views is None:
            raise KeyError(f"The cache for {self.attn_layer_name} is not initialized.")
        self.attention.k_cache = views[0]
        self.attention.v_cache = views[1] if len(views) > 1 else None

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        initial_target_hidden_states: torch.Tensor,
        attn_metadata: dict,
        sampling_positions: torch.Tensor,
        rank: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Propose ``K`` drafts per row from the target state at each sampling position."""
        del attn_metadata, rank, kwargs
        spec = self.__dict__["_spec"]
        if spec is None:
            raise RuntimeError("Call alias_target_head() before the draft forward.")
        index = sampling_positions.to(torch.int64)
        hidden = torch.index_select(initial_target_hidden_states, 0, index)
        token = torch.index_select(input_ids.reshape(-1), 0, index).to(torch.float32)
        position = torch.index_select(positions.reshape(-1), 0, index).to(torch.float32)
        _, fail, hashes, windows, digests = decode_hidden(spec, hidden)
        drafts = []
        for _ in range(self.num_speculative_tokens):
            position = position + 1.0
            fail = fail | (token == float(ref.FAIL_TOKEN))
            for layer in spec.recurrent_layers:
                hashes[layer] = _fmod(
                    hashes[layer] + _term_rec(token, position, layer), ref.HASH_MOD
                )
            for key, window in windows.items():
                windows[key] = torch.cat((window[:, 1:], token[:, None]), dim=1)
            for layer in spec.attention_layers:
                digests[layer] = _fmod(
                    digests[layer] + _term_att(token, position, layer), ref.HASH_MOD
                )
            draft = _mix(spec, hashes, windows, digests, position)
            if spec.wrong_draft_period > 0:
                wrong = (
                    _fmod(draft + 3.0 * (position + 1.0), spec.wrong_draft_period) == 0
                )
                shifted = ref.OUTPUT_TOKEN_BASE + _fmod(
                    draft - ref.OUTPUT_TOKEN_BASE + 1.0, ref.OUTPUT_TOKEN_RANGE
                )
                draft = torch.where(wrong, shifted, draft)
            draft = torch.where(
                fail, torch.full_like(draft, float(ref.FAIL_TOKEN)), draft
            )
            drafts.append(draft.to(torch.int32))
            token = draft
        stacked = torch.stack(drafts, dim=1)
        return stacked, stacked, None
