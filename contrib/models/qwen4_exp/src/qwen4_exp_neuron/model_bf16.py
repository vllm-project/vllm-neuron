# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp text model (BF16 / FP8 checkpoints), single rank, and its weight loader.

The model math with explicit per-request state (layers.py) is the reference on CPU. The Model Runner V2 interface
(paged KV, the recurrent state cache, the forward of a runner step) is in v2.py. The tensor / expert parallel layout
is in parallel.py.
"""

import json
import logging
import os
import re

import torch
from torch import nn

from vllm_neuron.model.neuron_config import NeuronConfig

from . import layers as L
from . import v2
from .config import FULL_ATTENTION, Qwen4ExpConfig
from .layers import Qwen4ExpDecoderLayer, Qwen4ExpGatedResidual
from .ngram import NGramLayout, build_ngram_layout
from .parallel import all_gather_last, sharded_lookup, shard_pieces, validate

logger = logging.getLogger(__name__)

__all__ = ["Qwen4ExpForCausalLM", "Qwen4ExpTextModel", "all_gather_last"]

# Checkpoint prefixes (composite Qwen4ExpForConditionalGeneration layout).
_TEXT_PREFIX = "model.language_model."
_SKIPPED_PREFIXES = ("model.visual.", "mtp.")
# The PLE table is stored as `split_ngram_parts` row shards.
_PLE_SHARD = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")
_PLE_TABLE_SUFFIX = ".ple_embedding.ngram_embedding.weight"
# Experts stored as one 2-D tensor per expert (transformers' save_pretrained) instead of the fused 3-D layout.
# The FP8 checkpoint stores this layout too, with 128x128 block scales ``weight_scale_inv``.
_PER_EXPERT = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
# FP8 checkpoint: the PLE table's single per-tensor scale.
_PLE_SCALE = re.compile(r"^(.*\.ngram_embedding)\.weight_scale$")
# Hash constants stored as buffers; build_ngram_layout computes them again, and the loader checks them.
_PLE_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2, torch.float8_e5m2fnuz)


# ── Options that depend on the tensor-parallel degree ──────────────────────────────────────────────────────────────
# Set once, at model construction (before any graph is traced), from the current vLLM config's tensor_parallel_size
# (TP 32 when no vLLM config is in scope, e.g. a model built outside the runner):
#   one copy of the hyper-connection transposes (layers._HCA_ON): below TP 32, where the weights need the room;
#   the PLE n-gram table: a row-sharded model parameter, or below TP 32 in host memory if it does not fit (ple_device);
#   the batch rows of the MTP verify PLE kernels (layers._PLE_VERIFY_KERNEL_MAX_B): 4 below TP 32, 1 at TP 32;
#   the row split of the state write kernel (v2._WRITE_SPLIT_ROWS): at TP 32.
# Every hyper-connection read of the model is tagged with the attention group (the prefill read split by tokens).
def _tp_degree() -> int:
    try:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
    except Exception:  # no vLLM config in scope: TP 32
        return 32
    pc = getattr(vllm_config, "parallel_config", None)
    return int(getattr(pc, "tensor_parallel_size", 32) or 32)


def _apply_tp_options(tp: int) -> None:
    L._HCA_ON = tp < 32
    L._PLE_VERIFY_KERNEL_MAX_B = 4 if tp < 32 else 1
    v2._WRITE_SPLIT_ROWS = tp >= 32


class Qwen4ExpTextModel(nn.Module):
    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        self.config = config
        self.ngram_layouts: dict[int, NGramLayout] = {
            layer_idx: build_ngram_layout(
                config.vocab_size,
                config.ngram_size,
                config.heads_per_ngram,
                config.ngram_vocab_size_base,
                config.make_ngram_vocab_size_divisible_by,
                config.eos_token_id,
                ple_layer_index=i,
                seed=config.seed,
            )
            for i, layer_idx in enumerate(config.ple_layer_indices)
        }
        ngram_rows = {i: lay.padded_vocab_size for i, lay in self.ngram_layouts.items()}
        validate(config, config.tp, list(ngram_rows.values()), config.attn_tp)
        self.embed_tokens = nn.Embedding(config.vocab_size // config.tp_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Qwen4ExpDecoderLayer(config, i, ngram_rows.get(i, 0))
            for i in range(config.num_hidden_layers)
        )
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(config, use_combine=False)

    def forward(self, input_ids, positions, ngram_ids: dict[int, torch.Tensor], state: list[dict],
                num_valid: torch.Tensor | None = None, is_decode: bool = False, embeds: torch.Tensor | None = None):
        """``embeds``: the token embeddings when the caller looked them up already (the host PLE step)."""
        streams = sharded_lookup(self.embed_tokens.weight, input_ids, self.config.tp) if embeds is None else embeds
        streams = streams.repeat(1, 1, self.config.hc_count)
        new_state = []
        for i, layer in enumerate(self.layers):
            streams, s = layer(streams, positions, ngram_ids.get(i), state[i], num_valid, is_decode)
            new_state.append(s)
        return self.hyper_connection_mixer(streams), new_state


class Qwen4ExpForCausalLM(nn.Module):
    """Qwen4-Exp text model + LM head."""

    # Model Runner V2 interface (v2.py).
    get_kv_spec = v2.get_kv_spec
    bind_kv_cache = v2.bind_kv_cache
    forward = v2.forward_v2
    enable_mtp_hidden_states = v2.enable_mtp_hidden_states
    supports_recurrent_state_checkpoints = True

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        tp = _tp_degree()
        _apply_tp_options(tp)
        self.config = config
        self.model = Qwen4ExpTextModel(config)
        if config.tp_size > 1:
            logger.info("[qwen4_exp] TP=%d (experts %d/rank, vocab rows sharded), attention/GDN group=%d",
                        config.tp_size, config.num_experts // config.tp_size, config.attn_tp_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size // config.tp_size, bias=False)
        nc = config.neuron_config
        ods = nc.on_device_sampling_config if nc else None
        # Full logits are also returned when logprobs (or a logits dump) are requested.
        self._gather_logits = nc is not None and (nc.max_logprobs != 0 or nc.debug_logits_dir is not None)
        self._sampler = None
        if ods is not None:
            from vllm.distributed.parallel_state import get_tp_group

            from vllm_neuron.nn.sampler import Sampler

            self._sampler = Sampler(ods, process_group=get_tp_group().device_group)
        L.wio_wrap(self.lm_head)  # decode / verify / MTP-draft rows read an [in, out] copy of the LM head
        L._hcs_tag(self, self.config.attn_tp)
        if tp < 32:
            from . import ple_device

            ple_device.place(self, config, tp)  # host table (ple_host.enable) or device table, QWEN4_EXP_PLE_DEVICE

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None):
        return cls(Qwen4ExpConfig.from_configs(hf_config, neuron_config))

    def _attention_layers(self):
        return [
            (i, layer.self_attn) for i, layer in enumerate(self.model.layers)
            if layer.layer_type == FULL_ATTENTION
        ]

    # ── Weights ──────────────────────────────────────────────────────────
    def load_weights(self, checkpoint_path: str, device=None, cache_dir=None) -> set[str]:
        """Load a HF safetensors checkpoint (composite or text-only layout). Returns the names of the loaded parameters.

        A PLE parameter of the FP8 byte table (layers.Qwen4ExpNGramEmbedding) keeps this rank's rows as their e4m3fn
        bytes, and the per-tensor scale goes into the module's ``ngram_scale`` buffer (in the model dtype).
        """
        from safetensors import safe_open

        weight_map = self._weight_map(checkpoint_path)
        params = dict(self.named_parameters())
        fp8_tables = {n for n, p in params.items() if n.endswith(_PLE_TABLE_SUFFIX) and p.dtype == torch.uint8}
        fp8_scales: dict[str, torch.Tensor] = {}

        def in_scope(name: str) -> bool:
            # A config with fewer layers than the checkpoint (for example through hf_overrides) skips the other layers.
            m = re.match(r"model\.layers\.(\d+)\.", name)
            return m is None or int(m.group(1)) < self.config.num_hidden_layers

        by_file: dict[str, list[tuple[str, str]]] = {}
        ple_shards: dict[str, list[tuple[int, str, str]]] = {}
        buffers: list[tuple[str, str, str]] = []
        per_expert: dict[str, list[tuple[int, str, str, str, str]]] = {}
        ple_scales: dict[str, tuple[str, str]] = {}
        for ckpt_name, file in weight_map.items():
            name = self._map_name(ckpt_name)
            if name is None:
                continue
            if not in_scope(name):
                continue
            if name.rsplit(".", 1)[-1] in _PLE_BUFFERS:
                buffers.append((name, ckpt_name, file))
                continue
            expert = _PER_EXPERT.match(name)
            if expert:
                per_expert.setdefault(expert.group(1), []).append(
                    (int(expert.group(2)), expert.group(3), expert.group(4), ckpt_name, file)
                )
                continue
            ple_scale = _PLE_SCALE.match(name)
            if ple_scale:
                ple_scales[ple_scale.group(1) + ".weight"] = (ckpt_name, file)
                continue
            shard = _PLE_SHARD.match(name)
            if shard:
                ple_shards.setdefault(shard.group(1) + ".weight", []).append(
                    (int(shard.group(2)), ckpt_name, file)
                )
                continue
            if name not in params:
                raise KeyError(f"checkpoint tensor {ckpt_name} has no parameter {name}")
            by_file.setdefault(file, []).append((name, ckpt_name))

        dtype = self.config.torch_dtype
        tp = self.config.tp
        state_dict: dict[str, torch.Tensor] = {}
        # Only this rank's slices are read (safetensors get_slice), so a TP group does not load the checkpoint once
        # per rank.
        for file, items in sorted(by_file.items()):
            with safe_open(os.path.join(checkpoint_path, file), framework="pt") as f:
                for name, ckpt_name in items:
                    sl = f.get_slice(ckpt_name)
                    pieces = shard_pieces(name, tuple(sl.get_shape()), self.config, tp,
                                          self.config.attn_tp)
                    t = torch.cat([sl[p] for p in pieces]) if len(pieces) > 1 else sl[pieces[0]]
                    state_dict[name] = self._checked(params[name], t, name, dtype)
        for name, shards in ple_shards.items():
            # This rank's rows [lo, hi) of the table stored as consecutive row shards.
            rows = params[name].shape[0]
            lo, hi, start, parts = tp.rank * rows, (tp.rank + 1) * rows, 0, []
            ple_scale = _read_ple_scale(checkpoint_path, ple_scales.pop(name, None))
            for _, ckpt_name, file in sorted(shards):
                with safe_open(os.path.join(checkpoint_path, file), framework="pt") as f:
                    sl = f.get_slice(ckpt_name)
                    n = sl.get_shape()[0]
                    a_, b_ = max(lo, start), min(hi, start + n)
                    if a_ < b_:
                        rows_ = sl[a_ - start : b_ - start]
                        if name in fp8_tables:
                            parts.append(_ple_bytes(rows_, ple_scale, dtype, name, fp8_scales))
                        else:
                            parts.append(_ple_rows(rows_, ple_scale, dtype, name))
                start += n
            state_dict[name] = self._checked(params[name], torch.cat(parts), name, dtype)
            del parts
        if ple_scales:
            raise KeyError(f"PLE scales without a table: {sorted(ple_scales)}")
        for prefix, items in per_expert.items():
            state_dict.update(_load_per_expert(checkpoint_path, prefix, items, params, self.config, dtype))
        self._check_ngram_buffers(checkpoint_path, buffers)

        missing = {n for n in params if in_scope(n)} - set(state_dict)
        if missing:
            raise ValueError(f"{len(missing)} parameters are not in the checkpoint, e.g. {sorted(missing)[:5]}")
        # assign=True: the runner builds the model on the meta device.
        self.load_state_dict(state_dict, strict=False, assign=True)
        loaded = set(state_dict)
        modules = dict(self.named_modules())
        for name in sorted(fp8_tables & loaded):
            if name not in fp8_scales:
                raise ValueError(f"{name}: the FP8 PLE table was loaded without its scale")
            # "<...>.ple_embedding.ngram_embedding.weight" -> the Qwen4ExpNGramEmbedding module
            modules[name.rsplit(".", 2)[0]].ngram_scale = fp8_scales[name]
        return loaded

    @staticmethod
    def _weight_map(checkpoint_path: str) -> dict[str, str]:
        """Tensor name -> file, from the index or from a single-file checkpoint."""
        index_path = os.path.join(checkpoint_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                return json.load(f)["weight_map"]
        from safetensors import safe_open

        with safe_open(os.path.join(checkpoint_path, "model.safetensors"), framework="pt") as f:
            return {k: "model.safetensors" for k in f.keys()}

    @staticmethod
    def _map_name(ckpt_name: str) -> str | None:
        if ckpt_name.startswith(_SKIPPED_PREFIXES):
            return None
        if ckpt_name.startswith(_TEXT_PREFIX):
            return "model." + ckpt_name[len(_TEXT_PREFIX) :]
        return ckpt_name  # text-only layout (model.* / lm_head.*)

    @staticmethod
    def _checked(param: nn.Parameter, tensor: torch.Tensor, name: str, dtype: torch.dtype) -> torch.Tensor:
        if name.endswith(_PLE_TABLE_SUFFIX) and param.dtype == tensor.dtype == torch.uint8:  # FP8 PLE table bytes
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} vs parameter {tuple(param.shape)}")
            return tensor
        if tensor.dtype in _FP8_DTYPES or param.dtype in _FP8_DTYPES:
            # FP8 tensors carry scales; a plain cast would drop them (FP8 experts and the PLE table go through
            # _load_per_expert / _ple_rows).
            raise ValueError(f"{name}: no FP8 conversion for checkpoint {tensor.dtype} -> parameter "
                             f"{param.dtype}. FP8 expert parameters need the FP8 checkpoint's per-expert "
                             "tensors with weight_scale_inv.")
        if (re.search(r"\.experts\.(gate_up_proj|down_proj)$", name)
                and tuple(tensor.shape) != tuple(param.shape)
                and tuple(tensor.transpose(-1, -2).shape) == tuple(param.shape)):
            tensor = tensor.transpose(-1, -2).contiguous()  # HF -> kernel layout
        if tuple(tensor.shape) != tuple(param.shape):
            raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} vs parameter {tuple(param.shape)}")
        return tensor.to(dtype)

    def _check_ngram_buffers(self, checkpoint_path, buffers) -> None:
        """The stored hash constants must equal the computed ones."""
        from safetensors import safe_open

        for name, ckpt_name, file in buffers:
            layer_idx = int(name.split(".")[2])
            layout = self.model.ngram_layouts[layer_idx]
            expected = {
                "layer_multipliers": layout.multipliers,
                "ngram_heads_vocab_sizes": layout.head_vocab_sizes,
                "ngram_heads_offsets": layout.head_offsets,
            }[name.rsplit(".", 1)[-1]]
            with safe_open(os.path.join(checkpoint_path, file), framework="pt") as f:
                stored = tuple(f.get_tensor(ckpt_name).tolist())
            if stored != tuple(expected):
                raise ValueError(f"{ckpt_name}: stored {stored} != computed {expected}")


# ── Device-side n-gram ids ─────────────────────────────────────────────────────────────────────────────────────────
# The PLE n-gram ids are computed in the graph (int32 / fp32-safe hash of ngram_device.py) from the step's input ids
# and each request's stored n-gram context (v2.py). The constants are built when the caches are bound (before any
# trace): built in a traced graph, they make the guard of that graph fail on the next call.
def _device_ngram_consts_build(self, device):
    from .ngram_device import DeviceNGramConsts

    cache = getattr(self, "_ngram_dev_consts", None)
    if cache is None or cache[0] != device:
        cache = (device, {i: DeviceNGramConsts.from_layout(lay, device)
                          for i, lay in self.model.ngram_layouts.items()})
        self._ngram_dev_consts = cache
    return cache[1]


def _device_ngram_consts(self, device):
    """The constants built by :func:`_device_ngram_consts_build`, whatever device object the trace sees."""
    cache = getattr(self, "_ngram_dev_consts", None)
    if cache is not None:
        return cache[1]
    return _device_ngram_consts_build(self, device)


# ── FP8 checkpoint (Qwen/Qwen3.8-Flash-Next-FP8) ─────────────────────────────────────────────────────────────────
# Routed experts: per-expert gate/up/down e4m3fn with 128x128 block scales ``weight_scale_inv`` (bf16, W = q * s per
# block). FP8 experts (config.expert_fp8) are requantized per output channel (trn2 e4m3, |q| <= 240: the checkpoint's
# codes 256..448 would be inf there) -- one more rounding -- else dequantized exactly to the model dtype. The PLE
# n-gram table (e4m3fn, one bf16 ``weight_scale``) is kept as bytes (layers.Qwen4ExpNGramEmbedding) or, for a BF16
# table parameter, dequantized at load as transformers' FP8Embedding does per lookup (rows.to(bf16) * scale).
# Everything else in the checkpoint is BF16.
def _read_ple_scale(checkpoint_path: str, entry: tuple[str, str] | None) -> torch.Tensor | None:
    if entry is None:
        return None
    from safetensors import safe_open

    ckpt_name, file = entry
    with safe_open(os.path.join(checkpoint_path, file), framework="pt") as f:
        s = f.get_tensor(ckpt_name)
    if s.numel() != 1:
        raise ValueError(f"{ckpt_name}: expected one per-tensor scale, got shape {tuple(s.shape)}")
    return s.reshape(())


def _ple_rows(rows: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype, name: str) -> torch.Tensor:
    """Rows of the PLE table in ``dtype``: FP8 rows times the per-tensor scale (in ``dtype``; the FP8 value is exact
    in bf16, so bf16 rounds the product once, like FP8Embedding)."""
    if rows.dtype in _FP8_DTYPES:
        if scale is None:
            raise ValueError(f"{name}: FP8 table without ngram_embedding.weight_scale")
        return rows.to(dtype).mul_(scale.to(dtype))
    if scale is not None:
        raise ValueError(f"{name}: weight_scale given for a {rows.dtype} table")
    return rows


def _ple_bytes(rows: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype, name: str,
               scales: dict[str, torch.Tensor]) -> torch.Tensor:
    """Rows of the FP8 byte table: the e4m3fn bytes as they are; the scale (in ``dtype``) goes into ``scales``."""
    if rows.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{name}: the FP8 PLE table must be e4m3fn, got {rows.dtype}")
    if scale is None:
        raise ValueError(f"{name}: FP8 table without ngram_embedding.weight_scale")
    b = rows.view(torch.uint8)
    nan = int(((b & 0x7F) == 0x7F).sum())
    if nan:
        raise ValueError(f"{name}: {nan} NaN codes in the FP8 table")
    s = scale.to(dtype)
    prev = scales.setdefault(name, s)
    if not torch.equal(prev, s):
        raise ValueError(f"{name}: two different scales {prev} / {s}")
    return b


def _fp8_block_dequant(q: torch.Tensor, s: torch.Tensor, block: tuple[int, int], name: str) -> torch.Tensor:
    """Exact fp32 dequant of a block-quantized ``q`` ``[out, in]`` with ``s`` ``[ceil(out/bm), ceil(in/bn)]``."""
    bm, bn = block
    o, i = q.shape
    if tuple(s.shape) != (-(-o // bm), -(-i // bn)):
        raise ValueError(f"{name}: scale {tuple(s.shape)} does not match weight {tuple(q.shape)} in {block} blocks")
    sf = s.float().repeat_interleave(bm, 0)[:o].repeat_interleave(bn, 1)[:, :i]
    return q.float() * sf


def _load_per_expert(checkpoint_path, prefix, items, params, config, dtype) -> dict[str, torch.Tensor]:
    """State dict entries of ``<prefix>.{gate_up_proj,down_proj}`` (+ FP8 scales) from per-expert checkpoint tensors
    ``items`` = [(expert, proj, weight|weight_scale_inv, name, file)].

    Reads this rank's ``E_L`` experts only."""
    from safetensors import safe_open

    from .layers import fp8_row_quantize

    tp = config.tp
    block = tuple(config.fp8_block_size or (128, 128))
    gu_name, dn_name = prefix + ".gate_up_proj", prefix + ".down_proj"
    n = params[dn_name].shape[0]  # local experts
    base = tp.rank * n
    fp8_param = params[gu_name].dtype in _FP8_DTYPES
    files: dict[str, list[tuple[int, str, str, str]]] = {}
    for e, proj, kind, ckpt_name, file in items:
        if base <= e < base + n:
            files.setdefault(file, []).append((e, proj, kind, ckpt_name))
    raw: dict[tuple[int, str, str], torch.Tensor] = {}
    for file, entries in sorted(files.items()):
        with safe_open(os.path.join(checkpoint_path, file), framework="pt") as f:
            for e, proj, kind, ckpt_name in entries:
                raw[(e, proj, kind)] = f.get_tensor(ckpt_name)

    def weight(e: int, proj: str) -> torch.Tensor:
        """HF layout ``[out, in]``: fp32 exact dequant for FP8, else as stored."""
        key = f"{prefix}.{e}.{proj}"
        q = raw.get((e, proj, "weight"))
        if q is None:
            raise ValueError(f"{key}.weight is not in the checkpoint")
        s = raw.get((e, proj, "weight_scale_inv"))
        if q.dtype in _FP8_DTYPES:
            if s is None:
                raise ValueError(f"{key}: FP8 weight without weight_scale_inv")
            return _fp8_block_dequant(q, s, block, key)
        if s is not None:
            raise ValueError(f"{key}: weight_scale_inv given for a {q.dtype} weight")
        return q

    out: dict[str, torch.Tensor] = {}
    if fp8_param:
        e_l, h, two_i = params[gu_name].shape
        i = two_i // 2
        gu = torch.empty(e_l, h, two_i, dtype=torch.float8_e4m3fn)
        dn = torch.empty(e_l, i, h, dtype=torch.float8_e4m3fn)
        gus = torch.empty(e_l, 1, two_i, dtype=torch.float32)
        dns = torch.empty(e_l, 1, h, dtype=torch.float32)
        for j in range(e_l):
            g_q, g_s = fp8_row_quantize(weight(base + j, "gate_proj").float())  # [I, H], [I]
            u_q, u_s = fp8_row_quantize(weight(base + j, "up_proj").float())
            d_q, d_s = fp8_row_quantize(weight(base + j, "down_proj").float())  # [H, I], [H]
            if g_q.shape != (i, h) or d_q.shape != (h, i):
                raise ValueError(f"{prefix}.{base + j}: shapes {tuple(g_q.shape)} / {tuple(d_q.shape)} "
                                 f"vs parameter I={i}, H={h}")
            gu[j, :, :i], gu[j, :, i:] = g_q.T, u_q.T  # kernel layout [H, 2I], gate columns first
            dn[j] = d_q.T  # [I, H]
            gus[j, 0, :i], gus[j, 0, i:] = g_s, u_s
            dns[j, 0] = d_s
        out[gu_name], out[dn_name] = gu, dn
        out[prefix + ".gate_up_scale"], out[prefix + ".down_scale"] = gus, dns
    else:
        _M = Qwen4ExpForCausalLM
        gate_up = torch.stack([torch.cat([weight(e, "gate_proj"), weight(e, "up_proj")]).to(dtype)
                               for e in range(base, base + n)])
        down = torch.stack([weight(e, "down_proj").to(dtype) for e in range(base, base + n)])
        out[gu_name] = _M._checked(params[gu_name], gate_up, gu_name, dtype)
        out[dn_name] = _M._checked(params[dn_name], down, dn_name, dtype)
    return out
