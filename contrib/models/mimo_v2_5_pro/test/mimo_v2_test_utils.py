# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiMo-V2 (XiaomiMiMo/MiMo-V2.5) tests.

This file travels with the model. The test modules load it by file location
through ``test/_local_src.py`` (``_local_src.helper("mimo_v2_test_utils")``),
and they reach the implementation under ``src/`` the same way.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``). ``CHECKPOINT_ENV``
  points at a local copy of the pinned revision. Without it,
  ``resolve_checkpoint`` downloads the text weights of the pinned revision
  (about 314 GB), and ``remote_code_dir`` downloads only its config and its
  two remote-code files.
- An independent HuggingFace reference loader (``load_hf_reference``). It
  runs the remote-code decoder layers of the checkpoint (the text model,
  without the vision and audio towers), filled from the FP8 checkpoint with
  its own block dequantization. It does not use the code under ``src/``.
- A tiny random checkpoint in the format of the real one (FP8 weights with
  [128, 128] block scales, the fused qkv weight in row chunks, BF16 and F32
  tensors), for the CPU tests.
- A token-id tokenizer and a ``generate_fn`` for an ``LLM`` without a
  tokenizer.
"""

from __future__ import annotations

import copy
import json
import os
import shutil

import torch
import torch.nn.functional as F
from torch import nn

MODEL_ID = "XiaomiMiMo/MiMo-V2.5"
HF_REVISION = "e810e497e21470fcaa726f403ecbf2c369cddb13"
CHECKPOINT_ENV = "MIMO_V2_5_CHECKPOINT_DIR"
ARCHITECTURE = "MiMoV2ForCausalLM"
# The golden cache key of the integration test includes the pinned revision
# and the reference loader.
GOLDEN_VARIANT = f"rev-{HF_REVISION[:12]}-text-fp8-dequant-eager"

# vLLM 0.32 resolves a MiMo-V2 config that has a vision_config as
# MiMoV2OmniForCausalLM. The text decoder is served without the vision and
# audio configs, so the architecture stays MiMoV2ForCausalLM. The model
# dequantizes the FP8 weights itself, so the engine gets no quantization
# config.
HF_OVERRIDES = {"quantization_config": {}, "vision_config": None, "audio_config": None}

REMOTE_CODE_FILES = ("configuration_mimo_v2.py", "modeling_mimo_v2.py")
INDEX_FILE = "model.safetensors.index.json"
FP8_BLOCK = 128


# =============================================================================
# Checkpoint and reference
# =============================================================================


def resolve_checkpoint() -> str:
    """Return a local directory with the pinned checkpoint.

    ``MIMO_V2_5_CHECKPOINT_DIR`` gives a local copy of the pinned revision.
    Without it, the function downloads the text weights of the pinned
    revision into the Hugging Face cache once, and later calls use that copy.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, INDEX_FILE)):
            raise RuntimeError(
                f"{CHECKPOINT_ENV}={local} has no {INDEX_FILE}. Point it at a "
                f"local copy of {MODEL_ID} at revision {HF_REVISION}."
            )
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.py", "*.txt", "model_pp*.safetensors"],
        max_workers=16,
    )


def remote_code_dir() -> str:
    """Return a directory with the pinned config and remote-code files.

    The function uses ``MIMO_V2_5_CHECKPOINT_DIR`` when it is set. Otherwise it
    downloads only ``config.json``, the weight index and the two remote-code
    files of the pinned revision (about 7 MB).
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import hf_hub_download

    path = None
    for name in ("config.json", INDEX_FILE, *REMOTE_CODE_FILES):
        path = hf_hub_download(MODEL_ID, name, revision=HF_REVISION)
    return os.path.dirname(path)


def hf_classes(path: str):
    """Return the remote-code ``(MiMoV2Config, MiMoV2ForCausalLM)`` of ``path``."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_cls = get_class_from_dynamic_module(
        "configuration_mimo_v2.MiMoV2Config", path
    )
    model_cls = get_class_from_dynamic_module(
        "modeling_mimo_v2.MiMoV2ForCausalLM", path
    )
    return config_cls, model_cls


def hf_module_class(path: str, name: str):
    """Return one class of the remote-code ``modeling_mimo_v2.py`` of ``path``."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(f"modeling_mimo_v2.{name}", path)


def transformers_config(path: str):
    """Return the text-only remote-code ``MiMoV2Config`` of a checkpoint directory.

    The function drops the quantization, vision and audio configs, as
    ``HF_OVERRIDES`` does for the engine, and selects eager attention. vLLM
    registers no config class for ``mimo_v2``, so this is also the class that
    the engine reads with ``trust_remote_code=True``.
    """
    config_cls, _ = hf_classes(path)
    return text_only_config(config_cls.from_pretrained(path))


def text_only_config(config):
    """Return a copy of ``config`` without the quantization, vision and audio parts."""
    config = copy.deepcopy(config)
    for name in ("vision_config", "audio_config"):
        setattr(config, name, None)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    config._attn_implementation = "eager"
    return config


def read_index(path: str) -> tuple[dict, dict]:
    """Return the ``(weight_map, metadata)`` of the weight index of ``path``."""
    with open(os.path.join(path, INDEX_FILE)) as f:
        index = json.load(f)
    return index["weight_map"], index.get("metadata") or {}


def dequantize_reference(w: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Dequantize an FP8 weight with [128, 128] block scales to fp32.

    The function views the weight as [128, 128] blocks (padded to whole
    blocks when the shape is not a multiple of 128) and multiplies each block
    by its scale. The plugin loaders use a different method (region reads
    with an expanded scale), so the two results check each other. The result
    is exact: an e4m3 value times an F32 scale fits in fp32.
    """
    if scale is None:
        return w.float()
    rows, cols = w.shape
    br, bc = scale.shape
    if (rows, cols) == (br * FP8_BLOCK, bc * FP8_BLOCK):
        blocks = w.to(torch.float32, copy=True).view(br, FP8_BLOCK, bc, FP8_BLOCK)
        blocks.mul_(scale.float()[:, None, :, None])
        return blocks.view(rows, cols)
    padded = torch.zeros(br * FP8_BLOCK, bc * FP8_BLOCK, dtype=torch.float32)
    padded[:rows, :cols] = w.float()
    blocks = padded.view(br, FP8_BLOCK, bc, FP8_BLOCK) * scale.float()[:, None, :, None]
    return blocks.view(br * FP8_BLOCK, bc * FP8_BLOCK)[:rows, :cols]


def fused_qkv_reference(
    w: torch.Tensor,
    scale: torch.Tensor,
    chunks: int,
    q_rows: int,
    k_rows: int,
    v_rows: int,
) -> torch.Tensor:
    """Return a fused qkv weight in fp32 in the HF layout [Q | K | V].

    The checkpoint stores ``chunks`` row chunks [Q_c | K_c | V_c], and each
    chunk has its own scale grid. The function dequantizes each chunk in full
    and then puts all Q rows, all K rows and all V rows together.
    """
    if w.shape[0] != q_rows + k_rows + v_rows or w.shape[0] % chunks:
        raise RuntimeError(
            f"Fused qkv weight has {w.shape[0]} rows. It expects "
            f"{q_rows + k_rows + v_rows} rows in {chunks} chunks."
        )
    if scale.shape[0] % chunks:
        raise RuntimeError(
            f"Fused qkv scale has {scale.shape[0]} rows, not {chunks} grids."
        )
    parts = [
        dequantize_reference(wc, sc)
        for wc, sc in zip(w.chunk(chunks), scale.chunk(chunks), strict=True)
    ]
    q, k = q_rows // chunks, k_rows // chunks
    out = [
        [p[:q] for p in parts],
        [p[q : q + k] for p in parts],
        [p[q + k :] for p in parts],
    ]
    return torch.cat([torch.cat(rows) for rows in out])


class CheckpointReader:
    """Read tensors of a sharded safetensors checkpoint on demand."""

    def __init__(self, path: str):
        self.path = path
        self.weight_map, self.metadata = read_index(path)
        self._files: dict[str, object] = {}

    def _handle(self, key: str):
        from safetensors import safe_open

        name = self.weight_map[key]
        if name not in self._files:
            self._files[name] = safe_open(
                os.path.join(self.path, name), framework="pt", device="cpu"
            )
        return self._files[name]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(key)

    def get_slice(self, key: str):
        return self._handle(key).get_slice(key)

    def raw_linear(self, prefix: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(weight, scale or None)`` of the linear ``prefix``."""
        scale_key = f"{prefix}.weight_scale_inv"
        scale = self.get(scale_key) if self.has(scale_key) else None
        return self.get(f"{prefix}.weight"), scale

    def linear(self, prefix: str) -> torch.Tensor:
        """Return the fp32 value of the linear weight ``prefix``."""
        return dequantize_reference(*self.raw_linear(prefix))

    def qkv(self, prefix: str, config, is_swa: bool) -> torch.Tensor:
        """Return the fp32 fused qkv weight of one layer in the HF layout."""
        heads = config.swa_num_attention_heads if is_swa else config.num_attention_heads
        kv = config.swa_num_key_value_heads if is_swa else config.num_key_value_heads
        head_dim = config.swa_head_dim if is_swa else config.head_dim
        v_dim = config.swa_v_head_dim if is_swa else config.v_head_dim
        chunks = int(self.metadata.get("tp_size", config.num_key_value_heads))
        w, scale = self.raw_linear(prefix)
        return fused_qkv_reference(
            w, scale, chunks, heads * head_dim, kv * head_dim, kv * v_dim
        )


class FP8Expert(nn.Module):
    """One routed expert of the reference with its FP8 checkpoint weights.

    The module keeps the FP8 values and the F32 block scales, and it
    dequantizes them at each call, first in fp32 (exact) and then to the
    reference dtype. The values are the same as those of an expert whose
    weights were dequantized at load time, and the computation is the one of
    the remote-code ``MiMoV2MLP``: ``down(silu(gate(x)) * up(x))``. This keeps
    the host memory of the full model near the size of the FP8 checkpoint.
    """

    def __init__(self, gate, up, down, dtype: torch.dtype):
        super().__init__()
        self._weights = (gate, up, down)
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up, down = (
            dequantize_reference(w, s).to(self.dtype) for w, s in self._weights
        )
        return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _set_parameter(model: nn.Module, name: str, value: torch.Tensor) -> None:
    module_name, _, param_name = name.rpartition(".")
    module = model.get_submodule(module_name) if module_name else model
    module._parameters[param_name] = nn.Parameter(value, requires_grad=False)


def additive_mask(
    q_pos: torch.Tensor, k_pos: torch.Tensor, window: int | None, dtype: torch.dtype
) -> torch.Tensor:
    """Return an HF-style additive mask [1, 1, Tq, S] in ``dtype``.

    A key is visible if k <= q and, for a sliding window, q - k < window. The
    remote-code eager attention adds this mask to its scores.
    """
    allowed = k_pos[None, :] <= q_pos[:, None]
    if window is not None:
        allowed &= (q_pos[:, None] - k_pos[None, :]) < window
    mask = torch.zeros(allowed.shape, dtype=dtype)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


class ConcatCache:
    """Hold the full K/V history of each layer for the remote-code attention.

    The attention calls ``update`` and attends over the returned tensors. The
    caller gives the mask, so this cache needs no sliding-window logic.
    """

    def __init__(self):
        self.keys: dict[int, torch.Tensor] = {}
        self.values: dict[int, torch.Tensor] = {}

    def update(self, k, v, layer_idx: int, cache_kwargs=None):
        if layer_idx in self.keys:
            k = torch.cat([self.keys[layer_idx], k], dim=-2)
            v = torch.cat([self.values[layer_idx], v], dim=-2)
        self.keys[layer_idx], self.values[layer_idx] = k, v
        return k, v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0 if layer_idx not in self.keys else self.keys[layer_idx].shape[-2]


class MiMoV2TextReference(nn.Module):
    """The MiMo-V2 text model of the remote code, with an explicit top level.

    The remote-code ``MiMoV2Model.forward`` does not run with transformers
    5.17: it calls ``create_causal_mask(input_embeds=...)``, and 5.17 raises
    ``TypeError: create_causal_mask() got an unexpected keyword argument
    'input_embeds'``. This module runs the remote-code ``MiMoV2DecoderLayer``,
    ``MiMoV2RMSNorm`` and ``MiMoV2RotaryEmbedding`` modules in the order of
    ``MiMoV2ForCausalLM.forward``: the token embedding, each decoder layer with
    the full or the sliding-window RoPE, the final norm and the LM head. It
    gives each layer an explicit causal mask (with the sliding window on a
    sliding-window layer) over the full K/V history of ``ConcatCache``.

    ``forward`` takes the arguments that the golden helpers of
    ``vllm_neuron.accuracy`` pass to a transformers causal LM.
    """

    def __init__(self, config, path: str):
        super().__init__()
        layer_cls = hf_module_class(path, "MiMoV2DecoderLayer")
        norm_cls = hf_module_class(path, "MiMoV2RMSNorm")
        rotary_cls = hf_module_class(path, "MiMoV2RotaryEmbedding")
        self.config = config
        hidden, vocab = config.hidden_size, config.vocab_size
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList(
                layer_cls(config, i, attention_projection_layout="fused_qkv")
                for i in range(config.num_hidden_layers)
            )
            self.norm = norm_cls(hidden, eps=config.layernorm_epsilon)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
        # The RoPE frequencies are fp32 buffers, built on the CPU.
        self.rotary_emb = rotary_cls(config=config, is_swa=False)
        self.swa_rotary_emb = rotary_cls(config=config, is_swa=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: ConcatCache | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **kwargs,
    ):
        from types import SimpleNamespace

        cache = past_key_values if past_key_values is not None else ConcatCache()
        start = cache.get_seq_length()
        tokens = input_ids.shape[1]
        pos = torch.arange(start, start + tokens)
        k_pos = torch.arange(start + tokens)
        hidden = self.embed_tokens(input_ids)
        rope = {
            False: self.rotary_emb(hidden, pos[None]),
            True: self.swa_rotary_emb(hidden, pos[None]),
        }
        for layer in self.layers:
            attn = layer.self_attn
            hidden = layer(
                hidden,
                attention_mask=additive_mask(
                    pos, k_pos, attn.sliding_window, hidden.dtype
                ),
                position_ids=pos[None],
                past_key_values=cache,
                use_cache=True,
                cache_position=pos,
                position_embeddings=rope[attn.is_swa],
            )
        logits = self.lm_head(self.norm(hidden))
        return SimpleNamespace(logits=logits, past_key_values=cache)


def load_hf_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the remote-code MiMo-V2 text model as the independent reference.

    The function builds ``MiMoV2TextReference`` (the remote-code decoder
    layers of the checkpoint) on the meta device, from the text-only config
    (no quantization, vision or audio config) and with eager attention. It
    fills every parameter from the checkpoint:

    - The fused qkv weights change from the chunked checkpoint layout to the
      HF layout [Q | K | V] (``fused_qkv_reference``).
    - Every FP8 weight is dequantized with its block scale
      (``dequantize_reference``). The routed experts keep their FP8 values
      and dequantize at each call (``FP8Expert``).
    - Every floating parameter is in ``dtype``, so the FP32 reference runs in
      FP32 and the BF16 reference in BF16. The RoPE frequencies are FP32.

    The function reads no vision, audio or multi-token-prediction tensor. It
    does not use the code under ``src/``.

    Args:
        model_checkpoint: A local checkpoint directory.
        dtype: The reference dtype (``torch.float32`` or ``torch.bfloat16``).
        config: An optional remote-code ``MiMoV2Config``. Any other object is
            replaced by the config of the checkpoint.

    Returns:
        The reference model, in eval mode.

    Example:
        >>> model = load_hf_reference("/path/to/MiMo-V2.5", torch.float32)
    """
    config_cls, _ = hf_classes(model_checkpoint)
    if not isinstance(config, config_cls):
        config = config_cls.from_pretrained(model_checkpoint)
    config = text_only_config(config)
    model = MiMoV2TextReference(config, model_checkpoint)
    reader = CheckpointReader(model_checkpoint)

    for i, layer in enumerate(model.layers):
        pre = f"model.layers.{i}.mlp"
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts = nn.ModuleList(
                FP8Expert(
                    *(
                        reader.raw_linear(f"{pre}.experts.{e}.{p}_proj")
                        for p in ("gate", "up", "down")
                    ),
                    dtype=dtype,
                )
                for e in range(config.n_routed_experts)
            )

    for name, _ in list(model.named_parameters()):
        key = name if name.startswith("lm_head.") else f"model.{name}"
        if key.endswith("self_attn.qkv_proj.weight"):
            layer_idx = int(name.split(".")[1])
            is_swa = config.hybrid_layer_pattern[layer_idx] == 1
            value = reader.qkv(key[: -len(".weight")], config, is_swa)
        elif key.endswith(".weight") and reader.has(f"{key}_scale_inv"):
            value = reader.linear(key[: -len(".weight")])
        else:
            if not reader.has(key):
                raise RuntimeError(f"The checkpoint has no tensor {key}.")
            value = reader.get(key)
        _set_parameter(model, name, value.to(dtype))

    meta = [n for n, p in model.named_parameters() if p.is_meta]
    meta += [n for n, b in model.named_buffers() if b.is_meta]
    if meta:
        raise RuntimeError(f"Reference tensors are not loaded: {meta[:8]}")
    dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
    if dtypes != {dtype}:
        raise RuntimeError(
            f"Reference parameters have the dtypes {sorted(map(str, dtypes))}."
        )
    model.eval()
    return model


# =============================================================================
# generate_fn with the full model vocabulary
# =============================================================================


def full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` with exactly ``output_length`` dense logit rows.

    The function decodes greedily with ``ignore_eos``, so each prompt gives
    ``output_length`` tokens, the same count as the HF reference. Every logits
    row has the width ``vocab_size`` (``config.vocab_size``), the width of the
    HF reference logits. It does not need a tokenizer, so it also serves an
    ``LLM`` built with ``skip_tokenizer_init=True``.

    Args:
        llm: The running vLLM ``LLM``, built with ``max_logprobs=-1`` and
            ``logprobs_mode="raw_logits"``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]`` and
        ``sampled_token_ids`` the shape ``[num_prompts, output_length]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=list(ids)) for ids in input_ids]
        params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            logprobs=vocab_size,
            ignore_eos=True,
            detokenize=False,
        )
        outputs = llm.generate(prompts, params)
        batch_logits, batch_tokens = [], []
        for output in outputs:
            completion = output.outputs[0]
            if len(completion.logprobs) != output_length:
                raise RuntimeError(
                    f"vLLM returned {len(completion.logprobs)} logprob steps, "
                    f"expected {output_length}."
                )
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                if len(logprob_dict) < vocab_size:
                    raise RuntimeError(
                        f"Step {step} returned {len(logprob_dict)} logprobs, "
                        f"expected all {vocab_size}. Check max_logprobs=-1."
                    )
                row = torch.full((vocab_size,), -float("inf"))
                ids = torch.tensor(list(logprob_dict.keys()))
                row[ids] = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# =============================================================================
# Token-id prompts for a checkpoint without a tokenizer
# =============================================================================


class IdTokenizer:
    """Tokenizer for a prompt that is a space-separated list of token ids.

    The reference helpers need a tokenizer. This class gives the exact token
    ids, so the reference and vLLM see the same input without a text round
    trip.
    """

    pad_token = None
    eos_token = None

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
        ids = [[int(t) for t in text.split()] for text in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

    def decode(self, ids) -> str:
        if isinstance(ids, int):
            ids = [ids]
        return " ".join(str(int(i)) for i in ids)


def ids_to_prompt(ids: list[int]) -> str:
    """Return the ``IdTokenizer`` prompt for a list of token ids."""
    return " ".join(str(int(i)) for i in ids)


def random_prompt_ids(seed: int, length: int, low: int, high: int) -> list[int]:
    """Return ``length`` seeded random token ids in ``[low, high)``."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(low, high, (length,), generator=gen).tolist()


# =============================================================================
# Tiny checkpoint in the real checkpoint format
# =============================================================================

# The router input is RMS-normalized and the gate weight has std
# hidden**-0.5, so each sigmoid score is in (0, 1). A correction bias of 8 on
# the top_k experts of a layer is larger than each score difference, so the
# FP32 and the BF16 passes select the same experts. Each MoE layer boosts a
# different pair, on different ranks at TP 4.
ROUTED_BIAS_BOOST = 8.0
TINY_BOOSTED_EXPERTS = {1: (1, 6), 2: (2, 5), 3: (0, 7)}

# 4 query heads in every layer. The full-attention layers have 2 KV heads and
# the sliding-window layers 4. At TP 4 each rank owns one query head and one
# KV head (a replica of one of the 2 for a full-attention layer) and 2 of the
# 8 experts: the per-rank layout that the real model has at TP 64. The fused
# qkv weights are saved in 2 row chunks.
TINY_QKV_CHUNKS = 2
TINY_RAW_CONFIG = {
    "architectures": ["MiMoV2ForCausalLM"],
    "model_type": "mimo_v2",
    "auto_map": {
        "AutoConfig": "configuration_mimo_v2.MiMoV2Config",
        "AutoModel": "modeling_mimo_v2.MiMoV2Model",
        "AutoModelForCausalLM": "modeling_mimo_v2.MiMoV2ForCausalLM",
    },
    "add_full_attention_sink_bias": False,
    "add_swa_attention_sink_bias": True,
    "attention_bias": False,
    "attention_chunk_size": 128,
    "attention_dropout": 0.0,
    "attention_projection_layout": "fused_qkv",
    "attention_value_scale": 0.707,
    "dtype": "bfloat16",
    "eos_token_id": 1,
    "head_dim": 192,
    "hidden_act": "silu",
    # A multiple of 512: at LNC 2 the moe_cte kernel reads the hidden dim of
    # each token block in 512-column tiles.
    "hidden_size": 512,
    "hybrid_layer_pattern": [0, 1, 1, 0],
    "initializer_range": 0.02,
    "intermediate_size": 512,
    "layernorm_epsilon": 1e-05,
    "max_position_embeddings": 4096,
    "moe_intermediate_size": 256,
    "moe_layer_freq": [0, 1, 1, 1],
    "n_group": 1,
    "n_routed_experts": 8,
    "n_shared_experts": None,
    "norm_topk_prob": True,
    "num_attention_heads": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "pad_token_id": 0,
    "partial_rotary_factor": 0.334,
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "ignored_layers": [f"model.layers.{i}.self_attn.o_proj" for i in range(4)],
    },
    "rope_scaling": {"rope_type": "default", "type": "default"},
    "rope_theta": 10000000,
    "routed_scaling_factor": None,
    "scoring_func": "sigmoid",
    "sliding_window": 32,
    "sliding_window_size": 32,
    "swa_head_dim": 192,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 4,
    "swa_rope_theta": 10000,
    "swa_v_head_dim": 128,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_cache": True,
    "v_head_dim": 128,
    # Larger than 1000, so the top-1000 tier of the tolerance map applies.
    "vocab_size": 2048,
}


def quantize_fp8_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w`` to FP8 e4m3 with one F32 scale per [128, 128] block.

    Returns the FP8 weight and the scale (``weight_scale_inv``): the value is
    ``fp8 * scale``. A last block can be partial.
    """
    rows, cols = w.shape
    br, bc = -(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)
    padded = torch.zeros(br * FP8_BLOCK, bc * FP8_BLOCK)
    padded[:rows, :cols] = w.float()
    blocks = padded.view(br, FP8_BLOCK, bc, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    scale = amax / 448.0
    q = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    q = q.view(br * FP8_BLOCK, bc * FP8_BLOCK)[:rows, :cols].contiguous()
    return q, scale.float()


def _fused_qkv(gen, config: dict, is_swa: bool, chunks: int):
    """Return a random fused qkv weight and its per-chunk scale grids."""
    pre = "swa_" if is_swa else ""
    heads = config[f"{pre}num_attention_heads"]
    kv = config[f"{pre}num_key_value_heads"]
    head_dim, v_dim = config[f"{pre}head_dim"], config[f"{pre}v_head_dim"]
    hidden = config["hidden_size"]
    rows = (heads // chunks) * head_dim + (kv // chunks) * (head_dim + v_dim)
    weights, scales = [], []
    for _ in range(chunks):
        w = torch.randn(rows, hidden, generator=gen) * hidden**-0.5
        q, s = quantize_fp8_blocks(w)
        weights.append(q)
        scales.append(s)
    return torch.cat(weights), torch.cat(scales)


def build_tiny_state_dict(config: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return the random tensors of the tiny checkpoint in the real formats."""
    gen = torch.Generator().manual_seed(seed)
    hidden, vocab = config["hidden_size"], config["vocab_size"]
    sd: dict[str, torch.Tensor] = {}

    def bf16(shape, std):
        return (torch.randn(*shape, generator=gen) * std).to(torch.bfloat16)

    def fp8_linear(prefix, out_dim, in_dim):
        w = torch.randn(out_dim, in_dim, generator=gen) * in_dim**-0.5
        sd[f"{prefix}.weight"], sd[f"{prefix}.weight_scale_inv"] = quantize_fp8_blocks(
            w
        )

    sd["model.embed_tokens.weight"] = bf16((vocab, hidden), 1.0)
    sd["lm_head.weight"] = bf16((vocab, hidden), hidden**-0.5)
    sd["model.norm.weight"] = (1.0 + bf16((hidden,), 0.1).float()).to(torch.bfloat16)
    for i in range(config["num_hidden_layers"]):
        pre = f"model.layers.{i}"
        is_swa = config["hybrid_layer_pattern"][i] == 1
        for norm in ("input_layernorm", "post_attention_layernorm"):
            sd[f"{pre}.{norm}.weight"] = (1.0 + bf16((hidden,), 0.1).float()).to(
                torch.bfloat16
            )
        w, s = _fused_qkv(gen, config, is_swa, TINY_QKV_CHUNKS)
        sd[f"{pre}.self_attn.qkv_proj.weight"] = w
        sd[f"{pre}.self_attn.qkv_proj.weight_scale_inv"] = s
        heads = config["swa_num_attention_heads" if is_swa else "num_attention_heads"]
        v_dim = config["swa_v_head_dim" if is_swa else "v_head_dim"]
        sd[f"{pre}.self_attn.o_proj.weight"] = bf16(
            (hidden, heads * v_dim), (heads * v_dim) ** -0.5
        )
        if is_swa and config["add_swa_attention_sink_bias"]:
            sd[f"{pre}.self_attn.attention_sink_bias"] = bf16((heads,), 1.0)
        if not config["moe_layer_freq"][i]:
            inter = config["intermediate_size"]
            fp8_linear(f"{pre}.mlp.gate_proj", inter, hidden)
            fp8_linear(f"{pre}.mlp.up_proj", inter, hidden)
            fp8_linear(f"{pre}.mlp.down_proj", hidden, inter)
            continue
        experts, inter = config["n_routed_experts"], config["moe_intermediate_size"]
        sd[f"{pre}.mlp.gate.weight"] = torch.randn(experts, hidden, generator=gen) * (
            hidden**-0.5
        )
        bias = torch.randn(experts, generator=gen) * 0.01
        bias[list(TINY_BOOSTED_EXPERTS[i])] += ROUTED_BIAS_BOOST
        sd[f"{pre}.mlp.gate.e_score_correction_bias"] = bias
        for e in range(experts):
            fp8_linear(f"{pre}.mlp.experts.{e}.gate_proj", inter, hidden)
            fp8_linear(f"{pre}.mlp.experts.{e}.up_proj", inter, hidden)
            fp8_linear(f"{pre}.mlp.experts.{e}.down_proj", hidden, inter)
    # A vision tensor and a multi-token-prediction tensor, which the text
    # model does not read.
    sd["visual.patch_embed.proj.weight"] = bf16((8, 8), 1.0)
    sd["model.mtp.layers.0.input_layernorm.weight"] = bf16((hidden,), 1.0)
    return sd


def write_tiny_checkpoint(model_dir: str, code_dir: str, seed: int = 42) -> str:
    """Write the tiny MiMo-V2 checkpoint (config, code, weights, index) to ``model_dir``.

    ``code_dir`` holds the remote-code files of the pinned revision
    (``remote_code_dir()``). The weights go to two files, as in the real
    checkpoint, and the index records the qkv chunk count as ``tp_size``.
    """
    from safetensors.torch import save_file

    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(TINY_RAW_CONFIG, f, indent=2)
    for name in REMOTE_CODE_FILES:
        shutil.copy(os.path.join(code_dir, name), os.path.join(model_dir, name))
    sd = {
        k: v.contiguous()
        for k, v in build_tiny_state_dict(TINY_RAW_CONFIG, seed).items()
    }
    files = {
        "model_pp0_ep0_shard0.safetensors": {},
        "model_pp0_ep0_shard1.safetensors": {},
    }
    names = sorted(sd)
    for i, key in enumerate(names):
        files[list(files)[i % 2]][key] = sd[key]
    weight_map = {}
    for name, tensors in files.items():
        save_file(tensors, os.path.join(model_dir, name), metadata={"format": "pt"})
        weight_map.update({k: name for k in tensors})
    total = sum(v.numel() * v.element_size() for v in sd.values())
    index = {
        "metadata": {
            "save_format": "fp8",
            "total_size": total,
            "tp_size": TINY_QKV_CHUNKS,
        },
        "weight_map": dict(sorted(weight_map.items())),
    }
    with open(os.path.join(model_dir, INDEX_FILE), "w") as f:
        json.dump(index, f, indent=2)
    return model_dir
