# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the NV-Embed contrib tests.

It sits at the ``test/`` root because ``test/unit`` and ``test/integration``
both import it (``test/conftest.py`` puts this directory on ``sys.path``). The
implementation under ``src/`` is reached through ``_local_src``.

The reference is an independent transcription of the math of
``modeling_nvembed.py`` (nvidia/NV-Embed-v2 at ``HF_REVISION``) into plain
torch. It reads the checkpoint tensors by their HF names and uses no code under
``src/``: no TP sharding, no latent K/V fold, no NKI kernel. The HF remote code
does not run with the vLLM Neuron 0.32.0.1.3.0 image: it imports ``datasets``,
which the image does not install, and its backbone calls
``DynamicCache.from_legacy_cache``, which transformers 5.17 does not have. The tests
therefore use this transcription.

The reference follows the HF ``encode`` path with no instruction:
``ids = tokenizer(text).input_ids + [eos]``, the bidirectional Mistral backbone,
the latent attention block, the GEGLU feed forward, the mean over every token,
and an L2 normalization. It runs in the dtype of the state that it gets, with
the float32 steps of the HF code (RMSNorm, the attention softmax and the
pooling) in float32.

The worker loaders are top-level functions. Use them with
``functools.partial``, so that ``MPExecutor`` can pickle them.
"""

import json
import math
import os
import shutil
from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from _local_src import src_module

MODEL_ID = "nvidia/NV-Embed-v2"
HF_REVISION = "3fa59658547db50a1e8e3346cf057fd0c77ed6ef"
CHECKPOINT_ENV = "NV_EMBED_V2_CHECKPOINT"

BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2

BACKBONE = "embedding_model"
HEAD = "latent_attention_model"

# The checkpoint files that the CPU tests read: the configs, the remote config
# code, the tokenizer and the weight index. No weights.
REFERENCE_FILES = (
    "config.json",
    "configuration_nvembed.py",
    "model.safetensors.index.json",
    "modules.json",
    "1_Pooling/config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)

BLOCK_SIZE = 32


# =============================================================================
# Checkpoint files
# =============================================================================


def _env_checkpoint() -> str | None:
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set "
            f"{CHECKPOINT_ENV} to a local copy of {MODEL_ID} at revision "
            f"{HF_REVISION}."
        )
    return path


def get_checkpoint() -> str:
    """Return a local directory with the full checkpoint (weights included).

    Use ``NV_EMBED_V2_CHECKPOINT`` when it is set. Otherwise download the
    pinned revision of ``MODEL_ID`` (about 15.7 GB).
    """
    path = _env_checkpoint()
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=[*REFERENCE_FILES, "*.safetensors"],
    )


def get_reference_files() -> str:
    """Return a local directory with the configs, the tokenizer and the index.

    Use ``NV_EMBED_V2_CHECKPOINT`` when it is set. Otherwise download
    ``REFERENCE_FILES`` of the pinned revision (no weights).
    """
    path = _env_checkpoint()
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=list(REFERENCE_FILES)
    )


def load_config_dict(checkpoint: str) -> dict:
    """Return the raw ``config.json`` dict. A dict is picklable."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        return json.load(f)


def weights_header(checkpoint: str) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return ``{name: (shape, dtype)}`` of the checkpoint weights.

    Read the safetensors headers of the local shards when the directory has
    them. Otherwise fetch only the headers of the pinned revision from the Hub.
    Neither way reads tensor data.
    """
    names = sorted(n for n in os.listdir(checkpoint) if n.endswith(".safetensors"))
    if names:
        from safetensors import safe_open

        out = {}
        for name in names:
            with safe_open(os.path.join(checkpoint, name), framework="pt") as f:
                for key in f.keys():
                    piece = f.get_slice(key)
                    out[key] = (tuple(piece.get_shape()), piece.get_dtype())
        return out
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    out = {}
    for file_metadata in metadata.files_metadata.values():
        for name, info in file_metadata.tensors.items():
            out[name] = (tuple(info.shape), info.dtype)
    return out


# =============================================================================
# Tokenization
# =============================================================================


def load_tokenizer(checkpoint: str):
    """Return the checkpoint tokenizer (no remote code)."""
    from transformers import AutoTokenizer

    # The tokenizer needs no remote code. An explicit False keeps transformers
    # from asking on stdin about the remote-code config.
    return AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)


def tokenize(tokenizer, text: str) -> list[int]:
    """Return the HF ``encode`` token ids: BOS, the text tokens, then EOS.

    HF ``encode`` appends the EOS token to the text. The tokenizer config adds
    BOS and no EOS, so the EOS id is appended here.
    """
    ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    return list(ids) + [EOS_TOKEN_ID]


# =============================================================================
# Independent reference
# =============================================================================


def read_config(checkpoint: str) -> dict:
    """Return the flat geometry that the reference needs from ``config.json``."""
    cfg = load_config_dict(checkpoint)
    text = cfg["text_config"]
    latent = cfg.get("latent_attention_config") or {}
    hidden = text["hidden_size"]
    heads = text["num_attention_heads"]
    rope_theta = text.get("rope_theta")
    if rope_theta is None:
        rope_theta = (text.get("rope_parameters") or {}).get("rope_theta", 10000.0)
    return {
        "hidden_size": hidden,
        "num_layers": text["num_hidden_layers"],
        "num_heads": heads,
        "num_kv_heads": text["num_key_value_heads"],
        "head_dim": text.get("head_dim") or hidden // heads,
        "rms_eps": text.get("rms_norm_eps", 1e-5),
        "rope_theta": rope_theta,
        "cross_heads": latent.get("num_cross_heads", 8),
        "cross_dim_head": latent.get("cross_dim_head", 4096),
    }


def load_state(checkpoint: str, dtype: torch.dtype = torch.float32) -> dict:
    """Read every checkpoint tensor into a dict, cast to ``dtype``."""
    from safetensors import safe_open

    state = {}
    for name in sorted(os.listdir(checkpoint)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(checkpoint, name), framework="pt") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key).to(dtype)
    return state


def rope(cfg: dict, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the float32 RoPE ``cos`` and ``sin`` of shape ``[1, T, head_dim]``."""
    hd = cfg["head_dim"]
    inv_freq = 1.0 / (
        cfg["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    )
    freqs = torch.outer(positions.to(torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply the Mistral RMSNorm: float32 statistics, the result in ``x.dtype``."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def backbone_layer(
    state: dict, cfg: dict, layer: int, h: torch.Tensor, cos, sin
) -> torch.Tensor:
    """Apply one bidirectional Mistral layer to ``h`` of shape ``[T, H]``."""
    p = f"{BACKBONE}.layers.{layer}"
    t = h.shape[0]
    nh, nkv, hd = cfg["num_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    cos, sin = cos.to(h.dtype), sin.to(h.dtype)

    x = rms_norm(h, state[f"{p}.input_layernorm.weight"], cfg["rms_eps"])
    q = (x @ state[f"{p}.self_attn.q_proj.weight"].T).view(t, nh, hd).transpose(0, 1)
    k = (x @ state[f"{p}.self_attn.k_proj.weight"].T).view(t, nkv, hd).transpose(0, 1)
    v = (x @ state[f"{p}.self_attn.v_proj.weight"].T).view(t, nkv, hd).transpose(0, 1)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    k = k.repeat_interleave(nh // nkv, dim=0)
    v = v.repeat_interleave(nh // nkv, dim=0)
    # One prompt with no padding: the HF padding mask is all ones. The HF eager
    # attention takes the softmax in float32.
    scores = (q @ k.transpose(1, 2)) / math.sqrt(hd)
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    attn = (probs @ v).transpose(0, 1).reshape(t, nh * hd)
    h = h + attn @ state[f"{p}.self_attn.o_proj.weight"].T

    x = rms_norm(h, state[f"{p}.post_attention_layernorm.weight"], cfg["rms_eps"])
    gate = x @ state[f"{p}.mlp.gate_proj.weight"].T
    up = x @ state[f"{p}.mlp.up_proj.weight"].T
    return h + (F.silu(gate) * up) @ state[f"{p}.mlp.down_proj.weight"].T


def backbone(state: dict, cfg: dict, input_ids: list[int]) -> torch.Tensor:
    """Return the last hidden state ``[T, H]`` of the backbone."""
    ids = torch.tensor(input_ids, dtype=torch.long)
    h = state[f"{BACKBONE}.embed_tokens.weight"][ids]
    cos, sin = rope(cfg, torch.arange(len(input_ids)))
    for layer in range(cfg["num_layers"]):
        h = backbone_layer(state, cfg, layer, h, cos, sin)
    return rms_norm(h, state[f"{BACKBONE}.norm.weight"], cfg["rms_eps"])


def latent_head(state: dict, cfg: dict, h: torch.Tensor) -> torch.Tensor:
    """Apply the latent attention block and the feed forward to ``[T, H]``."""
    b0 = f"{HEAD}.cross_attend_blocks.0"
    b1 = f"{HEAD}.cross_attend_blocks.1"
    dim = h.shape[-1]
    heads = cfg["cross_heads"]

    # PreNorm(Attention): the query side is the token states. The key and
    # value side is the learned latents.
    x = F.layer_norm(h, (dim,), state[f"{b0}.norm.weight"], state[f"{b0}.norm.bias"])
    latents = state[f"{HEAD}.latents"]
    ctx = F.layer_norm(
        latents,
        (latents.shape[-1],),
        state[f"{b0}.norm_context.weight"],
        state[f"{b0}.norm_context.bias"],
    )
    q = x @ state[f"{b0}.fn.to_q.weight"].T
    k, v = (ctx @ state[f"{b0}.fn.to_kv.weight"].T).chunk(2, dim=-1)
    # rearrange 'n (h d) -> h n d'
    q = q.view(q.shape[0], heads, -1).transpose(0, 1)
    k = k.view(k.shape[0], heads, -1).transpose(0, 1)
    v = v.view(v.shape[0], heads, -1).transpose(0, 1)
    out = F.scaled_dot_product_attention(q, k, v)  # scale = d ** -0.5
    out = out.transpose(0, 1).reshape(h.shape[0], -1)
    h = h + out @ state[f"{b0}.fn.to_out.weight"].T

    # PreNorm(FeedForward): Linear -> GEGLU -> Linear
    x = F.layer_norm(h, (dim,), state[f"{b1}.norm.weight"], state[f"{b1}.norm.bias"])
    x = x @ state[f"{b1}.fn.net.0.weight"].T + state[f"{b1}.fn.net.0.bias"]
    a, gates = x.chunk(2, dim=-1)
    x = a * F.gelu(gates)
    return h + x @ state[f"{b1}.fn.net.2.weight"].T + state[f"{b1}.fn.net.2.bias"]


def pool(token_states: torch.Tensor) -> torch.Tensor:
    """Mean-pool ``[T, H]`` over every token in float32, then L2-normalize."""
    return F.normalize(token_states.float().mean(dim=0), p=2, dim=-1)


@torch.no_grad()
def embed(state: dict, cfg: dict, input_ids: list[int]) -> torch.Tensor:
    """Return the normalized ``[H]`` float32 embedding of one prompt."""
    return pool(latent_head(state, cfg, backbone(state, cfg, input_ids)))


def reference_embeddings(
    checkpoint: str, token_ids: list[list[int]], dtype: torch.dtype
) -> torch.Tensor:
    """Return the ``[N, H]`` float32 embeddings of the reference run in ``dtype``."""
    cfg = read_config(checkpoint)
    state = load_state(checkpoint, dtype)
    return torch.stack([embed(state, cfg, ids) for ids in token_ids])


# =============================================================================
# Tiny random checkpoint for the CPU tests
# =============================================================================

TINY_TEXT_CONFIG = {
    "architectures": ["MistralModel"],
    "model_type": "bidir_mistral",
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "bos_token_id": BOS_TOKEN_ID,
    "eos_token_id": EOS_TOKEN_ID,
    "torch_dtype": "float32",
}

TINY_LATENT_CONFIG = {
    "model_type": "latent_attention",
    "num_latents_value": 128,
    "num_cross_heads": 2,
    "hidden_dim": 256,
    "latent_dim": 256,
    "cross_dim_head": 256,
    "output_normalize": True,
}


def tiny_hf_config() -> dict:
    """Return a tiny NV-Embed ``config.json`` dict with the real structure."""
    return {
        "architectures": ["NVEmbedModel"],
        "auto_map": {"AutoConfig": "configuration_nvembed.NVEmbedConfig"},
        "model_type": "nvembed",
        "hidden_size": TINY_TEXT_CONFIG["hidden_size"],
        "torch_dtype": "float16",
        "text_config": dict(TINY_TEXT_CONFIG),
        "latent_attention_config": dict(TINY_LATENT_CONFIG),
    }


def tiny_state(seed: int = 42, dtype: torch.dtype = torch.float16) -> dict:
    """Return random weights with the HF names and the tiny geometry."""
    gen = torch.Generator().manual_seed(seed)
    t, lt = TINY_TEXT_CONFIG, TINY_LATENT_CONFIG
    hidden, inter = t["hidden_size"], t["intermediate_size"]
    hd = hidden // t["num_attention_heads"]
    nq, nkv = t["num_attention_heads"] * hd, t["num_key_value_heads"] * hd
    dim, inner = lt["latent_dim"], lt["num_cross_heads"] * lt["cross_dim_head"]

    def rnd(*shape, std=0.05):
        return (torch.randn(*shape, generator=gen) * std).to(dtype)

    def norm_w(n):
        return (1.0 + torch.randn(n, generator=gen) * 0.1).to(dtype)

    s = {f"{BACKBONE}.embed_tokens.weight": rnd(t["vocab_size"], hidden, std=1.0)}
    for i in range(t["num_hidden_layers"]):
        p = f"{BACKBONE}.layers.{i}"
        s[f"{p}.input_layernorm.weight"] = norm_w(hidden)
        s[f"{p}.post_attention_layernorm.weight"] = norm_w(hidden)
        s[f"{p}.self_attn.q_proj.weight"] = rnd(nq, hidden)
        s[f"{p}.self_attn.k_proj.weight"] = rnd(nkv, hidden)
        s[f"{p}.self_attn.v_proj.weight"] = rnd(nkv, hidden)
        s[f"{p}.self_attn.o_proj.weight"] = rnd(hidden, nq)
        s[f"{p}.mlp.gate_proj.weight"] = rnd(inter, hidden)
        s[f"{p}.mlp.up_proj.weight"] = rnd(inter, hidden)
        s[f"{p}.mlp.down_proj.weight"] = rnd(hidden, inter)
    s[f"{BACKBONE}.norm.weight"] = norm_w(hidden)

    b0 = f"{HEAD}.cross_attend_blocks.0"
    b1 = f"{HEAD}.cross_attend_blocks.1"
    s[f"{HEAD}.latents"] = rnd(lt["num_latents_value"], dim, std=1.0)
    s[f"{b0}.norm.weight"] = norm_w(dim)
    s[f"{b0}.norm.bias"] = rnd(dim)
    s[f"{b0}.norm_context.weight"] = norm_w(dim)
    s[f"{b0}.norm_context.bias"] = rnd(dim)
    s[f"{b0}.fn.to_q.weight"] = rnd(inner, dim)
    s[f"{b0}.fn.to_kv.weight"] = rnd(2 * inner, dim)
    s[f"{b0}.fn.to_out.weight"] = rnd(dim, inner)
    s[f"{b1}.norm.weight"] = norm_w(dim)
    s[f"{b1}.norm.bias"] = rnd(dim)
    s[f"{b1}.fn.net.0.weight"] = rnd(2 * 4 * dim, dim)
    s[f"{b1}.fn.net.0.bias"] = rnd(2 * 4 * dim)
    s[f"{b1}.fn.net.2.weight"] = rnd(dim, 4 * dim)
    s[f"{b1}.fn.net.2.bias"] = rnd(dim)
    return s


def write_tiny_checkpoint(directory: str, seed: int = 42) -> dict:
    """Write a tiny FP16 checkpoint with the HF names. Return the FP16 state.

    The directory also gets ``configuration_nvembed.py`` of the pinned
    revision, so that vLLM can load the config with ``trust_remote_code``.
    """
    from safetensors.torch import save_file

    state = tiny_state(seed)
    os.makedirs(directory, exist_ok=True)
    save_file(state, os.path.join(directory, "model.safetensors"))
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(tiny_hf_config(), f)
    shutil.copy(
        os.path.join(get_reference_files(), "configuration_nvembed.py"),
        os.path.join(directory, "configuration_nvembed.py"),
    )
    return state


def random_token_ids(n: int, vocab: int, seed: int) -> list[int]:
    """Return BOS, ``n - 2`` seeded random ids above the special tokens, then EOS."""
    gen = torch.Generator().manual_seed(seed)
    body = torch.randint(3, vocab, (n - 2,), generator=gen).tolist()
    return [BOS_TOKEN_ID] + body + [EOS_TOKEN_ID]


# =============================================================================
# MPExecutor harness (the workers run these)
# =============================================================================


def make_attn_metadata(
    num_layers: int,
    slot_mapping: torch.Tensor,
    max_query_len: int,
    num_blocks: int,
) -> dict:
    """Return the per-layer attention metadata of one prefill or decode step."""
    entry = {
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": torch.arange(num_blocks, dtype=torch.int32).view(1, -1),
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}


def pad_prefill(
    input_ids: list[int], bucket: int, first_slot: int = BLOCK_SIZE
) -> tuple[torch.Tensor, ...]:
    """Pad one prompt to ``bucket`` tokens in the same way as the runner.

    The runner repeats the last real position in the padding and writes the
    padded KV slots to ``PAD_SLOT_ID`` (-1). The real slots start at
    ``first_slot``; block 0 is the null block.

    Returns ``(input_ids, positions, slot_mapping)``.
    """
    n = len(input_ids)
    assert n <= bucket, f"prompt length {n} is larger than the bucket {bucket}"
    ids = torch.full((bucket,), EOS_TOKEN_ID, dtype=torch.long)
    ids[:n] = torch.tensor(input_ids, dtype=torch.long)
    positions = torch.arange(bucket, dtype=torch.long).clamp(max=n - 1)
    slots = torch.full((bucket,), -1, dtype=torch.long)
    slots[:n] = torch.arange(first_slot, first_slot + n, dtype=torch.long)
    return ids, positions, slots


def _read_config(checkpoint: str):
    from vllm_neuron.model.neuron_config import NeuronConfig

    return src_module("config").NVEmbedConfig.from_configs(
        os.path.join(checkpoint, "config.json"), NeuronConfig()
    )


def _build_meta_model(checkpoint: str) -> nn.Module:
    # Build the implementation class directly. The MPExecutor worker config
    # keeps the vLLM scheduler defaults (chunked prefill on), which the
    # factory rejects. The unit tests check the factory checks separately.
    model_mod = src_module("model")
    with torch.device("meta"):
        return model_mod.NVEmbedForEmbedding(_read_config(checkpoint))


def _kv_caches(model, num_blocks: int, device: str) -> dict:
    caches = {}
    for spec in model.get_kv_spec().layers:
        shape = (num_blocks, spec.num_kv_heads, BLOCK_SIZE, spec.head_size)
        caches[spec.name] = [
            torch.zeros(shape, dtype=spec.dtype, device=device),
            torch.zeros(shape, dtype=spec.dtype, device=device),
        ]
    return caches


class FullModelRunner(nn.Module):
    """Run the full model. Return the ``[T, H]`` head output and the layer-0 KV cache."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids, positions, attn_metadata):
        out = self.model(
            input_ids=input_ids, positions=positions, attn_metadata=attn_metadata
        )
        attn = self.model.embedding_model.layers[0].self_attn
        return out, attn.k_cache.clone(), attn.v_cache.clone()


def load_full_model(checkpoint: str, device: str, num_blocks: int) -> nn.Module:
    """Build NV-Embed under meta, load the checkpoint, and bind zero KV caches."""
    model = _build_meta_model(checkpoint)
    model.load_weights(checkpoint, torch.device(device), None)
    model.bind_kv_cache(_kv_caches(model, num_blocks, device))
    return FullModelRunner(model)


def full_model_load_fn(checkpoint: str, device: str, num_blocks: int):
    """Return a picklable ``model_load`` for MPExecutor."""
    return partial(
        load_full_model, checkpoint=checkpoint, device=device, num_blocks=num_blocks
    )


class LoadedStateReport(nn.Module):
    """Return facts about the loaded parameters of one rank."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self):
        params = dict(self.model.named_parameters())
        on_meta = sum(p.is_meta for p in params.values())
        bad_dtype = sum(p.dtype != torch.float16 for p in params.values())
        non_finite = sum(
            int(not torch.isfinite(p.float()).all()) for p in params.values()
        )
        head = self.model.latent_attention_model
        return (
            torch.tensor([len(params), on_meta, bad_dtype, non_finite]),
            head.latent_k_t.detach().clone(),
            head.latent_v.detach().clone(),
            head.to_q_weight.detach().clone(),
            head.to_out_weight.detach().clone(),
            head.ff_gate_weight.detach().clone(),
            head.ff_up_bias.detach().clone(),
        )


def load_state_report(checkpoint: str) -> nn.Module:
    """Load the checkpoint on CPU and return a loaded-state reporter."""
    model = _build_meta_model(checkpoint)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return LoadedStateReport(model)


def load_state_fn(checkpoint: str):
    """Return a picklable ``model_load`` for MPExecutor."""
    return partial(load_state_report, checkpoint=checkpoint)


def _component_mappings(prefix: str, rename: str, num_layers: int) -> dict:
    mappings = src_module("model").nv_embed_weight_mappings(num_layers)
    return {
        rename + key[len(prefix) :]: value
        for key, value in mappings.items()
        if key.startswith(prefix)
    }


class DecoderLayerHarness(nn.Module):
    """Run one backbone layer on the full token set.

    It selects the SP token shard of this rank and all-gathers the output.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        from vllm.distributed.parallel_state import get_tp_group

        model_mod = src_module("model")
        self.tp_group = get_tp_group()
        self.layer = model_mod.NVEmbedDecoderLayer(config, layer_idx)
        self.rotary = model_mod.NVEmbedRotaryEmbedding(config)
        self.bounds = model_mod.NVEmbedBackbone.attention_bounds

    def forward(self, hidden, positions, attn_metadata):
        from vllm_neuron.parallel.neuron_parallel_state import shard_select

        sp = self.tp_group.world_size > 1
        if sp:
            hidden = shard_select(hidden, 0, self.tp_group)
        pe = self.rotary(positions, hidden.device, hidden.dtype)
        bound_min, bound_max = self.bounds(positions, True)
        out = self.layer(hidden, pe, bound_min, bound_max, attn_metadata, sp)
        if sp:
            out = self.tp_group.all_gather(out, dim=0)
        return out


class LatentHeadHarness(nn.Module):
    """Run the latent head on the full token set."""

    def __init__(self, config):
        super().__init__()
        self.head = src_module("model").NVEmbedLatentHead(config)

    def forward(self, hidden):
        return self.head(hidden)


def load_component(
    checkpoint: str, component: str, layer_idx: int, num_blocks: int
) -> nn.Module:
    """Load one backbone layer (``"layer"``) or the latent head (``"head"``) on CPU."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    config = _read_config(checkpoint)
    if component == "layer":
        with torch.device("meta"):
            module = DecoderLayerHarness(config, layer_idx)
        mappings = _component_mappings(
            f"{BACKBONE}.layers.{layer_idx}.", "layer.", config.num_hidden_layers
        )
    elif component == "head":
        with torch.device("meta"):
            module = LatentHeadHarness(config)
        mappings = _component_mappings(f"{HEAD}.", "head.", config.num_hidden_layers)
    else:
        raise ValueError(f"Unknown component {component!r}. Use 'layer' or 'head'.")

    rank, ws = dist.get_rank(), dist.get_world_size()
    ckpt = SafetensorsCheckpoint(checkpoint, None)
    loaded = ckpt.load_sharded(rank, ws, module, mappings, torch.device("cpu"))
    state = {k: v.to(config.torch_dtype) for k, v in loaded.state_dict.items()}
    module.load_state_dict(state, strict=False, assign=True)
    missing = [n for n, p in module.named_parameters() if p.is_meta]
    assert not missing, f"Parameters are not loaded: {missing}"

    if component == "layer":
        attn = module.layer.self_attn
        shape = (
            num_blocks,
            attn.num_key_value_heads_per_rank,
            BLOCK_SIZE,
            attn.head_dim,
        )
        attn.k_cache = torch.zeros(shape, dtype=config.torch_dtype)
        attn.v_cache = torch.zeros(shape, dtype=config.torch_dtype)
    return module


def component_load_fn(
    checkpoint: str, component: str, layer_idx: int = 0, num_blocks: int = 1
):
    """Return a picklable ``model_load`` for MPExecutor."""
    return partial(
        load_component,
        checkpoint=checkpoint,
        component=component,
        layer_idx=layer_idx,
        num_blocks=num_blocks,
    )
