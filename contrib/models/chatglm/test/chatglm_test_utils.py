# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the ChatGLM contrib tests.

The helpers give:
- The pinned checkpoint (``zai-org/chatglm3-6b`` at a fixed revision), its
  ``config.json`` and a sentencepiece tokenizer with the ChatGLM3 prompt
  prefix.
- A tiny random ChatGLM checkpoint in the layout of the published checkpoint,
  for the CPU tests of the full load and forward paths.
- Attention metadata builders for prefill and decode.
- Picklable ``model_load`` functions and harness modules for ``MPExecutor``.

The checkpoint comes from the environment: ``CHATGLM3_6B_CHECKPOINT_PATH``
points at a local copy of the pinned revision. Without it, the files come from
the HuggingFace Hub at the pinned revision.
"""

from __future__ import annotations

import json
import os

import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "zai-org/chatglm3-6b"
HF_REVISION = "e9e0406d062cdb887444fe5bd546833920abd4ac"
# The architecture of the checkpoint's config.json, and the second name that
# vLLM maps to its own ChatGLM class.
ARCHITECTURE = "ChatGLMModel"
ARCHITECTURES = ("ChatGLMModel", "ChatGLMForConditionalGeneration")
CHECKPOINT_ENV = "CHATGLM3_6B_CHECKPOINT_PATH"

BLOCK_SIZE = 32
COLLECT_TIMEOUT_S = 1800

# A tiny ChatGLM geometry: 8 Q heads of 32 dims and 2 KV groups, 2 layers.
# The same checkpoint loads at TP 1, TP 2 and TP 4. At TP 4 each rank has 2 Q
# heads and 1 KV head, and each KV group is on 2 ranks, as the 2 groups of
# ChatGLM3-6B are on 4 ranks each at TP 8.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "chatglm",
    "padded_vocab_size": 1024,
    "hidden_size": 256,
    "ffn_hidden_size": 384,
    "num_layers": 2,
    "num_attention_heads": 8,
    "kv_channels": 32,
    "multi_query_attention": True,
    "multi_query_group_num": 2,
    "seq_length": 2048,
    "layernorm_epsilon": 1e-5,
    "rmsnorm": True,
    "post_layer_norm": True,
    "add_bias_linear": False,
    "add_qkv_bias": True,
    "apply_residual_connection_post_layernorm": False,
    "original_rope": True,
    "tie_word_embeddings": False,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


# =============================================================================
# Pinned checkpoint
# =============================================================================


def get_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint revision.

    ``CHATGLM3_6B_CHECKPOINT_PATH`` points at a checkpoint that is already on
    disk. Without it, download the JSON files, ``tokenizer.model`` and the
    safetensors shards of the pinned revision (about 12.5 GB) from the Hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path} has no config.json. Set the variable to "
                "a ChatGLM3-6B checkpoint directory."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
    )


def get_checkpoint_file(name: str) -> str:
    """Return a local path of one file of the pinned checkpoint revision.

    Read it from ``CHATGLM3_6B_CHECKPOINT_PATH`` when the variable is set.
    Otherwise download that one file at the pinned revision.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return os.path.join(path, name)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=HF_REVISION)


def get_config_dict() -> dict:
    """Return ``config.json`` of the pinned checkpoint revision as a dict."""
    with open(get_checkpoint_file("config.json")) as f:
        return json.load(f)


class ChatGLMTokenizer:
    """Sentencepiece tokenization with the ChatGLM3 special token ids.

    The checkpoint's tokenizer is remote code (``tokenization_chatglm.py``).
    This class gives the same ids for plain text without running that code:
    the ``[gMASK]`` and ``sop`` prefix, then the sentencepiece ids of the
    text. The special tokens follow the sentencepiece vocabulary in the order
    of the checkpoint's tokenizer.

    It has the two methods that ``get_cached_reference_goldens`` calls:
    ``__call__`` with one prompt, and ``decode``.
    """

    SPECIAL = [
        "[MASK]",
        "[gMASK]",
        "[sMASK]",
        "sop",
        "eop",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
    ]

    def __init__(self, tokenizer_model: str):
        from sentencepiece import SentencePieceProcessor

        self.sp = SentencePieceProcessor(model_file=tokenizer_model)
        base = self.sp.vocab_size()
        self.special = {tok: base + i for i, tok in enumerate(self.SPECIAL)}
        self.vocab_size = base + len(self.SPECIAL)

    @property
    def prefix(self) -> list[int]:
        return [self.special["[gMASK]"], self.special["sop"]]

    def encode(self, text: str) -> list[int]:
        return self.prefix + list(self.sp.encode(text))

    def __call__(self, texts, return_tensors=None, **kwargs) -> dict:
        assert isinstance(texts, list) and len(texts) == 1, (
            "Encode one prompt at a time. The prompts have no padding."
        )
        ids = self.encode(texts[0])
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": [ids]}

    def decode(self, ids) -> str:
        names = {v: k for k, v in self.special.items()}
        out, buffer = "", []
        for token in list(ids):
            token = int(token)
            if token in names:
                out += self.sp.decode(buffer) + names[token]
                buffer = []
            elif token < self.sp.vocab_size():
                buffer.append(token)
        return out + self.sp.decode(buffer)


def get_tokenizer() -> ChatGLMTokenizer:
    """Return the sentencepiece tokenizer of the pinned checkpoint."""
    return ChatGLMTokenizer(get_checkpoint_file("tokenizer.model"))


# =============================================================================
# vLLM logits
# =============================================================================


def full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This replaces the plugin's ``create_offline_vllm_generate_fn`` for two
    reasons. The engine runs with ``skip_tokenizer_init=True``, and that
    helper reads the vocabulary size from ``llm.get_tokenizer()``. And the
    model scores 65,024 ids while the tokenizer has 64,798, so a row sized from
    the tokenizer would not have the width of the reference. This function
    requests all ``vocab_size`` ids with ``detokenize=False`` (the comparison
    reads logits, never strings) and builds each row with that length.
    ``ignore_eos=True`` decodes exactly ``output_length`` tokens, as the
    reference does.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``padded_vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            logprobs=vocab_size,
            detokenize=False,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.logprobs) == output_length, (
                f"{len(completion.logprobs)} decode steps, expected {output_length}."
            )
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) == vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
                    [lp.logprob for lp in logprob_dict.values()]
                )
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# =============================================================================
# Tiny random checkpoint
# =============================================================================


def write_tiny_checkpoint(path: str, seed: int = 0, **overrides) -> dict:
    """Write a tiny random ChatGLM checkpoint in the published layout.

    The published checkpoint stores ``transformer.*`` keys in safetensors
    shards with a ``model.safetensors.index.json``, in float16, and holds the
    ``rotary_pos_emb.inv_freq`` buffer, which the model does not load. This
    function writes the same layout in two shards. Every weight, bias and norm
    gets a random value, so each one counts.

    Args:
        path: The output directory.
        seed: The random seed of the values.
        **overrides: Fields that replace the ``TINY_CONFIG`` values.

    Returns:
        The config dict that was written.
    """
    from safetensors.torch import save_file

    config = {**TINY_CONFIG, **overrides}
    g = torch.Generator().manual_seed(seed)
    hidden = config["hidden_size"]
    heads, groups = config["num_attention_heads"], config["multi_query_group_num"]
    d = config["kv_channels"]
    ffn = config["ffn_hidden_size"]
    vocab = config["padded_vocab_size"]

    def rnd(*shape, scale=0.05, base=0.0):
        return base + scale * torch.randn(*shape, generator=g)

    shards = [{}, {}]
    shards[0]["transformer.embedding.word_embeddings.weight"] = rnd(
        vocab, hidden, scale=0.5
    )
    shards[0]["transformer.rotary_pos_emb.inv_freq"] = 1.0 / (
        10000 ** (torch.arange(0, d // 2, 2, dtype=torch.float) / (d // 2))
    )
    for i in range(config["num_layers"]):
        p = f"transformer.encoder.layers.{i}"
        shard = shards[0] if i == 0 else shards[1]
        qkv_rows = (heads + 2 * groups) * d
        shard[f"{p}.input_layernorm.weight"] = rnd(hidden, scale=0.1, base=1.0)
        shard[f"{p}.self_attention.query_key_value.weight"] = rnd(qkv_rows, hidden)
        shard[f"{p}.self_attention.query_key_value.bias"] = rnd(qkv_rows, scale=0.2)
        shard[f"{p}.self_attention.dense.weight"] = rnd(hidden, heads * d)
        shard[f"{p}.post_attention_layernorm.weight"] = rnd(hidden, scale=0.1, base=1.0)
        shard[f"{p}.mlp.dense_h_to_4h.weight"] = rnd(2 * ffn, hidden)
        shard[f"{p}.mlp.dense_4h_to_h.weight"] = rnd(hidden, ffn)
    shards[1]["transformer.encoder.final_layernorm.weight"] = rnd(
        hidden, scale=0.1, base=1.0
    )
    shards[1]["transformer.output_layer.weight"] = rnd(vocab, hidden)

    os.makedirs(path, exist_ok=True)
    weight_map = {}
    for n, shard in enumerate(shards):
        name = f"model-0000{n + 1}-of-00002.safetensors"
        state = {k: v.to(torch.float16).contiguous() for k, v in shard.items()}
        save_file(state, os.path.join(path, name), metadata={"format": "pt"})
        weight_map.update({k: name for k in state})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({**config, "torch_dtype": "float16"}, f, indent=1)
    return config


def read_checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of the checkpoint shards, in their stored dtype."""
    from safetensors.torch import load_file

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    out = {}
    for name in files:
        out.update(load_file(os.path.join(checkpoint, name)))
    return out


def rotate_half_row_order(head_dim: int) -> list[int]:
    """Return the order of the original head dims in a loaded Q or K head.

    The original model rotates the pairs (2j, 2j + 1) of the first
    ``head_dim // 2`` dims and passes the other dims. A rotate_half layout
    keeps the two parts of pair j at dims j and j + head_dim // 2. Entry ``n``
    of the result is the original dim at dim ``n`` of the loaded head. The
    pass dims fill the free places in their original order.
    """
    rotary = head_dim // 2
    pairs = rotary // 2
    passing = list(range(rotary, head_dim))
    free = head_dim // 2 - pairs
    first = [2 * j for j in range(pairs)] + passing[:free]
    second = [2 * j + 1 for j in range(pairs)] + passing[free:]
    return first + second


# =============================================================================
# Attention metadata
# =============================================================================


def attn_metadata(
    layer_names: list[str],
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
) -> dict:
    """Build the per-layer attention metadata of one forward step."""
    entry = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[-1],
        "cached_seq_len": None,
        "kv_segment_size": None,
    }
    return {name: dict(entry) for name in layer_names}


def sequence_slots(blocks: list[int], start: int, count: int) -> torch.Tensor:
    """Return the cache slots of positions ``start .. start + count - 1``.

    Position ``p`` of the sequence is in block ``blocks[p // BLOCK_SIZE]`` at
    offset ``p % BLOCK_SIZE``.
    """
    return torch.tensor(
        [
            blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE
            for p in range(start, start + count)
        ],
        dtype=torch.int64,
    )


# =============================================================================
# MPExecutor harnesses (top-level, picklable model_load functions)
# =============================================================================


def _neuron_config():
    from vllm_neuron.model.neuron_config import NeuronConfig

    return NeuronConfig(on_device_sampling_config=None)


class LoadReport(nn.Module):
    """Return the counts of the load check of one rank as a tensor."""

    def __init__(self, report: torch.Tensor):
        super().__init__()
        self.report = report

    def forward(self, _unused):
        return self.report


def check_loaded_model(model: nn.Module, raw: dict, config: dict) -> torch.Tensor:
    """Check every loaded parameter of one rank against the raw checkpoint.

    The expected slices come from the raw tensors with explicit indices and
    ``rotate_half_row_order``. They do not use the loader transforms of
    ``src/model.py``.

    Returns:
        ``[number of parameters, number of mapped checkpoint keys]``.

    Raises:
        AssertionError: If a mapping, a dtype or a value is wrong.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    params = dict(model.named_parameters())
    mappings = model.checkpoint_mappings(config["num_layers"], True)
    assert set(mappings) == set(params), sorted(set(mappings) ^ set(params))[:5]
    # Every checkpoint key except the RoPE buffer is mapped.
    unmapped = set(raw) - set(mappings.values())
    assert unmapped == {"transformer.rotary_pos_emb.inv_freq"}, sorted(unmapped)
    for name, value in params.items():
        assert not value.is_meta, f"rank {rank}: {name} is on the meta device"
        assert value.dtype == torch.bfloat16, f"rank {rank}: {name} is {value.dtype}"
        assert torch.isfinite(value.float()).all(), f"rank {rank}: {name} is not set"

    heads, groups = config["num_attention_heads"], config["multi_query_group_num"]
    d = config["kv_channels"]
    nh = heads // world_size
    if world_size >= groups:
        kv_groups = [rank // (world_size // groups)]
    else:
        per_rank = groups // world_size
        kv_groups = list(range(rank * per_rank, (rank + 1) * per_rank))
    order = torch.tensor(rotate_half_row_order(d))
    ffn = config["ffn_hidden_size"] // world_size
    vocab = config["padded_vocab_size"] // world_size

    def eq(name, expected):
        actual = params[name].detach()
        expected = expected.to(torch.bfloat16)
        assert actual.shape == expected.shape, f"rank {rank}: {name} {actual.shape}"
        assert torch.equal(actual, expected), f"rank {rank}: {name} differs"

    rows = slice(rank * vocab, (rank + 1) * vocab)
    eq(
        "model.embed_tokens.weight",
        raw["transformer.embedding.word_embeddings.weight"][rows],
    )
    eq("lm_head.weight", raw["transformer.output_layer.weight"][rows])
    eq("model.norm.weight", raw["transformer.encoder.final_layernorm.weight"])

    for i in range(config["num_layers"]):
        p, c = f"model.layers.{i}", f"transformer.encoder.layers.{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            eq(f"{p}.{norm}.weight", raw[f"{c}.{norm}.weight"])

        def head_rows(t, start, h, permute):
            head = t[start + h * d : start + (h + 1) * d]
            return head[order] if permute else head

        for kind in ("weight", "bias"):
            t = raw[f"{c}.self_attention.query_key_value.{kind}"]
            q = [head_rows(t, 0, rank * nh + j, True) for j in range(nh)]
            k = [head_rows(t, heads * d, g, True) for g in kv_groups]
            v = [head_rows(t, (heads + groups) * d, g, False) for g in kv_groups]
            expected = torch.cat(q + k + v)
            expected = expected.t() if kind == "weight" else expected.unsqueeze(0)
            eq(f"{p}.self_attn.qkv_proj_{kind}", expected)

        dense = raw[f"{c}.self_attention.dense.weight"]
        eq(
            f"{p}.self_attn.o_proj_weight",
            dense[:, rank * nh * d : (rank + 1) * nh * d].t(),
        )
        h_to_4h = raw[f"{c}.mlp.dense_h_to_4h.weight"]
        full_ffn = config["ffn_hidden_size"]
        eq(f"{p}.mlp.gate_proj_weight", h_to_4h[rank * ffn : (rank + 1) * ffn].t())
        eq(
            f"{p}.mlp.up_proj_weight",
            h_to_4h[full_ffn + rank * ffn : full_ffn + (rank + 1) * ffn].t(),
        )
        down = raw[f"{c}.mlp.dense_4h_to_h.weight"]
        eq(f"{p}.mlp.down_proj_weight", down[:, rank * ffn : (rank + 1) * ffn].t())

    return torch.tensor([len(params), len(set(mappings.values()))])


def load_and_check_model(checkpoint: str, config_dict: dict) -> nn.Module:
    """model_load for MPExecutor: load the model and check every parameter.

    Each parameter is filled with NaN before the load, so a parameter that the
    load skips fails the finite check.
    """
    factory = src_module("factory").ChatGLMForCausalLM
    model = factory.from_configs(config_dict, _neuron_config())
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(float("nan"))
    model.load_weights(checkpoint, torch.device("cpu"), None)
    report = check_loaded_model(model, read_checkpoint_tensors(checkpoint), config_dict)
    return LoadReport(report)


class TinyEngine(nn.Module):
    """Run one sequence through prefill and decode steps, as the runner does.

    The sequence uses the cache blocks ``blocks``. Block 0 is the null block of
    the KV cache, so no sequence uses it; the block table pads the row with it.

    ``forward(prompt_ids, decode_ids, prefill_pad, decode_pad_rows)``:
    - Prefill the prompt in one step. ``prefill_pad`` extra tokens follow the
      prompt with the pad slot -1, as a bucket-padded prefill has.
    - Then decode ``decode_ids`` one token per step. ``decode_pad_rows`` extra
      batch rows follow the sequence with the slot -1 and a block table of -1.

    It returns the logits of the prompt positions, the logits of each decode
    step, and the K and V caches of the first layer.
    """

    def __init__(self, model: nn.Module, num_blocks: int, blocks: list[int]):
        super().__init__()
        self.model = model
        self.blocks = blocks
        self.num_blocks = num_blocks
        spec = model.get_kv_spec()
        caches = {}
        for layer in spec.layers:
            shape = (num_blocks, layer.num_kv_heads, BLOCK_SIZE, layer.head_size)
            caches[layer.name] = [
                torch.zeros(shape, dtype=torch.bfloat16),
                torch.zeros(shape, dtype=torch.bfloat16),
            ]
        model.bind_kv_cache(caches)
        self.caches = caches
        self.layer_names = [layer.name for layer in spec.layers]

    def forward(self, prompt_ids, decode_ids, prefill_pad: int, decode_pad_rows: int):
        T = prompt_ids.shape[0]
        width = self.num_blocks - 1
        row = self.blocks + [0] * (width - len(self.blocks))
        table = torch.tensor([row], dtype=torch.int32)
        slots = sequence_slots(self.blocks, 0, T)
        ids = prompt_ids
        positions = torch.arange(T, dtype=torch.int32)
        if prefill_pad:
            ids = torch.cat([ids, torch.zeros(prefill_pad, dtype=ids.dtype)])
            positions = torch.cat(
                [positions, torch.zeros(prefill_pad, dtype=torch.int32)]
            )
            slots = torch.cat([slots, torch.full((prefill_pad,), -1)])
        meta = attn_metadata(self.layer_names, ids.shape[0], slots, table)
        prefill_logits = self.model(
            input_ids=ids,
            positions=positions,
            attn_metadata=meta,
            sampling_positions=torch.arange(T, dtype=torch.int64),
        )

        decode_logits = []
        pad_table = torch.full((decode_pad_rows, width), -1, dtype=torch.int32)
        decode_table = torch.cat([table, pad_table])
        for step, token in enumerate(decode_ids.tolist()):
            pos = T + step
            ids = torch.tensor([token] + [0] * decode_pad_rows, dtype=prompt_ids.dtype)
            positions = torch.tensor([pos] + [0] * decode_pad_rows, dtype=torch.int32)
            slots = torch.cat(
                [
                    sequence_slots(self.blocks, pos, 1),
                    torch.full((decode_pad_rows,), -1),
                ]
            )
            meta = attn_metadata(self.layer_names, 1, slots, decode_table)
            logits = self.model(
                input_ids=ids,
                positions=positions,
                attn_metadata=meta,
                sampling_positions=torch.arange(1 + decode_pad_rows, dtype=torch.int64),
            )
            decode_logits.append(logits[:1])

        k_cache, v_cache = self.caches[self.layer_names[0]]
        return (
            prefill_logits.float(),
            torch.cat(decode_logits).float(),
            k_cache.clone(),
            v_cache.clone(),
        )


def load_tiny_engine(
    checkpoint: str, config_dict: dict, num_blocks: int, blocks: list[int]
) -> nn.Module:
    """model_load for MPExecutor: the full model with logits output (no sampler)."""
    assert dist.is_initialized()
    factory = src_module("factory").ChatGLMForCausalLM
    model = factory.from_configs(config_dict, _neuron_config())
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return TinyEngine(model, num_blocks, blocks)
