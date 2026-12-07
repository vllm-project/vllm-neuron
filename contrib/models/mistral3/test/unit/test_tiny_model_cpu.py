# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Mistral3 text model on 4 CPU ranks (TP 4), without vLLM. CPU only.

The test saves a tiny random checkpoint with the key layout of the pinned
checkpoint (``mistral3_reference.save_tiny_checkpoint``: 2 text layers with 8
Q heads and 2 KV heads of head_dim 128 and a hidden size of 512, one Pixtral
layer, the real vocabulary, and a ``consolidated.safetensors`` file). At TP 4
each rank holds 2 Q heads and 1 KV head, and each KV head is on 2 ranks: the
per-rank geometry of the 24B model at TP 16. Each rank builds the model through
the factory on the meta device, runs the production ``load_weights`` and moves
to the CPU, as the model runner does. The kernels run their torch paths.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks put
   back together give the checkpoint tensors, for the embedding, the LM head,
   the norms, the attention (with the KV replication) and the MLP.
2. ``test_prefill_and_decode_match_hf``: a prefill of a text prompt, padded to
   a bucket with the write slot -1, then two decode steps. The logits of the
   last prompt token and of each decode token match HF (three-way), and the
   padding writes do not reach the last KV block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mistral3/test/unit -v
"""

import importlib.util
import pathlib
import sys
from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_mistral3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mistral3_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 4
TEXT = _reference.TINY_TEXT_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
HEAD_DIM = TEXT["head_dim"]
VOCAB = TEXT["vocab_size"]

PROMPT = "A short summary of the history of the printing press:"
DECODE_STEPS = 2

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The prompt uses block 1. The
# last block (7) stays unused, so a padding write that wraps to the last block
# shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 4
# The prefill bucket: a multiple of TP, larger than the prompt.
BUCKET = 32


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_mistral3"))
    return _reference.save_tiny_checkpoint(path)


class _Harness(nn.Module):
    """Hold the model and its KV caches on one rank."""

    def __init__(self, model: nn.Module, caches: dict):
        super().__init__()
        self.model = model
        self.caches = caches

    def forward(self, kind, *args):
        if kind == "step":
            input_ids, positions, metadata, sampling_positions = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
            )
        if kind == "last_block_abs_max":
            return torch.stack(
                [
                    cache[NUM_KV_BLOCKS - 1].float().abs().max()
                    for pair in self.caches.values()
                    for cache in pair
                ]
            )
        if kind == "params":
            params = dict(self.model.named_parameters())
            return tuple(params[name].detach().clone() for name in args[0])
        if kind == "num_params":
            return torch.tensor(len(list(self.model.named_parameters())))
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load("factory").Mistral3ForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    with torch.device("meta"):
        model = Factory.from_configs(hf_config, text_neuron_config=neuron_config)
    model.load_weights(checkpoint_dir, torch.device("cpu"), None)
    model = model.to("cpu").eval()
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not on_meta, f"Parameters left on meta: {on_meta[:4]}"

    caches = {}
    for spec in model.get_kv_spec().layers:
        shape = (NUM_KV_BLOCKS, spec.num_kv_heads, KV_BLOCK_SIZE, spec.head_size)
        caches[spec.name] = [
            torch.zeros(shape, dtype=spec.dtype),
            torch.zeros(shape, dtype=spec.dtype),
        ]
    model.bind_kv_cache(caches)
    return _Harness(model, caches)


def _run(executor, *args):
    executor.dispatch(*args)
    outputs = executor.collect(timeout=1800)
    for rank, out in enumerate(outputs[1:], start=1):
        assert torch.equal(out, outputs[0]), f"rank {rank} differs from rank 0"
    return outputs[0]


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
    )


_HF_MODELS: dict = {}


def _hf(checkpoint_dir, dtype):
    """Return the HF tiny model in ``dtype``, loaded once per module."""
    if dtype not in _HF_MODELS:
        _HF_MODELS[dtype] = _reference.load_hf_model(checkpoint_dir, dtype)
    return _HF_MODELS[dtype]


def test_hf_reference_keeps_the_separate_lm_head(tiny_checkpoint):
    """The HF reference reads the checkpoint LM head; it does not tie it."""
    tensors = _reference.read_tensors(
        tiny_checkpoint,
        [_reference.HF_LM_HEAD_KEY, f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"],
    )
    model = _hf(tiny_checkpoint, torch.float32)
    lm_head = tensors[_reference.HF_LM_HEAD_KEY].float()
    embed = tensors[f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"].float()
    assert not torch.equal(lm_head, embed)
    assert torch.equal(model.lm_head.weight.detach(), lm_head)


def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors (BF16)."""
    text = _reference.HF_TEXT_PREFIX
    index = _reference.weight_map(tiny_checkpoint)
    keys = sorted(k for k in index if k.startswith("language_model."))
    tensors = _reference.read_tensors(tiny_checkpoint, keys)
    assert all(t.dtype == torch.bfloat16 for t in tensors.values())

    layer_leaves = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    names = ["language_model.embed_tokens.weight", "language_model.norm.weight"]
    names.append("lm_head.weight")
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in layer_leaves]
    # The model has no other parameter: no vision tower is built.
    assert int(_run(executor, "num_params")) == len(names)
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0),
        tensors[f"{text}.embed_tokens.weight"],
    )
    assert torch.equal(cat("lm_head.weight", 0), tensors[_reference.HF_LM_HEAD_KEY])
    same_on_each_rank("language_model.norm.weight", tensors[f"{text}.norm.weight"])

    # Per rank at TP 4: 2 Q heads and 1 KV head of head_dim 128. KV head h is
    # on ranks 2h and 2h + 1.
    q, kv = 2 * HEAD_DIM, HEAD_DIM
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        q_weight = torch.cat([w[:, :q] for w in qkv], dim=1).T
        assert torch.equal(q_weight, tensors[f"{hf}.self_attn.q_proj.weight"])
        for leaf, start in (("k_proj", q), ("v_proj", q + kv)):
            full = tensors[f"{hf}.self_attn.{leaf}.weight"]
            for rank, w in enumerate(qkv):
                head = rank // 2
                expected = full[head * HEAD_DIM : (head + 1) * HEAD_DIM]
                assert torch.equal(w[:, start : start + kv].T, expected), (
                    f"{leaf} of layer {layer} on rank {rank}"
                )
        assert torch.equal(
            cat(f"{ours}.self_attn.o_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.o_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.input_layernorm.weight", tensors[f"{hf}.input_layernorm.weight"]
        )
        same_on_each_rank(
            f"{ours}.post_attention_layernorm.weight",
            tensors[f"{hf}.post_attention_layernorm.weight"],
        )
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"


def _hf_last_logits(checkpoint_dir, ids, dtype):
    """Return the HF logits of the last position of ``ids``."""
    return _reference.hf_text_logits(_hf(checkpoint_dir, dtype), ids)[-1]


def test_prefill_and_decode_match_hf(tiny_checkpoint, executor):
    """A padded prefill and two decode steps give the HF logits."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    ids = tokenizer(PROMPT)["input_ids"]
    num_tokens = len(ids)
    assert ids[0] == tokenizer.bos_token_id
    assert num_tokens + DECODE_STEPS <= KV_BLOCK_SIZE
    assert num_tokens < BUCKET and BUCKET % TP == 0

    seq_blocks = [1]
    block_table = torch.zeros(1, MAX_BLOCKS_PER_SEQ, dtype=torch.int32)
    block_table[0, 0] = seq_blocks[0]

    def slot(position: int) -> int:
        return seq_blocks[position // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + (
            position % KV_BLOCK_SIZE
        )

    # Prefill: the prompt, then padding to the bucket with the write slot -1.
    pad = BUCKET - num_tokens
    metadata = _reference.attn_metadata(
        NUM_LAYERS,
        block_table,
        torch.tensor([slot(p) for p in range(num_tokens)] + [-1] * pad),
        KV_BLOCK_SIZE,
        num_tokens,
    )
    logits = _run(
        executor,
        "step",
        torch.tensor(ids + [0] * pad, dtype=torch.long),
        torch.tensor(list(range(num_tokens)) + [0] * pad, dtype=torch.long),
        metadata,
        torch.tensor([num_tokens - 1]),
    )
    assert logits.shape == (1, VOCAB)
    ours = [logits[0].float()]

    # The padding writes went to the null block, not to the last block.
    assert float(_run(executor, "last_block_abs_max").max()) == 0.0

    # Decode the FP32 HF argmax tokens.
    refs = {torch.float32: [], torch.bfloat16: []}
    seq = list(ids)
    for step in range(DECODE_STEPS + 1):
        for dtype in refs:
            refs[dtype].append(_hf_last_logits(tiny_checkpoint, seq, dtype))
        if step == DECODE_STEPS:
            break
        token = int(refs[torch.float32][-1].argmax())
        position = len(seq)
        seq.append(token)
        decode_metadata = _reference.attn_metadata(
            NUM_LAYERS, block_table, torch.tensor([slot(position)]), KV_BLOCK_SIZE, 1
        )
        logits = _run(
            executor,
            "step",
            torch.tensor([token], dtype=torch.long),
            torch.tensor([position], dtype=torch.long),
            decode_metadata,
            torch.tensor([0]),
        )
        ours.append(logits[0].float())

    assert_close_three_way(
        refs[torch.float32],
        refs[torch.bfloat16],
        ours,
        name="tiny/prefill_and_decode",
    )
