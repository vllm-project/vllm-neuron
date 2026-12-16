"""CPU check of the Transformers-backend tensor parallelism.

Each simulated rank (a thread) shards its copy of the same tiny random Llama
with ``_shard_for_tensor_parallel``, and must reproduce the logits of the
unsharded model. The all-reduce sums the ranks' tensors in process.

Run:  VLLM_NEURON_CPU_MODE=1 pytest -q test/unit/model/test_transformers_backend_tp.py
"""

import copy
import threading

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    CohereConfig,
    Gemma2Config,
    GlmConfig,
    GraniteConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Olmo2Config,
    Phi3Config,
)

from vllm_neuron.model.transformers.model import (
    TransformersForCausalLM,
    _shard_expert_param,
    _shard_for_tensor_parallel,
    _shard_lm_head,
)


class _ThreadGroup:
    """The subset of vLLM's GroupCoordinator the sharding uses, over threads."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._slots: list[torch.Tensor | None] = [None] * world_size

    def rank_view(self, rank: int) -> "_RankGroup":
        return _RankGroup(self, rank)


class _RankGroup:
    def __init__(self, group: _ThreadGroup, rank: int):
        self._group = group
        self.rank_in_group = rank
        self.world_size = group.world_size

    def _exchange(self, x: torch.Tensor) -> list[torch.Tensor]:
        g = self._group
        g._slots[self.rank_in_group] = x
        g._barrier.wait()
        slots = list(g._slots)
        g._barrier.wait()
        return slots

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(self._exchange(x)).sum(0)

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat(self._exchange(x), dim=dim)


def _sharded_outputs(model, tp_size, run, hf_model=lambda m: m, head=False):
    """``run(shard)`` on each rank's copy of ``model``, in threads, after
    sharding the transformers model ``hf_model(copy)`` (and its LM head over
    the vocabulary with ``head``)."""
    group = _ThreadGroup(tp_size)
    outputs, errors = [None] * tp_size, []

    def rank_main(rank: int) -> None:
        try:
            shard = copy.deepcopy(model)
            _shard_for_tensor_parallel(hf_model(shard), group.rank_view(rank))
            if head:
                assert _shard_lm_head(hf_model(shard), group.rank_view(rank))
            with torch.no_grad():
                outputs[rank] = run(shard)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            group._barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    return outputs


@pytest.mark.parametrize(
    "tp_size, num_kv_heads, tied",
    [
        (2, 4, False),
        (4, 4, False),
        (4, 2, False),  # this one and the next replicate KV heads
        (8, 2, False),
        (2, 4, True),
    ],
)
def test_sharded_logits_match(tp_size, num_kv_heads, tied):
    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=num_kv_heads,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=96,
        attention_bias=True,
        tie_word_embeddings=tied,
        torch_dtype=torch.float32,
    )
    if tied:
        # What transformers 5.17 to 5.19 add to the plan of a tied model.
        config.base_model_tp_plan = {
            **config.base_model_tp_plan,
            "embed_tokens": "embedding_rowwise",
        }
    model = LlamaForCausalLM(config).eval()
    input_ids = torch.arange(12).unsqueeze(0)
    with torch.no_grad():
        reference = model(input_ids).logits
    for out in _sharded_outputs(model, tp_size, lambda m: m(input_ids).logits):
        torch.testing.assert_close(out, reference, rtol=1e-4, atol=1e-4)


# The logit transforms after the head: final_logit_softcapping (Gemma 2),
# logit_scale (Cohere), logits_scaling (Granite).
@pytest.mark.parametrize(
    "config_cls, extra",
    [
        (LlamaConfig, {"tie_word_embeddings": False}),
        (LlamaConfig, {"tie_word_embeddings": True}),
        (Gemma2Config, {"final_logit_softcapping": 0.5}),
        (CohereConfig, {"logit_scale": 0.25}),
        (GraniteConfig, {"logits_scaling": 4.0}),
    ],
    ids=["llama", "llama_tied", "gemma2", "cohere", "granite"],
)
def test_vocab_parallel_head_logits_are_the_shards(config_cls, extra):
    torch.manual_seed(0)
    config = config_cls(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=96,
        pad_token_id=0,
        torch_dtype=torch.float32,
        **extra,
    )
    model = AutoModelForCausalLM.from_config(config).eval()
    input_ids = torch.arange(12).unsqueeze(0)
    with torch.no_grad():
        reference = model(input_ids).logits
    shards = _sharded_outputs(model, 2, lambda m: m(input_ids).logits, head=True)
    assert shards[0].shape[-1] == 48
    torch.testing.assert_close(
        torch.cat(shards, dim=-1), reference, rtol=1e-4, atol=1e-4
    )


def test_vocab_parallel_head_needs_an_even_split():
    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_hidden_layers=1,
        vocab_size=97,
    )
    model = LlamaForCausalLM(config)
    assert not _shard_lm_head(model, _ThreadGroup(2).rank_view(0))
    assert model.lm_head.out_features == 97


# Plans with colwise_gather_output and rowwise_split_input: on the q/k/v
# projections (OLMo-2), or on fused qkv_proj and gate_up_proj (Phi-3, GLM).
@pytest.mark.parametrize("config_cls", [Olmo2Config, Phi3Config, GlmConfig])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_gathered_styles_logits_match(config_cls, tp_size):
    torch.manual_seed(0)
    config = config_cls(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        vocab_size=96,
        pad_token_id=0,
        torch_dtype=torch.float32,
    )
    assert "colwise_gather_output" in config.base_model_tp_plan.values()
    model = AutoModelForCausalLM.from_config(config).eval()
    input_ids = torch.arange(12).unsqueeze(0)
    with torch.no_grad():
        reference = model(input_ids).logits
    for out in _sharded_outputs(model, tp_size, lambda m: m(input_ids).logits):
        torch.testing.assert_close(out, reference, rtol=1e-4, atol=1e-4)


def test_gathered_attention_caches_all_kv_heads():
    """OLMo-2's attention runs all its heads on each rank: so does its cache."""
    config = Olmo2Config(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=96,
        pad_token_id=0,
    )
    backend = TransformersForCausalLM(config, None)
    specs = _sharded_outputs(
        backend, 2, lambda b: b.get_kv_spec().layers[0], hf_model=lambda b: b.model
    )
    assert all(spec.num_kv_heads == 2 for spec in specs)


def test_refuses_an_uneven_split():
    """An intermediate size that TP does not divide: no channel may be dropped."""
    config = LlamaConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=63,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config).eval()
    with pytest.raises(NotImplementedError, match="not a multiple of"):
        _shard_for_tensor_parallel(model, _ThreadGroup(2).rank_view(0))


def test_shards_interleaved_packed_experts():
    """[gate0, up0, gate1, up1, ...] experts (is_concatenated False) slice like colwise."""
    experts = torch.nn.Module()
    experts.is_concatenated = False
    experts.gate_up_proj = torch.nn.Parameter(torch.arange(2 * 8 * 3.0).view(2, 8, 3))
    full = experts.gate_up_proj.detach().clone()
    _shard_expert_param(experts, "gate_up_proj", "packed_colwise", rank=1, tp_size=2)
    torch.testing.assert_close(experts.gate_up_proj.data, full[:, 4:])
