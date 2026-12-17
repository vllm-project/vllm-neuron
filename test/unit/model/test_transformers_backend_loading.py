"""CPU checks of how the Transformers backend builds its model and loads weights.

The runner builds the model on the meta device, then loads the weights of each
rank (or, compiling on the CPU, loads none): the module structure, sharded for
tensor parallelism, must be final before the load.

Run:  VLLM_NEURON_CPU_MODE=1 pytest -q test/unit/model/test_transformers_backend_loading.py
"""

import copy

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from test_transformers_backend_hybrid import SHORT_CONVS_SUPPORTED
from test_transformers_backend_tp import _ThreadGroup
from transformers import (
    ApertusConfig,
    AutoModelForCausalLM,
    Lfm2MoeConfig,
    LlamaConfig,
    MixtralConfig,
    Olmo2Config,
)

import vllm_neuron.model.transformers.model as backend_module
from vllm_neuron.model.transformers.model import (
    MIN_TRANSFORMERS_FOR_SHORT_CONVS,
    TransformersForCausalLM,
    _shard_for_tensor_parallel,
    _shard_lm_head,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

COMMON = {
    "vocab_size": 96,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "pad_token_id": 0,
}
LFM2_MOE = {
    **COMMON,
    "moe_intermediate_size": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "num_dense_layers": 1,
    "layer_types": ["conv", "full_attention"],
}
# Whether the checkpoint loads per rank (load_sharded_pipelined), or through
# transformers (a weight conversion other than stacking experts).
SHARDED = {
    "llama": True,
    "olmo2": True,
    "apertus": True,
    "mixtral": True,
    "lfm2_moe": True,
    "lfm2_moe_fused": True,
}
CONFIGS = {
    # Tied embeddings; at TP 4 the KV heads are replicated.
    "llama": lambda: LlamaConfig(**COMMON, tie_word_embeddings=True),
    # q/k/v gathered (colwise_gather_output), o_proj replicated.
    "olmo2": lambda: Olmo2Config(**COMMON),
    # 0-dim persistent buffers (the xIELU activation's beta and eps).
    "apertus": lambda: ApertusConfig(**COMMON),
    # Experts sharded and wrapped in an all-reduce; a checkpoint of per-expert
    # weights, stacked when they load.
    "mixtral": lambda: MixtralConfig(
        **COMMON, num_local_experts=4, num_experts_per_tok=2
    ),
    # Short convolutions, and a persistent buffer (the router's expert_bias).
    "lfm2_moe": lambda: Lfm2MoeConfig(**LFM2_MOE),
    # Saved with its fused experts, which load without a conversion.
    "lfm2_moe_fused": lambda: Lfm2MoeConfig(**LFM2_MOE),
}


def saved_reference(name: str, tmp_path) -> torch.nn.Module:
    torch.manual_seed(0)
    config = CONFIGS[name]()
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for buffer in model.buffers():
            if buffer.dtype.is_floating_point and not buffer.any():
                buffer.normal_()  # e.g. a zero-initialized expert_bias
    if name.endswith("_fused"):
        config.save_pretrained(tmp_path)
        state = {n: t.contiguous() for n, t in model.state_dict().items()}
        del state["lm_head.weight"]  # tied
        save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    else:
        model.save_pretrained(tmp_path)
    return model


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_loads_each_rank_into_the_structure_built_on_meta(
    name, tp_size, tmp_path, monkeypatch
):
    if name.startswith("lfm2") and not SHORT_CONVS_SUPPORTED:
        pytest.skip(
            f"short convolutions need transformers {MIN_TRANSFORMERS_FOR_SHORT_CONVS}"
        )
    reference = saved_reference(name, tmp_path)
    group = _ThreadGroup(tp_size)
    # The ranks share the store that says which files are in the page cache.
    store = torch.distributed.HashStore()
    monkeypatch.setattr(
        torch.distributed.distributed_c10d, "_get_default_store", lambda: store
    )
    full_loads = []
    load_from_full_model = TransformersForCausalLM._load_from_full_model
    monkeypatch.setattr(
        TransformersForCausalLM,
        "_load_from_full_model",
        lambda self, full: full_loads.append(1) or load_from_full_model(self, full),
    )
    for rank in range(tp_size):
        tp_group = group.rank_view(rank)
        monkeypatch.setattr(backend_module, "_tp_group", lambda g=tp_group: g)
        with torch.device("meta"):
            backend = TransformersForCausalLM(copy.deepcopy(reference.config), None)
        assert all(p.is_meta for p in backend.model.parameters())
        # The buffers that no checkpoint holds (e.g. the rotary inv_freq) keep
        # the values they are built with.
        persistent = backend.model.state_dict()
        buffers = {
            n: b for n, b in backend.model.named_buffers() if n not in persistent
        }
        assert buffers and not any(b.is_meta for b in buffers.values())
        layout = {n: p.shape for n, p in backend.model.named_parameters()}

        backend.load_weights(str(tmp_path), torch.device("cpu"), None)

        # The weight load changes no module: the graph compiled without it
        # (VLLM_NEURON_CPU_COMPILE) is the one that runs.
        assert {n: p.shape for n, p in backend.model.named_parameters()} == layout
        expected = copy.deepcopy(reference)
        if tp_size > 1:
            _shard_for_tensor_parallel(expected, tp_group)
            _shard_lm_head(expected, tp_group)
        expected_state = {
            n.replace(".module.", "."): t for n, t in expected.state_dict().items()
        }
        for n, tensor in backend.model.state_dict().items():
            torch.testing.assert_close(
                tensor, expected_state[n.replace(".module.", ".")], rtol=0, atol=0
            )
        for n, buffer in buffers.items():
            torch.testing.assert_close(
                buffer, dict(reference.named_buffers())[n], rtol=0, atol=0
            )
        assert len(full_loads) == (0 if SHARDED[name] else rank + 1)
        if reference.config.tie_word_embeddings:
            model = backend.model
            head, embed = model.lm_head.weight, model.get_input_embeddings().weight
            if tp_size == 1:
                assert head is embed
            else:
                # The vocabulary-parallel head holds its shard of the embedding.
                shard = embed.shape[0] // tp_size
                torch.testing.assert_close(
                    head, embed[rank * shard : (rank + 1) * shard], rtol=0, atol=0
                )


def test_reads_0_dim_tensors(tmp_path):
    scalar = torch.tensor(1.5, dtype=torch.bfloat16)
    save_file({"scalar": scalar}, tmp_path / "model.safetensors")
    # A persistent buffer, read whole.
    assert SafetensorsCheckpoint(str(tmp_path)).get_tensor("scalar").equal(scalar)
    # A parameter with no sharding, read by the default weight loader.
    with safe_open(tmp_path / "model.safetensors", framework="pt") as f:
        loaded = SafetensorsWeightLoader().load([f.get_slice("scalar")], rank=0)
    assert loaded.equal(scalar)
