# SPDX-License-Identifier: Apache-2.0
"""CPU tests on a tiny random EmbeddingGemma checkpoint, against HF Gemma3.

No download and no Neuron device is needed:

    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/embedding_gemma/test/unit -v
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

_LOADER_NAME = "contrib_embedding_gemma_local_src"
if _LOADER_NAME in sys.modules:
    _local_src = sys.modules[_LOADER_NAME]
else:
    _spec = importlib.util.spec_from_file_location(
        _LOADER_NAME, Path(__file__).resolve().parents[1] / "_local_src.py"
    )
    _local_src = importlib.util.module_from_spec(_spec)
    sys.modules[_LOADER_NAME] = _local_src
    _spec.loader.exec_module(_local_src)

_config = _local_src.load("config")
_model = _local_src.load("model")

HIDDEN, DENSE, VOCAB = 128, 256, 512
WINDOW = 8  # checkpoint value: 4 tokens on each side
LENGTHS = [37, 5, 20]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Write a tiny checkpoint in the layout of google/embeddinggemma-300m."""
    from transformers import Gemma3TextConfig, Gemma3TextModel

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("embedding_gemma")
    config = Gemma3TextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=192,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        query_pre_attn_scalar=256,
        sliding_window=WINDOW,
        sliding_window_pattern=6,
        use_bidirectional_attention=True,
        max_position_embeddings=2048,
    )
    model = Gemma3TextModel(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            # The defaults make the norms trivial and the attention flat, which
            # would hide a wrong gamma or a wrong window.
            if "norm" in name:
                param.uniform_(-0.5, 0.5)
            elif "embed_tokens" not in name:
                param.normal_(std=0.1)
    model.save_pretrained(path)

    modules = [
        ("", "sentence_transformers.models.Transformer"),
        ("1_Pooling", "sentence_transformers.models.Pooling"),
        ("2_Dense", "sentence_transformers.models.Dense"),
        ("3_Dense", "sentence_transformers.models.Dense"),
        ("4_Normalize", "sentence_transformers.models.Normalize"),
    ]
    (path / "modules.json").write_text(
        json.dumps(
            [
                {"idx": i, "name": str(i), "path": p, "type": t}
                for i, (p, t) in enumerate(modules)
            ]
        )
    )
    for folder, n_in, n_out in (("2_Dense", HIDDEN, DENSE), ("3_Dense", DENSE, HIDDEN)):
        (path / folder).mkdir()
        (path / folder / "config.json").write_text(
            json.dumps(
                {
                    "in_features": n_in,
                    "out_features": n_out,
                    "bias": False,
                    "activation_function": "torch.nn.modules.linear.Identity",
                }
            )
        )
        save_file(
            {"linear.weight": torch.randn(n_out, n_in) * 0.1},
            path / folder / "model.safetensors",
        )
    return path


@pytest.fixture(scope="module")
def sequences():
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(3, VOCAB, (n,), generator=generator) for n in LENGTHS]


def make_vllm_config(path, dtype=torch.float32, **overrides):
    """Return the fields of the vLLM config that the model reads."""
    from vllm.config import PoolerConfig

    values = {
        "runner_type": "pooling",
        "tensor_parallel_size": 1,
        "enable_prefix_caching": False,
        "max_num_batched_tokens": 2048,
        **overrides,
    }
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(path),
            revision=None,
            dtype=dtype,
            head_dtype=torch.float32,
            runner_type=values["runner_type"],
            max_model_len=2048,
            pooler_config=PoolerConfig(seq_pooling_type="MEAN", tok_pooling_type="ALL"),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=values["tensor_parallel_size"]
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=values["enable_prefix_caching"], cache_dtype="auto"
        ),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=True,
            async_scheduling=False,
            max_num_batched_tokens=values["max_num_batched_tokens"],
        ),
    )


def build(path, dtype=torch.float32, **overrides):
    """Build and load the model in the order of the Neuron model runner."""
    from transformers import AutoConfig

    vllm_config = make_vllm_config(path, dtype, **overrides)
    with (
        mock.patch("vllm.config.vllm._current_vllm_config", vllm_config),
        torch.device("meta"),
    ):
        model = _model.EmbeddingGemmaForEmbedding.from_configs(
            AutoConfig.from_pretrained(path), None
        )
    model.load_weights(str(path), torch.device("cpu"), None)
    return model.to("cpu").eval()


def load_hf(path, dtype=torch.float32):
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        path, dtype=dtype, attn_implementation="eager"
    ).eval()


@torch.no_grad()
def hf_hidden(model, ids):
    ids = ids[None]
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    return out.last_hidden_state[0]


def pack(sequences, padding=0):
    ids = torch.cat(sequences + [torch.zeros(padding, dtype=torch.int64)])
    positions = [torch.arange(len(s)) for s in sequences]
    return ids, torch.cat(positions + [torch.zeros(padding, dtype=torch.int64)])


def test_window_matches_hf_attention(checkpoint):
    """The key ranges equal the keys that HF attends to, for both layer types.

    This reads the attention weights and not the HF mask helpers, because the
    meaning of ``sliding_window`` differs between transformers versions.
    """
    hf = load_hf(checkpoint)
    config = _config.EmbeddingGemmaConfig.from_configs(hf.config)
    assert config.window_radius == WINDOW // 2

    n = 24
    with torch.no_grad():
        attentions = hf(
            input_ids=torch.arange(3, 3 + n)[None],
            attention_mask=torch.ones(1, n, dtype=torch.long),
            output_attentions=True,
            use_cache=False,
        ).attentions
    key = torch.arange(n)[None, :]
    bounds = _model.attention_bounds(torch.arange(n), config.window_radius)
    assert set(config.layer_types) == set(bounds)
    for layer_type, weights in zip(config.layer_types, attentions, strict=True):
        lo, hi = bounds[layer_type]
        attended = (weights[0] > 0).any(dim=0)
        assert torch.equal((key >= lo) & (key < hi), attended), layer_type


def test_hidden_states_match_hf(checkpoint, sequences):
    """FP32: packed sequences with a padding tail equal separate HF runs."""
    model, hf = build(checkpoint), load_hf(checkpoint)
    ids, positions = pack(sequences, padding=11)
    actual = model(input_ids=ids, positions=positions)[: sum(LENGTHS)]
    for got, seq in zip(actual.split(LENGTHS), sequences, strict=True):
        torch.testing.assert_close(got, hf_hidden(hf, seq), rtol=1e-4, atol=1e-4)


def test_bf16_embeddings(checkpoint, sequences):
    """BF16: the backbone keeps the direction of the FP32 HF embedding."""
    model, hf = build(checkpoint, torch.bfloat16), load_hf(checkpoint)
    ids, positions = pack(sequences)
    actual = model(input_ids=ids, positions=positions)
    assert actual.dtype == torch.bfloat16
    for got, seq in zip(actual.split(LENGTHS), sequences, strict=True):
        cos = F.cosine_similarity(
            got.float().mean(0), hf_hidden(hf, seq).mean(0), dim=0
        )
        assert cos > 0.99


@pytest.mark.parametrize("dimensions", [None, 64])
def test_pooler(checkpoint, sequences, dimensions):
    """Mean, both Dense layers, truncation, then L2 norm; the weights are real."""
    from safetensors.torch import load_file
    from vllm.pooling_params import PoolingParams
    from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

    model, hf = build(checkpoint), load_hf(checkpoint)
    hidden = [hf_hidden(hf, s) for s in sequences]
    lengths = torch.tensor(LENGTHS)
    metadata = PoolingMetadata(
        prompt_lens=lengths,
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=[
            PoolingParams(task="embed", dimensions=dimensions, use_activation=True)
            for _ in LENGTHS
        ],
        pooling_states=[PoolingStates() for _ in LENGTHS],
    )
    metadata.build_pooling_cursor(lengths.numpy(), lengths, torch.device("cpu"))
    with torch.no_grad():
        actual = model.pooler(torch.cat(hidden), metadata)

    expected = torch.stack([h.mean(0) for h in hidden])
    for folder in ("2_Dense", "3_Dense"):
        weight = load_file(checkpoint / folder / "model.safetensors")["linear.weight"]
        expected = expected @ weight.T
    expected = F.normalize(expected[:, :dimensions], dim=-1)
    torch.testing.assert_close(torch.stack(list(actual)), expected)


def test_missing_projection_is_an_error(checkpoint, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(checkpoint, broken)
    (broken / "3_Dense" / "model.safetensors").unlink()
    with pytest.raises(RuntimeError, match="1 of the 2 Dense"):
        build(broken)


@pytest.mark.parametrize(
    "override, match",
    [
        ({"runner_type": "generate"}, "runner pooling"),
        ({"tensor_parallel_size": 2}, "tensor-parallel-size 1"),
        ({"enable_prefix_caching": True}, "prefix caching"),
        ({"max_num_batched_tokens": 512}, "chunked prefill"),
    ],
)
def test_unsupported_settings(checkpoint, override, match):
    with pytest.raises(ValueError, match=match):
        build(checkpoint, **override)
