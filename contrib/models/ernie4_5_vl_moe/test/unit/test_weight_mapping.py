# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint layout of the pinned ERNIE 4.5 VL MoE checkpoint. CPU only.

These tests build the full-size text decoder of ``src/model.py`` on the meta
device (no memory, no weights) for each of the 4 ranks of the tested TP 4,
and check against the safetensors index of the pinned revision:

1. The 4 ranks together map every text weight of the index, each key of a
   mapping is in the index, and no rank maps a vision encoder or resampler
   weight. The LM head loads from the tied embedding.
2. The parameter bytes of one rank, which decide the LNC of the tested setup:
   they do not fit in the 12 GiB of a rank at LNC 1, and fit in the 24 GiB
   of a rank at LNC 2.

The tests read the index of the pinned revision from
``ERNIE4_5_VL_CHECKPOINT_DIR``, or download it (no weights) from the
HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_vl_moe/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")
_model = _local_src.load("model")

TP = 4
GIB = 1024**3


@pytest.fixture(scope="module")
def rank_models():
    """The meta-device text decoder of each TP 4 rank."""
    cfg = _local_src.load("config").Ernie4_5_VLMoeConfig.from_configs(
        _reference.read_config_json()
    )
    models = []
    for rank in range(TP):
        with _reference.mocked_tp_group(_model, rank, TP), torch.device("meta"):
            models.append(_model.Ernie4_5_VLMoeForCausalLM(cfg))
    return cfg, models


def test_mappings_cover_the_checkpoint_index(rank_models):
    """The 4 ranks map every text weight of the index and no vision weight."""
    _, models = rank_models
    weight_map = _reference.read_weight_map()
    vision = {k for k in weight_map if k.startswith(_reference.VISION_KEY_PREFIXES)}
    assert vision, "The index has no vision weights. Check the pinned revision."
    # tie_word_embeddings is set: the model loads the LM head from the
    # embedding, as the HF model ties it, and does not read lm_head.weight.
    assert "lm_head.weight" in weight_map
    text = set(weight_map) - vision - {"lm_head.weight"}

    mapped = set()
    for rank, model in enumerate(models):
        mappings = model.checkpoint_mappings()
        assert set(mappings) == {name for name, _ in model.named_parameters()}
        keys = set()
        for value in mappings.values():
            keys.update([value] if isinstance(value, str) else value)
        assert keys <= text, sorted(keys - text)[:4]
        moe = model.model.layers[1].mlp
        assert moe.text_experts.checkpoint_expert_ids() == list(
            range(16 * rank, 16 * rank + 16)
        )
        assert moe.vision_experts.checkpoint_expert_ids() == list(
            range(64 + 16 * rank, 64 + 16 * rank + 16)
        )
        mapped |= keys
    assert mapped == text


def test_rank_weight_bytes_need_lnc2(rank_models):
    """One TP 4 rank holds about 14 GiB of weights: LNC 2, not LNC 1.

    The embedding and the LM head shard the vocabulary over the TP group. In
    this process no TP group is initialized, so they are built full size, and
    the test counts a quarter of them.
    """
    cfg, models = rank_models
    model = models[0]
    vocab_sharded = ("model.embed_tokens.weight", "lm_head.weight")
    total = 0
    for name, param in model.named_parameters():
        size = param.numel() * param.element_size()
        if name in vocab_sharded:
            assert param.shape[0] == cfg.vocab_size, name
            size //= TP
        total += size
    gib = total / GIB
    print(f"TP {TP}: {gib:.2f} GiB of weights per rank")
    assert 12 < gib < 16
