# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Granite Speech Plus loading tests (CPU).

These tests check the loading path of ``ibm-granite/granite-speech-4.1-2b-plus``
at the TP size of the integration test (TP 16) without the checkpoint weights:

1. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each text decoder tensor of the checkpoint index
   exactly one time, with the expected shape (read from the safetensors
   headers). The tied ``lm_head`` reads the embedding. The tensors that no
   parameter loads are the audio encoder and the projector.
2. ``test_tp16_weight_loader_shards``: the loaders give the expected TP 16
   shard of each weight, on a small random checkpoint with the tensor names
   and the head layout (16 Q heads, 4 KV heads) of the real one. Each KV head
   is on 4 ranks.
3. ``test_kv_write_pad_slot``: a padding slot (-1) of the KV write goes to the
   null block and leaves the last block alone.
4. ``test_resolve_checkpoint_dir``: a local checkpoint directory is used as
   is.
5. ``test_checkpoint_is_pinned_revision`` and
   ``test_integration_prompt_lengths``: the READMEs pin the revision of the
   tests, and the two prompts of the integration test have the token counts
   that the READMEs state.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/granite_speech_plus/test/unit/test_loading.py -v
"""

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from _local_src import src_module
from granite_speech_plus_test_utils import (
    CHECKPOINT_ENV,
    HF_REVISION,
    INDEX_FILE,
    MODEL_ID,
    TENSOR_PARALLEL_SIZE,
    config_dir,
    read_json,
)

# A rank in the second half of the TP group. Its shards start at a non-zero
# offset, so a wrong offset gives a wrong shard.
SHARD_RANK = 11

_FOLDER = Path(__file__).resolve().parents[2]


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int) -> None:
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


@pytest.fixture(scope="module")
def checkpoint_dir() -> str:
    return config_dir()


def _checkpoint_tensor_shapes(checkpoint_dir: str) -> dict[str, tuple[int, ...]]:
    """Return ``{tensor name: shape}`` of the indexed shards, from their headers."""
    files = sorted(set(read_json(checkpoint_dir, INDEX_FILE)["weight_map"].values()))
    if os.environ.get(CHECKPOINT_ENV) and all(
        os.path.exists(os.path.join(checkpoint_dir, f)) for f in files
    ):
        from safetensors import safe_open

        shapes = {}
        for file_name in files:
            with safe_open(os.path.join(checkpoint_dir, file_name), "pt") as f:
                for name in f.keys():
                    shapes[name] = tuple(f.get_slice(name).get_shape())
        return shapes

    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    return {
        name: tuple(info.shape)
        for file_metadata in metadata.files_metadata.values()
        for name, info in file_metadata.tensors.items()
    }


# =============================================================================
# 1. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, checkpoint_dir):
    """Each parameter maps to a checkpoint tensor, and each text tensor is used."""
    config_mod = src_module("config")
    model_mod = src_module("model")
    config = config_mod.GraniteSpeechPlusTextConfig.from_configs(checkpoint_dir, None)

    _patch_tp_group(monkeypatch, TENSOR_PARALLEL_SIZE, 0)
    with torch.device("meta"):
        model = model_mod.GraniteSpeechPlusTextForCausalLM(config)
    mappings = model_mod.GraniteSpeechPlusTextForCausalLM.build_weight_mappings(
        config.num_hidden_layers, config.tie_word_embeddings
    )
    param_names = {name for name, _ in model.named_parameters()}
    assert param_names == set(mappings), (
        f"Parameters without a mapping: {sorted(param_names - set(mappings))}. "
        f"Mappings without a parameter: {sorted(set(mappings) - param_names)}."
    )

    referenced: list[str] = []
    for name, keys in mappings.items():
        if name == "lm_head.weight":
            # The tied head reads the embedding.
            assert keys == mappings["language_model.embed_tokens.weight"]
            continue
        referenced.extend(keys if isinstance(keys, list) else [keys])
    assert len(set(referenced)) == len(referenced)

    weight_map = read_json(checkpoint_dir, INDEX_FILE)["weight_map"]
    assert "language_model.lm_head.weight" not in weight_map
    missing = sorted(set(referenced) - set(weight_map))
    assert not missing, f"Mapped keys that the checkpoint does not have: {missing}"
    unused = sorted(set(weight_map) - set(referenced))
    assert unused, "The checkpoint has audio tensors that the model does not load."
    assert all(name.startswith(("encoder.", "projector.")) for name in unused), [
        n for n in unused if not n.startswith(("encoder.", "projector."))
    ]

    H = config.hidden_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    inter = config.intermediate_size
    expected = {
        "language_model.model.embed_tokens.weight": (config.vocab_size, H),
        "language_model.model.norm.weight": (H,),
    }
    for i in range(config.num_hidden_layers):
        p = f"language_model.model.layers.{i}"
        expected[f"{p}.self_attn.q_proj.weight"] = (q_dim, H)
        expected[f"{p}.self_attn.k_proj.weight"] = (kv_dim, H)
        expected[f"{p}.self_attn.v_proj.weight"] = (kv_dim, H)
        expected[f"{p}.self_attn.o_proj.weight"] = (H, q_dim)
        expected[f"{p}.mlp.gate_proj.weight"] = (inter, H)
        expected[f"{p}.mlp.up_proj.weight"] = (inter, H)
        expected[f"{p}.mlp.down_proj.weight"] = (H, inter)
        expected[f"{p}.input_layernorm.weight"] = (H,)
        expected[f"{p}.post_attention_layernorm.weight"] = (H,)
    assert set(expected) == set(referenced)
    shapes = _checkpoint_tensor_shapes(checkpoint_dir)
    assert {name: shapes[name] for name in expected} == expected


# =============================================================================
# 2. TP 16 weight shards
# =============================================================================


def _small_config():
    """A small Granite text geometry with the real head layout (16 Q, 4 KV heads)."""
    TextConfig = src_module("config").GraniteSpeechPlusTextConfig
    return TextConfig(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=16,
    )


def test_tp16_weight_loader_shards(monkeypatch, tmp_path):
    """The TP 16 loaders give the same shards as an independent slice."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    model_mod = src_module("model")
    config = _small_config()
    H, inter, head_dim = config.hidden_size, config.intermediate_size, config.head_dim
    q_dim = config.num_attention_heads * head_dim
    kv_dim = config.num_key_value_heads * head_dim

    torch.manual_seed(42)
    prefix = "language_model.model.layers.0."
    raw = {
        f"{prefix}self_attn.q_proj.weight": torch.randn(q_dim, H),
        f"{prefix}self_attn.k_proj.weight": torch.randn(kv_dim, H),
        f"{prefix}self_attn.v_proj.weight": torch.randn(kv_dim, H),
        f"{prefix}self_attn.o_proj.weight": torch.randn(H, q_dim),
        f"{prefix}mlp.gate_proj.weight": torch.randn(inter, H),
        f"{prefix}mlp.up_proj.weight": torch.randn(inter, H),
        f"{prefix}mlp.down_proj.weight": torch.randn(H, inter),
        f"{prefix}input_layernorm.weight": torch.randn(H),
        f"{prefix}post_attention_layernorm.weight": torch.randn(H),
    }
    save_file(raw, str(tmp_path / "model.safetensors"))

    _patch_tp_group(monkeypatch, TENSOR_PARALLEL_SIZE, SHARD_RANK)
    layer = model_mod.GraniteSpeechPlusTextDecoderLayer(config, layer_idx=0)
    our_prefix = "language_model.layers.0."
    mappings = {
        name[len(our_prefix) :]: keys
        for name, keys in model_mod.GraniteSpeechPlusTextForCausalLM.build_weight_mappings(
            1, True
        ).items()
        if name.startswith(our_prefix)
    }
    shards = (
        SafetensorsCheckpoint(str(tmp_path), None)
        .load_sharded(
            SHARD_RANK, TENSOR_PARALLEL_SIZE, layer, mappings, torch.device("cpu")
        )
        .state_dict
    )
    params = dict(layer.named_parameters())
    assert set(shards) == set(params)

    # Independent slices. HF stores [out_features, in_features]; the model
    # stores [in_features, out_features]. 1 Q head per rank; KV head
    # rank // 4, because each of the 4 KV heads is on 4 ranks.
    q_rows = slice(SHARD_RANK * head_dim, (SHARD_RANK + 1) * head_dim)
    kv_head = SHARD_RANK // (TENSOR_PARALLEL_SIZE // config.num_key_value_heads)
    kv_rows = slice(kv_head * head_dim, (kv_head + 1) * head_dim)
    inter_rows = slice(
        SHARD_RANK * inter // TENSOR_PARALLEL_SIZE,
        (SHARD_RANK + 1) * inter // TENSOR_PARALLEL_SIZE,
    )
    expected = {
        "self_attn.qkv_proj_weight": torch.cat(
            [
                raw[f"{prefix}self_attn.q_proj.weight"][q_rows].T,
                raw[f"{prefix}self_attn.k_proj.weight"][kv_rows].T,
                raw[f"{prefix}self_attn.v_proj.weight"][kv_rows].T,
            ],
            dim=1,
        ),
        "self_attn.o_proj_weight": raw[f"{prefix}self_attn.o_proj.weight"][:, q_rows].T,
        "self_attn.input_layernorm.weight": raw[f"{prefix}input_layernorm.weight"],
        "mlp.post_attention_layernorm.weight": raw[
            f"{prefix}post_attention_layernorm.weight"
        ],
        "mlp.gate_proj_weight": raw[f"{prefix}mlp.gate_proj.weight"][inter_rows].T,
        "mlp.up_proj_weight": raw[f"{prefix}mlp.up_proj.weight"][inter_rows].T,
        "mlp.down_proj_weight": raw[f"{prefix}mlp.down_proj.weight"][:, inter_rows].T,
    }
    assert set(expected) == set(params)
    for name, ref in expected.items():
        got = shards[name]
        assert got.shape == params[name].shape, (
            f"{name}: shard shape {tuple(got.shape)}, parameter shape "
            f"{tuple(params[name].shape)}"
        )
        assert torch.equal(got.float(), ref.float()), f"{name} shard is wrong"


# =============================================================================
# 3. KV write with a padding slot
# =============================================================================


def test_kv_write_pad_slot(monkeypatch):
    """A padding slot (-1) writes to the null block, not to the last block.

    ``-1 // block_size`` is -1, and torch indexing wraps -1 to the last block.
    The write goes through ``paged_slot_indices``, which sends a padding slot
    to block 0, the null block that no sequence owns.
    """
    model_mod = src_module("model")
    config = _small_config()
    # TP 2 gives 2 KV heads per rank, so the write covers the head index too.
    _patch_tp_group(monkeypatch, 2, 0)
    attn = model_mod.GraniteSpeechPlusTextAttention(config, layer_idx=0)

    num_blocks, block_size = 4, 4
    nkh, head_dim = attn.num_key_value_heads_per_rank, attn.head_dim
    assert nkh == 2
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, head_dim)
    attn.v_cache = torch.zeros(num_blocks, nkh, block_size, head_dim)

    torch.manual_seed(42)
    # Rows are head-major: the 4 tokens of head 0, then the 4 tokens of head 1.
    k = torch.randn(nkh, 4, head_dim)
    v = torch.randn(nkh, 4, head_dim)
    # Tokens 0 and 1 go to block 1, token 2 is padding, and token 3 goes to
    # the last slot of the last block, where a wrapped -1 would also land.
    slot_mapping = torch.tensor([4, 5, -1, 15])
    attn._write_kv(
        k.reshape(-1, head_dim),
        v.reshape(-1, head_dim),
        slot_mapping,
        block_size,
        torch.device("cpu"),
    )

    for cache, ref in ((attn.k_cache, k), (attn.v_cache, v)):
        assert torch.equal(cache[1, :, 0], ref[:, 0])
        assert torch.equal(cache[1, :, 1], ref[:, 1])
        assert torch.equal(cache[3, :, 3], ref[:, 3])
        # The padding token went to the null block.
        assert torch.equal(cache[0, :, 0], ref[:, 2])
        # Nothing else changed.
        assert not cache[2].any()
        assert not cache[3, :, :3].any()
        assert not cache[1, :, 2:].any()
        assert not cache[0, :, 1:].any()


# =============================================================================
# 4. Checkpoint directory of the configured revision
# =============================================================================


def test_resolve_checkpoint_dir(tmp_path):
    """A local directory is used as is; outside an engine a Hub id is too."""
    resolve = src_module("model").resolve_checkpoint_dir
    assert resolve(str(tmp_path)) == str(tmp_path)
    # No vLLM config is set outside an engine, so there is no revision.
    assert resolve(MODEL_ID) == MODEL_ID


# =============================================================================
# 5. Pinned revision and the prompts of the integration test
# =============================================================================


def _integration_test_module():
    """Load ``test/integration/test_model.py`` under a name unique to this model."""
    name = "contrib_granite_speech_plus_integration_test_model"
    if name not in sys.modules:
        path = _FOLDER / "test" / "integration" / "test_model.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_checkpoint_is_pinned_revision():
    """The READMEs pin the 40-character revision that the tests load."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    for readme_path in (_FOLDER / "README.md", _FOLDER / "src" / "README.md"):
        readme = readme_path.read_text()
        # The README also names the later main revision that the config
        # rejects, as a short 8-character prefix.
        revisions = set(re.findall(r"\b[0-9a-f]{40}\b", readme))
        assert revisions == {HF_REVISION}, readme_path
    readme = (_FOLDER / "README.md").read_text()
    # The serve command, the offline example and the checkpoint list.
    assert readme.count(HF_REVISION) >= 3


def test_integration_prompt_lengths(checkpoint_dir):
    """The integration prompts have the token counts that the READMEs state."""
    from transformers import AutoTokenizer

    test_model = _integration_test_module()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    counts = [
        len(tokenizer([prompt], padding=True, truncation=True)["input_ids"][0])
        for prompt in test_model.PROMPTS
    ]
    # README.md and src/README.md give these counts (the tokenizer adds no BOS
    # token), and the longest validated sequence (11 + 16 = 27 tokens).
    assert counts == [6, 11]
    assert max(counts) + test_model.OUTPUT_LENGTH == 27
    assert test_model.OUTPUT_LENGTH == 16
    assert test_model.MAX_MODEL_LEN == 2048
    assert test_model.TENSOR_PARALLEL_SIZE == TENSOR_PARALLEL_SIZE
    assert test_model.REVISION == HF_REVISION
    # The tokenizer counts one token fewer than the model vocabulary, so the
    # test requests the logprobs of every model id.
    assert tokenizer.vocab_size == 100352
    assert test_model.VOCAB_SIZE == 100353
