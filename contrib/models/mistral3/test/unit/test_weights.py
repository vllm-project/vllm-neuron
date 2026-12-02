# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings and the checkpoint shard selection. CPU only.

These tests check:

1. The weight mappings of the 40-layer model name only tensors of the pinned
   checkpoint index, and map every text tensor of it. The tensors that stay
   unmapped are the vision tower and the projector.
2. ``hf_shard_dir`` gives the plugin's loader only the index shards: it skips
   ``consolidated.safetensors`` (the Mistral-format copy of the weights) with a
   temporary directory of links, keeps a directory without that file, and
   rejects a directory that lacks an index shard.

The index file of the pinned revision is downloaded from the HuggingFace Hub
(about 50 kB) unless ``MISTRAL3_CHECKPOINT_DIR`` is set.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mistral3/test/unit -v
"""

import importlib.util
import os
import pathlib
import sys

import pytest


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
_model = _local_src.load("model")
_checkpoint = _local_src.load("checkpoint")

NUM_LAYERS = _reference.PINNED_CONFIG["text_config"]["num_hidden_layers"]


def test_mappings_cover_the_pinned_text_tensors():
    """Every mapped key is in the index, and every text key is mapped."""
    index = _reference.weight_map()
    assert _reference.CONSOLIDATED_FILE not in set(index.values())

    mappings = _model.build_text_weight_mappings(NUM_LAYERS)
    mapped = set()
    for keys in mappings.values():
        mapped.update([keys] if isinstance(keys, str) else keys)

    missing = sorted(k for k in mapped if k not in index)
    assert not missing, f"Mapped keys are not in the checkpoint: {missing[:5]}"
    unmapped = sorted(k for k in index if k not in mapped)
    assert unmapped, "The checkpoint has no vision tensors."
    assert all(
        k.startswith((_reference.HF_VISION_PREFIX, _reference.HF_PROJECTOR_PREFIX))
        for k in unmapped
    ), [k for k in unmapped if not k.startswith(("vision_tower", "multi_modal"))]

    # 9 tensors per layer (q, k, v, o, 2 norms, gate, up, down), the embedding,
    # the final norm and the LM head.
    assert len(mapped) == 9 * NUM_LAYERS + 3
    assert mappings["lm_head.weight"] == _reference.HF_LM_HEAD_KEY
    assert mappings["language_model.layers.39.self_attn.qkv_proj_weight"] == [
        f"language_model.model.layers.39.self_attn.{p}_proj.weight"
        for p in ("q", "k", "v")
    ]


def _write(path: pathlib.Path, text: str = "x") -> None:
    path.write_text(text)


def _fake_checkpoint(root: pathlib.Path, with_consolidated: bool) -> pathlib.Path:
    """A directory with an index of 2 shards, and optionally consolidated."""
    import json

    root.mkdir()
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    index = {"weight_map": {"a": shards[0], "b": shards[1], "c": shards[1]}}
    _write(root / "model.safetensors.index.json", json.dumps(index))
    for name in shards:
        _write(root / name, name)
    if with_consolidated:
        _write(root / _reference.CONSOLIDATED_FILE, "second copy")
    return root


def test_shard_dir_skips_consolidated(tmp_path):
    """A directory with consolidated.safetensors gives a view of the index shards."""
    root = _fake_checkpoint(tmp_path / "ckpt", with_consolidated=True)
    with _checkpoint.hf_shard_dir(str(root)) as view:
        assert view != str(root)
        names = sorted(os.listdir(view))
        assert names == [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ]
        for name in names:
            assert os.path.islink(os.path.join(view, name))
            with open(os.path.join(view, name)) as f:
                assert f.read() == name
    # The view is removed after use; the checkpoint is not changed.
    assert not os.path.exists(view)
    assert (root / _reference.CONSOLIDATED_FILE).exists()


def test_shard_dir_keeps_a_plain_directory(tmp_path):
    """A directory with only the index shards is used as it is."""
    root = _fake_checkpoint(tmp_path / "ckpt", with_consolidated=False)
    with _checkpoint.hf_shard_dir(str(root)) as view:
        assert view == str(root)


def test_shard_dir_rejects_a_missing_shard(tmp_path):
    root = _fake_checkpoint(tmp_path / "ckpt", with_consolidated=True)
    (root / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="model-00002-of-00002"):
        with _checkpoint.hf_shard_dir(str(root)):
            pass


def test_shard_dir_requires_hf_format(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    _write(root / _reference.CONSOLIDATED_FILE)
    with pytest.raises(FileNotFoundError, match="HuggingFace format"):
        with _checkpoint.hf_shard_dir(str(root)):
            pass
