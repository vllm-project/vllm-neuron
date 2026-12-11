# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""InternLM2 checkpoint reader tests (CPU).

1. ``test_split_wqkv_matches_remote_layout``: ``split_wqkv`` gives the rows
   that the index rule of the remote ``modeling_internlm2.py`` selects for Q,
   K and V, for the internlm2-7b head layout and two other layouts.
2. ``test_split_wqkv_refuses``: a ``wqkv`` shape or head counts that do not
   match are refused.
3. ``test_reader_bin_and_safetensors``: ``InternLM2Checkpoint`` gives the same
   tensors and slices for a ``.bin`` and a ``.safetensors`` copy of a tiny
   checkpoint, and the ``.bin`` shards are memory-mapped.
4. ``test_weight_files`` and ``test_resolve_checkpoint_dir``: the weight files
   of a directory, and the Hub download of the engine's revision with the
   weights of one format.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/internlm2/test/unit/test_checkpoint.py -v
"""

import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module
from internlm2_test_utils import (
    TINY_OVERRIDES,
    make_tiny_checkpoint,
    random_internlm2_state,
    tiny_config_dict,
)


def _remote_rule_split(wqkv: torch.Tensor, heads: int, kv: int, d: int):
    """Split ``wqkv`` row by row, with the index rule of the remote code.

    Row ``r`` belongs to KV group ``h = r // ((groups + 2) * d)`` and to slot
    ``g = (r % ((groups + 2) * d)) // d`` of that group: slots ``0 .. groups-1``
    are query heads, slot ``groups`` is the key and slot ``groups + 1`` the
    value.
    """
    groups = heads // kv
    gs = groups + 2
    q_rows, k_rows, v_rows = [], [], []
    for r in range(wqkv.shape[0]):
        _, rem = divmod(r, gs * d)
        g, _ = divmod(rem, d)
        if g < groups:
            q_rows.append(r)
        elif g == groups:
            k_rows.append(r)
        else:
            v_rows.append(r)
    return wqkv[q_rows], wqkv[k_rows], wqkv[v_rows]


@pytest.mark.parametrize(
    "heads, kv, d, hidden",
    [(32, 8, 128, 64), (8, 2, 128, 32), (8, 8, 16, 16)],
    ids=["internlm2-7b", "tiny", "mha"],
)
def test_split_wqkv_matches_remote_layout(heads, kv, d, hidden):
    split_wqkv = src_module("checkpoint").split_wqkv
    rows = kv * (heads // kv + 2) * d
    wqkv = torch.randn(rows, hidden)
    q, k, v = split_wqkv(wqkv, heads, kv, d)
    q_ref, k_ref, v_ref = _remote_rule_split(wqkv, heads, kv, d)
    assert q.shape == (heads * d, hidden)
    assert k.shape == v.shape == (kv * d, hidden)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(k, k_ref, rtol=0, atol=0)
    torch.testing.assert_close(v, v_ref, rtol=0, atol=0)
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()


def test_split_wqkv_refuses():
    split_wqkv = src_module("checkpoint").split_wqkv
    with pytest.raises(ValueError, match="does not match"):
        split_wqkv(torch.zeros(100, 8), 32, 8, 128)
    with pytest.raises(ValueError, match="not a multiple"):
        split_wqkv(torch.zeros(100, 8), 32, 6, 128)


def test_reader_bin_and_safetensors(tmp_path):
    checkpoint_cls = src_module("checkpoint").InternLM2Checkpoint
    bin_dir = make_tiny_checkpoint(str(tmp_path / "bin"), fmt="bin")
    st_dir = make_tiny_checkpoint(str(tmp_path / "st"), fmt="safetensors")
    state = random_internlm2_state(tiny_config_dict())

    readers = {"bin": checkpoint_cls(bin_dir), "safetensors": checkpoint_cls(st_dir)}
    assert readers["bin"].files == [
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ]
    assert readers["safetensors"].files == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    heads = TINY_OVERRIDES["num_attention_heads"]
    kv = TINY_OVERRIDES["num_key_value_heads"]
    d = TINY_OVERRIDES["hidden_size"] // heads
    for fmt, reader in readers.items():
        assert reader.keys() == set(state), fmt
        for name, want in state.items():
            torch.testing.assert_close(reader.get_tensor(name), want, rtol=0, atol=0)
            sl = reader.get_slice(name)
            assert tuple(sl.get_shape()) == tuple(want.shape), (fmt, name)
            torch.testing.assert_close(sl[1:3], want[1:3], rtol=0, atol=0)
        name = "model.layers.1.attention.wqkv.weight"
        q, k, v = src_module("checkpoint").split_wqkv(state[name], heads, kv, d)
        got = reader.qkv_slices(name, heads, kv, d)
        for want, sl in zip((q, k, v), got):
            torch.testing.assert_close(sl[:, :], want, rtol=0, atol=0)
        with pytest.raises(KeyError, match="not in"):
            reader.get_slice("model.layers.9.attention.wo.weight")

    # The .bin shards are memory-mapped, not read into memory.
    tensor = readers["bin"].get_tensor("output.weight")
    assert not tensor.untyped_storage().resizable()


def test_weight_files(tmp_path):
    weight_files = src_module("checkpoint").weight_files
    for name in (
        "pytorch_model-00002-of-00002.bin",
        "pytorch_model-00001-of-00002.bin",
        "training_args.bin",
        "config.json",
    ):
        (tmp_path / name).write_bytes(b"")
    assert weight_files(str(tmp_path)) == [
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ]
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert weight_files(str(tmp_path)) == ["model.safetensors"]

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="pytorch_model"):
        weight_files(str(empty))


@pytest.mark.parametrize(
    "repo_files, pattern",
    [
        (["config.json", "pytorch_model-00001-of-00002.bin"], "pytorch_model*.bin"),
        (["config.json", "model.safetensors", "pytorch_model.bin"], "*.safetensors"),
    ],
)
def test_resolve_checkpoint_dir(monkeypatch, tmp_path, repo_files, pattern):
    """A Hub id downloads the engine's revision and the weights of one format."""
    import huggingface_hub
    import vllm.config

    resolve = src_module("checkpoint").resolve_checkpoint_dir
    # A local directory is used as it is.
    assert resolve(str(tmp_path), None) == str(tmp_path)

    calls = {}

    def fake_list_repo_files(repo_id, revision=None):
        calls["list"] = (repo_id, revision)
        return repo_files

    def fake_snapshot_download(
        repo_id, revision=None, cache_dir=None, allow_patterns=None
    ):
        calls["download"] = (repo_id, revision, cache_dir, allow_patterns)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", fake_list_repo_files)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    engine = SimpleNamespace(model_config=SimpleNamespace(revision="a" * 40))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)

    out = resolve("org/model", "/cache")
    assert out == str(tmp_path)
    assert calls["list"] == ("org/model", "a" * 40)
    assert calls["download"] == ("org/model", "a" * 40, "/cache", ["*.json", pattern])

    # An explicit revision wins over the engine's.
    resolve("org/model", None, revision="b" * 40)
    assert calls["download"][1] == "b" * 40
    assert os.path.isdir(out)
