# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A tiny Step3 checkpoint through ``load_weights`` and the full model. CPU only.

The checkpoint is a tiny random checkpoint in the Step3 layout (two
safetensors shards, an index, vision tensors next to the text tensors, and
the top-level ``config.json`` with the ``vision_config`` of the pinned
checkpoint). The model loads it through its production ``load_weights`` at
TP 1 and runs a padded prefill (the padding slots are -1) and eight greedy
decode steps over the paged cache. The logits must match the independent
reference of ``test/step3_reference.py``: within 1e-4 of the reference
magnitude with the same argmax in FP32, and three-way against the FP32 and
BF16 references in BF16.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step3/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron.accuracy.testing import assert_close_three_way


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_step3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step3_reference")

BLOCK_SIZE = 8
DECODE_STEPS = 8
# A vocabulary of 1021 ids gives each logit row enough values for the
# three-way statistics of the BF16 check.
VOCAB = 1021


@pytest.fixture(scope="module")
def single_rank_group(tmp_path_factory):
    """A one-rank gloo process group: the checkpoint loader uses its store."""
    import torch.distributed as dist

    if dist.is_initialized():
        yield
        return
    store = str(tmp_path_factory.mktemp("store") / "store")
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_step3"))
    text = _reference.tiny_text_config(vocab_size=VOCAB)
    weights = _reference.save_tiny_checkpoint(path, text)
    return path, text, weights


def _run_model(monkeypatch, path: str, text: dict, dtype: torch.dtype, prompt):
    """Load the checkpoint, prefill ``prompt``, decode greedily. Return logit rows."""
    model_module = _local_src.load("model")
    config_cls = _local_src.load("config").Step3Config
    _reference.patch_world(monkeypatch, model_module, 1, 0)
    _reference.patch_ep(monkeypatch, 1)

    config = config_cls.from_configs(f"{path}/config.json")
    config.torch_dtype = dtype
    with torch.device("meta"):
        model = model_module.Step3ForCausalLM(config)
    model.load_weights(path, torch.device("cpu"), None)
    for name, param in model.named_parameters():
        assert param.device.type == "cpu", name
        assert param.dtype == dtype, name

    num_layers = text["num_hidden_layers"]
    head_dim = text["head_dim"]
    model.bind_kv_cache(
        {
            f"layers.{i}.self_attn": [
                torch.zeros(5, 1, BLOCK_SIZE, head_dim, dtype=dtype),
                torch.zeros(5, 1, BLOCK_SIZE, head_dim, dtype=dtype),
            ]
            for i in range(num_layers)
        }
    )
    block_table = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)

    padded = 16
    input_ids = torch.tensor(prompt + [0] * (padded - len(prompt)))
    slot_mapping = torch.cat(
        [
            _reference.slots(block_table[0], range(len(prompt)), BLOCK_SIZE),
            torch.full((padded - len(prompt),), -1, dtype=torch.int32),
        ]
    )
    logits = model(
        input_ids,
        torch.arange(padded, dtype=torch.int32),
        attn_metadata=_reference.attn_metadata(
            num_layers, padded, slot_mapping, block_table, BLOCK_SIZE
        ),
        sampling_positions=torch.tensor([len(prompt) - 1]),
    )
    assert logits.shape == (1, text["vocab_size"])
    rows = [logits[0].float()]
    tokens = []
    position = len(prompt)
    for _ in range(DECODE_STEPS):
        token = int(rows[-1].argmax())
        tokens.append(token)
        logits = model(
            torch.tensor([token]),
            torch.tensor([position], dtype=torch.int32),
            attn_metadata=_reference.attn_metadata(
                num_layers,
                1,
                _reference.slots(block_table[0], [position], BLOCK_SIZE),
                block_table,
                BLOCK_SIZE,
            ),
            sampling_positions=torch.tensor([0]),
        )
        rows.append(logits[0].float())
        position += 1
    return rows, tokens


def _reference_rows(text, weights, dtype, prompt, tokens):
    cfg = _reference.Step3RefConfig.from_dict({"text_config": text})
    ref = _reference.Step3Reference(cfg, weights, dtype)
    logits = ref.forward(prompt + tokens, ref.new_cache())
    return [logits[len(prompt) - 1 + k] for k in range(len(tokens) + 1)]


def test_tiny_model_fp32_matches_reference(
    monkeypatch, single_rank_group, tiny_checkpoint
):
    path, text, weights = tiny_checkpoint
    prompt = torch.randint(
        0, text["vocab_size"], (12,), generator=torch.Generator().manual_seed(1)
    ).tolist()
    rows, tokens = _run_model(monkeypatch, path, text, torch.float32, prompt)
    expected = _reference_rows(text, weights, torch.float32, prompt, tokens)
    for step, (actual, ref_row) in enumerate(zip(rows, expected)):
        assert _reference.rel_err(actual, ref_row) < 1e-4, step
        assert int(actual.argmax()) == int(ref_row.argmax()), step


def test_tiny_model_bf16_matches_reference(
    monkeypatch, single_rank_group, tiny_checkpoint
):
    path, text, weights = tiny_checkpoint
    prompt = torch.randint(
        0, text["vocab_size"], (12,), generator=torch.Generator().manual_seed(2)
    ).tolist()
    rows, tokens = _run_model(monkeypatch, path, text, torch.bfloat16, prompt)
    fp32 = _reference_rows(text, weights, torch.float32, prompt, tokens)
    bf16 = _reference_rows(text, weights, torch.bfloat16, prompt, tokens)
    assert_close_three_way(fp32, bf16, rows, name="tiny/bf16")
