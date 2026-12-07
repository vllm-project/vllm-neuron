# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tests of the HF reference loader of the integration test (CPU only).

``Step3p5Reference`` (``test/helpers/reference.py``) is the ``model_loader``
that the integration test gives ``get_cached_reference_goldens``. On the tiny
checkpoint of ``test/helpers/tiny.py`` these tests check that:

* the loader fills every tensor of ``Step3p7TextModel`` from the checkpoint,
  reads no MTP tensor, keeps the router in fp32 and the rest in the target
  dtype;
* the three-way golden generation of the plugin runs with the loader, and its
  KV-cache decode (prompts longer than the sliding window) gives the logits of
  a full forward over the same tokens.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/step_3_5_flash/test/unit/test_reference.py -v
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step_3_5_flash_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

tiny = _local_src.load_helper("tiny")
reference = _local_src.load_helper("reference")

VOCAB = tiny.TINY_CONFIG["vocab_size"]
OUTPUT_LENGTH = 6


class _IdTokenizer:
    """A tokenizer for the tiny vocabulary: a prompt is a space-separated id list."""

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
        del return_tensors, padding, truncation
        ids = [[int(t) for t in text.split()] for text in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    return tiny.write_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_reference")))


def test_loader_fills_every_tensor(tiny_dir):
    cfg = tiny.TINY_CONFIG
    model = reference.Step3p5Reference()(tiny_dir, torch.bfloat16)
    state = model.model.state_dict()
    assert not [n for n, t in state.items() if t.is_meta]
    layers = cfg["num_hidden_layers"]
    assert len(model.model.layers) == layers
    for name, tensor in state.items():
        if name.endswith((".mlp.gate.weight", ".e_score_correction_bias")):
            assert tensor.dtype == torch.float32, name
        elif "inv_freq" not in name:
            assert tensor.dtype == torch.bfloat16, name
    # The routed gate and up weights join on dim 1.
    raw = tiny.tiny_state_dict()
    gate_up = state["layers.2.mlp.experts.gate_up_proj"]
    want = torch.cat(
        [
            raw["model.layers.2.moe.gate_proj.weight"],
            raw["model.layers.2.moe.up_proj.weight"],
        ],
        dim=1,
    )
    assert torch.equal(gate_up, want)
    assert torch.equal(
        state["layers.2.mlp.gate.e_score_correction_bias"],
        raw["model.layers.2.moe.router_bias"],
    )
    assert torch.equal(model.lm_head, raw["lm_head.weight"])
    assert reference.hf_key_for(f"model.layers.{layers}.eh_proj.weight", layers) is None


def test_three_way_goldens_run_with_the_loader(tiny_dir):
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_three_way_reference_logits,
    )

    window = tiny.TINY_CONFIG["sliding_window"]
    gen = torch.Generator().manual_seed(11)
    prompts = [
        " ".join(str(i) for i in torch.randint(3, VOCAB, (n,), generator=gen).tolist())
        for n in (window + 9, 5)
    ]
    goldens = generate_three_way_reference_logits(
        tiny_dir,
        torch.bfloat16,
        OUTPUT_LENGTH,
        prompts,
        _IdTokenizer(),
        model_loader=reference.Step3p5Reference(),
    )
    model = reference.Step3p5Reference()(tiny_dir, torch.float32)
    for ids, fp32, bf16 in zip(
        goldens["input_ids"], goldens["fp32_logits"], goldens["dtype_logits"]
    ):
        assert fp32.shape == bf16.shape == (OUTPUT_LENGTH, 1, VOCAB)
        tokens = fp32.argmax(dim=-1)[:, 0].tolist()
        full = torch.tensor([ids[0] + tokens[:-1]], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids=full, use_cache=False).logits[0]
        want = logits[len(ids[0]) - 1 :]
        torch.testing.assert_close(fp32[:, 0], want, rtol=1e-4, atol=1e-4)
        # The bf16 pass follows the fp32 tokens and stays close to them.
        assert (bf16 - fp32).abs().max() < 0.1 * fp32.abs().max()
