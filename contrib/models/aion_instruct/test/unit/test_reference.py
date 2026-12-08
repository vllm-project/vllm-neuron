# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checks of the CPU reference in ``test/aion_instruct_reference.py``. CPU only.

1. ``test_reference_is_qwen3_with_one_rope``: when every layer type has the
   same RoPE, the reference gives the logits of the transformers
   ``Qwen3ForCausalLM`` with the same weights.
2. ``test_reference_rope_by_layer_type``: each layer gets the cos and sin of
   its layer type: YaRN on the full layers, the default RoPE on the sliding
   layers.
3. ``test_reference_matches_checkpoint_code`` and
   ``test_golden_path_uses_checkpoint_code`` run only with
   ``AION_INSTRUCT_CHECKPOINT_PATH`` set to a local snapshot of the pinned
   revision. They load the checkpoint's own ``configuration_aion_instruct.py``
   and ``modeling_aion_instruct.py`` from the snapshot. The first compares
   the reference with the checkpoint's class on the tiny config. The second
   runs the golden path of the integration test (``init_hf_model`` and
   ``generate_reference_logits``) on a tiny checkpoint with the checkpoint's
   code, and compares it with the reference.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/aion_instruct/test/unit/test_reference.py -v
"""

import importlib.util
import json
import os
import pathlib
import shutil
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_aion_instruct_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("aion_instruct_test_utils")
tiny = _local_src.helper("aion_instruct_tiny")
reference = _local_src.helper("aion_instruct_reference")

PROMPT_LEN = 400
MAX_TOKENS = 4

needs_snapshot = pytest.mark.skipif(
    not os.environ.get(utils.CHECKPOINT_ENV),
    reason=f"{utils.CHECKPOINT_ENV} is not set (a local snapshot of the "
    "checkpoint gives its configuration and modeling code)",
)


def _prompt(length: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(2, tiny.VOCAB_SIZE, (1, length), generator=gen)


def test_reference_is_qwen3_with_one_rope():
    from transformers import Qwen3ForCausalLM

    config = tiny.tiny_config_dict()
    default = {"rope_type": "default", "rope_theta": 32000}
    config["rope_parameters"] = {
        "full_attention": dict(default),
        "sliding_attention": dict(default),
    }
    ours = reference.build_reference(config)
    tiny.random_weights(ours, seed=3)
    qwen3 = Qwen3ForCausalLM(reference.qwen3_config(config)).eval()
    qwen3.load_state_dict(ours.state_dict(), strict=True)
    ids = _prompt(PROMPT_LEN, 1)
    assert PROMPT_LEN > tiny.SLIDING_WINDOW
    with torch.no_grad():
        torch.testing.assert_close(
            ours(input_ids=ids).logits, qwen3(input_ids=ids).logits, rtol=0, atol=0
        )


def test_reference_rope_by_layer_type():
    config = tiny.tiny_config_dict()
    model = reference.build_reference(config)
    layer_types = [layer.layer_type for layer in model.model.layers]
    assert layer_types == tiny.LAYER_TYPES
    rope = model.model.rotary_emb.by_type
    assert rope["full_attention"].rope_type == "yarn"
    assert rope["sliding_attention"].rope_type == "default"

    seen = {}

    def capture(module, args, kwargs):
        seen[module.layer_type] = kwargs["position_embeddings"]

    hooks = [
        layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True)
        for layer in model.model.layers
    ]
    ids = _prompt(64, 2)
    with torch.no_grad():
        model(input_ids=ids)
    for hook in hooks:
        hook.remove()
    positions = torch.arange(64)[None]
    x = torch.zeros(1, 64, 128)
    for layer_type in ("full_attention", "sliding_attention"):
        cos, sin = rope[layer_type](x, positions)
        torch.testing.assert_close(seen[layer_type][0], cos, rtol=0, atol=0)
        torch.testing.assert_close(seen[layer_type][1], sin, rtol=0, atol=0)
    assert (seen["full_attention"][0] - seen["sliding_attention"][0]).abs().max() > 0.1


def _tiny_dir_with_checkpoint_code(model_dir: str) -> str:
    """Write a tiny checkpoint next to a copy of the checkpoint's code files."""
    tiny.write_tiny_checkpoint(model_dir, reference)
    snapshot = os.environ[utils.CHECKPOINT_ENV]
    for name in ("configuration_aion_instruct.py", "modeling_aion_instruct.py"):
        shutil.copy(os.path.join(snapshot, name), os.path.join(model_dir, name))
    with open(os.path.join(model_dir, "config.json")) as f:
        assert json.load(f)["auto_map"] == utils.PINNED_CONFIG["auto_map"]
    return model_dir


@needs_snapshot
def test_reference_matches_checkpoint_code(tmp_path):
    model_dir = _tiny_dir_with_checkpoint_code(str(tmp_path / "tiny"))
    config_class, model_class = utils.checkpoint_classes(model_dir)
    config = config_class.from_pretrained(model_dir)
    config._attn_implementation = "eager"
    theirs = model_class(config).eval()
    ours = reference.load_reference(model_dir, torch.float32)
    missing, unexpected = theirs.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    ids = _prompt(PROMPT_LEN, 3)
    with torch.no_grad():
        torch.testing.assert_close(
            ours(input_ids=ids).logits,
            theirs(input_ids=ids).logits,
            rtol=1e-5,
            atol=1e-5,
        )


@needs_snapshot
def test_golden_path_uses_checkpoint_code(tmp_path):
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
    )
    from vllm_neuron.accuracy.goldens.reference_model import init_hf_model

    model_dir = _tiny_dir_with_checkpoint_code(str(tmp_path / "tiny"))
    config_class, _ = utils.checkpoint_classes(model_dir)
    model = init_hf_model(
        model_dir, torch.float32, config=config_class.from_pretrained(model_dir)
    )
    assert type(model).__name__ == "AionInstructForCausalLM"
    assert type(model).__module__.endswith("modeling_aion_instruct")
    ids = _prompt(PROMPT_LEN, 4)
    logits = generate_reference_logits(model, ids, MAX_TOKENS)
    assert tuple(logits.shape) == (MAX_TOKENS, 1, tiny.VOCAB_SIZE)
    tokens = logits.argmax(dim=-1)[:, 0]
    ours = reference.load_reference(model_dir, torch.float32)
    with torch.no_grad():
        full = ours(input_ids=torch.cat([ids, tokens[None]], dim=1)).logits[0]
    expected = full[PROMPT_LEN - 1 : PROMPT_LEN - 1 + MAX_TOKENS]
    torch.testing.assert_close(logits[:, 0].float(), expected, rtol=1e-4, atol=1e-4)
