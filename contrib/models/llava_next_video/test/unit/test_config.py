# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the LLaVA-NeXT-Video contrib model. CPU only.

1. ``test_pinned_config_maps``: the ``config.json`` of the pinned revision
   maps to the text and vision configs, from a dict, a path and a
   ``PretrainedConfig``.
2. ``test_transformers5_rope_layout``: the same RoPE values from the
   ``rope_parameters`` form that transformers 5 writes.
3. ``test_factory_accepts_tested_setup``: the setup of the integration test
   passes the factory checks.
4. ``test_factory_rejects_unsupported_config``: each configuration that the
   code does not implement raises a ``ValueError``.
5. ``test_tp_head_layout``: the TP degrees that split the heads, the
   intermediate size and the vocabulary pass, and the others raise.
6. ``test_engine_config_checks``: a chunked or segmented prefill, an FP8 KV
   cache and a speculative config raise.
7. ``test_linear_rope_matches_hf``: the RoPE tables of the text decoder match
   the ``transformers`` linear RoPE of the checkpoint config.
8. ``test_encoder_run_layout``: the bucket choice and the cache rows of one
   encoder run.

The tests read ``config.json`` of the pinned revision from
``LLAVA_NEXT_VIDEO_CHECKPOINT_DIR`` when it is set, and from the HuggingFace
Hub otherwise (the config files only, no weights).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next_video/test/unit -v
"""

import copy
import importlib.util
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_llava_next_video_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_video_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")

#: The encoder config of the integration test.
TESTED_TP = 16
TESTED_ENCODER = {
    "num_encoder_input_buckets": [2304],
    "encoder_attention_block_size": 576,
    "tp_size": TESTED_TP,
}


@pytest.fixture(scope="module")
def pinned_config() -> dict:
    return _reference.read_config()


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    fields = dict(TESTED_ENCODER)
    fields.update(overrides)
    return EncoderNeuronConfig(**fields)


def test_pinned_config_maps(pinned_config):
    """The pinned config.json maps to the text and vision configs."""
    from transformers import AutoConfig

    path = os.path.join(_reference.config_dir(), "config.json")
    configs = [
        _config.LlavaNextVideoConfig.from_configs(pinned_config),
        _config.LlavaNextVideoConfig.from_configs(path),
        _config.LlavaNextVideoConfig.from_configs(
            AutoConfig.from_pretrained(_reference.config_dir())
        ),
    ]
    for cfg in configs:
        text, vision = cfg.text_config, cfg.vision_config
        assert (
            text.vocab_size,
            text.hidden_size,
            text.intermediate_size,
            text.num_hidden_layers,
            text.num_attention_heads,
            text.num_key_value_heads,
            text.head_dim,
            text.max_position_embeddings,
        ) == (32064, 4096, 11008, 32, 32, 32, 128, 4096)
        assert text.rms_norm_eps == 1e-5
        assert text.rope_parameters == {
            "rope_type": "linear",
            "factor": 2.5,
            "rope_theta": 10000.0,
        }
        assert text.torch_dtype == torch.bfloat16
        assert not text.tie_word_embeddings and not cfg.tie_word_embeddings
        assert (
            vision.hidden_size,
            vision.intermediate_size,
            vision.num_hidden_layers,
            vision.num_attention_heads,
            vision.image_size,
            vision.patch_size,
            vision.hidden_act,
        ) == (1024, 4096, 24, 16, 336, 14, "quick_gelu")
        assert vision.layer_norm_eps == 1e-5
        # Feature layer -2: layers 0 to 22 of 24 run.
        assert vision.num_encoder_layers_used == 23
        assert (vision.num_patches, vision.patch_dim, vision.tokens_per_frame) == (
            576,
            588,
            144,
        )
        assert vision.text_hidden_size == 4096
        assert (cfg.video_token_id, cfg.image_token_id) == (32000, 32001)
    assert configs[0] == configs[1]


def test_transformers5_rope_layout(pinned_config):
    """The rope_parameters form gives the same RoPE values as rope_scaling."""
    text = copy.deepcopy(pinned_config["text_config"])
    text.pop("rope_scaling")
    text["rope_parameters"] = {
        "rope_type": "linear",
        "factor": 2.5,
        "rope_theta": 10000.0,
    }
    assert _config.text_rope_parameters(text) == {
        "factor": 2.5,
        "rope_type": "linear",
        "rope_theta": 10000.0,
    }
    # No scaling: the default RoPE with the Llama default theta.
    assert _config.text_rope_parameters({}) == {
        "rope_type": "default",
        "rope_theta": 10000.0,
    }


def test_factory_accepts_tested_setup(pinned_config):
    """The integration test setup passes the checks."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    _factory.validate_config(
        pinned_config, NeuronConfig(), _encoder_config(), tp_degree=TESTED_TP
    )


def _with(config: dict, path: tuple[str, ...], value) -> dict:
    out = copy.deepcopy(config)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


def test_factory_rejects_unsupported_config(pinned_config):
    """Every configuration that the code does not implement raises."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    cases = [
        (pinned_config, NeuronConfig(quantization="fp8"), {}, "Quantization 'fp8'"),
        (
            _with(pinned_config, ("quantization_config",), {"quant_method": "awq"}),
            None,
            {},
            "quantization_config",
        ),
        (_with(pinned_config, ("torch_dtype",), "float16"), None, {}, "dtype"),
        (_with(pinned_config, ("tie_word_embeddings",), True), None, {}, "tie_word"),
        (
            _with(pinned_config, ("text_config", "hidden_act"), "gelu"),
            None,
            {},
            "hidden_act",
        ),
        (
            _with(pinned_config, ("text_config", "attention_bias"), True),
            None,
            {},
            "bias",
        ),
        (
            _with(
                pinned_config,
                ("text_config", "rope_scaling"),
                {"type": "dynamic", "factor": 2.0},
            ),
            None,
            {},
            "rope_type 'dynamic'",
        ),
        (
            _with(pinned_config, ("vision_feature_select_strategy",), "full"),
            None,
            {},
            "vision_feature_select_strategy",
        ),
        (
            _with(pinned_config, ("spatial_pool_mode",), "max"),
            None,
            {},
            "spatial_pool_mode",
        ),
        (
            _with(pinned_config, ("vision_feature_layer",), [-2, -1]),
            None,
            {},
            "list of vision feature layers",
        ),
        (
            _with(pinned_config, ("projector_hidden_act",), "silu"),
            None,
            {},
            "activation pair",
        ),
        (pinned_config, None, None, "needs encoder_neuron_config"),
        (
            pinned_config,
            None,
            {"num_encoder_input_buckets": None},
            "needs encoder_neuron_config",
        ),
        (pinned_config, None, {"mm_encoder_only": True}, "one engine"),
        (
            pinned_config,
            None,
            {"encoder_attention_block_size": 1024, "num_encoder_input_buckets": [2048]},
            "patch count of one frame",
        ),
        (
            pinned_config,
            None,
            {"num_encoder_input_buckets": [2000]},
            "not a multiple of the 576 patches",
        ),
        (pinned_config, None, {"tp_size": 8, "dp_size": 2}, "Encoder data parallelism"),
    ]
    for hf_config, neuron_config, encoder, expected in cases:
        encoder_config = None if encoder is None else _encoder_config(**encoder)
        with pytest.raises(ValueError, match=expected):
            _factory.validate_config(
                hf_config, neuron_config, encoder_config, tp_degree=TESTED_TP
            )


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16, 32])
def test_tp_head_layout_accepts(pinned_config, tp):
    """TP degrees that split the 32 heads, 11008 and 32064 pass."""
    _factory.validate_config(
        pinned_config, None, _encoder_config(tp_size=tp), tp_degree=tp
    )


@pytest.mark.parametrize("tp", [3, 6, 64])
def test_tp_head_layout_rejects(pinned_config, tp):
    """TP degrees that do not split the heads raise."""
    with pytest.raises(ValueError, match="does not divide by the TP degree"):
        _factory.validate_config(pinned_config, None, _encoder_config(), tp_degree=tp)


def test_engine_config_checks():
    """A chunked or segmented prefill, an FP8 KV cache and a draft model raise."""
    _factory.check_prefill_chunking(4096, 4096, False)
    _factory.check_prefill_chunking(8192, 4096, False)
    with pytest.raises(ValueError, match="prefills a prompt in one step"):
        _factory.check_prefill_chunking(1024, 4096, False)
    with pytest.raises(ValueError, match="segmented prefill on"):
        _factory.check_prefill_chunking(4096, 4096, True)

    def engine(
        cache_dtype="auto", batched=4096, model_len=4096, neuron=None, spec=None
    ):
        return SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            speculative_config=spec,
            model_config=SimpleNamespace(max_model_len=model_len),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=batched),
            additional_config={"neuron_config": neuron or {}},
        )

    _factory.check_engine_config(None)
    _factory.check_engine_config(engine())
    with pytest.raises(ValueError, match="KV cache in bfloat16"):
        _factory.check_engine_config(engine(cache_dtype="fp8_e4m3"))
    with pytest.raises(ValueError, match="Speculative decoding"):
        _factory.check_engine_config(engine(spec=object()))
    with pytest.raises(ValueError, match="one step"):
        _factory.check_engine_config(engine(batched=1024))
    with pytest.raises(ValueError, match="segmented prefill on"):
        _factory.check_engine_config(engine(neuron={"kv_segment_size_buckets": [1024]}))


def test_linear_rope_matches_hf(pinned_config):
    """The RoPE tables of the text decoder match the transformers linear RoPE."""
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    text_model = _local_src.load("text_model")
    cfg = _config.LlavaNextVideoConfig.from_configs(pinned_config).text_config
    rope = text_model.LlavaNextVideoRotaryEmbedding(cfg)

    hf_text = AutoConfig.from_pretrained(_reference.config_dir()).text_config
    hf_inv_freq, scale = ROPE_INIT_FUNCTIONS["linear"](hf_text, "cpu")
    assert scale == 1.0
    ours = rope.compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(ours, hf_inv_freq.float(), rtol=1e-6, atol=0)
    # Linear scaling divides the default frequencies by the factor 2.5.
    default = 1.0 / (10000.0 ** (torch.arange(0, 128, 2).float() / 128))
    torch.testing.assert_close(ours, default / 2.5, rtol=1e-6, atol=0)

    positions = torch.tensor([0, 1, 17, 1000, 4095])
    cos, sin = rope(positions, torch.device("cpu"), torch.float32)
    freqs = positions[:, None].float() * hf_inv_freq[None, :].float()
    emb = torch.cat([freqs, freqs], dim=-1)
    torch.testing.assert_close(cos, emb.cos(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, emb.sin(), rtol=1e-5, atol=1e-5)


def test_encoder_run_layout():
    """The bucket choice and the cache rows of one encoder run."""
    assert _model.select_frame_bucket(4, [2304], 576) == (2304, 4)
    assert _model.select_frame_bucket(1, [576, 2304], 576) == (576, 1)
    assert _model.select_frame_bucket(3, [576, 2304], 576) == (2304, 4)
    with pytest.raises(ValueError, match="do not fit"):
        _model.select_frame_bucket(5, [2304], 576)

    # Two frames of 3 rows in blocks of 4 rows (blocks 5 and 2), and one pad
    # frame that writes to the scratch block 9.
    rows = _model.chunk_write_indices([5, 2], 0, 6, 3, 4, 9)
    assert rows.tolist() == [20, 21, 22, 23, 8, 9, 36, 37, 38]
    # The second run of the same video starts at its row 6.
    rows = _model.chunk_write_indices([5, 2, 7], 6, 3, 0, 4, 9)
    assert rows.tolist() == [10, 11, 28]
