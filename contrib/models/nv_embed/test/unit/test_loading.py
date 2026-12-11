# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NV-Embed-v2: registration, config and checkpoint tests.

Run in CPU mode. The tests read the configs, the remote config code, the
tokenizer, the weight index and the safetensors headers of the pinned
revision; they download no weights. Set ``NV_EMBED_V2_CHECKPOINT`` to a local
copy of the checkpoint to read the files from it:

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nv_embed/test/unit/test_loading.py -v

Coverage:

- Registration contract: the architecture string of the checkpoint, the
  plugin entry point of ``pyproject.toml``, and the vLLM pooling-model
  protocol of the factory.
- Config mapping of the real ``config.json``, as a dict and as the remote-code
  config object that vLLM builds.
- Rejection of the configurations that the implementation does not cover.
- Weight coverage: each checkpoint tensor has a mapping, with the shape and
  the dtype that the config gives, and the tested TP degree divides every
  sharded dimension.
"""

import os
import pathlib
import re
import tomllib

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_module, src_package
from nv_embed_test_utils import (
    HF_REVISION,
    get_reference_files,
    load_config_dict,
    load_tokenizer,
    tokenize,
    weights_header,
)

ARCHITECTURE = "NVEmbedModel"
FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The TP degree of the integration test.
TESTED_TP = 8


@pytest.fixture(autouse=True)
def require_cpu_mode():
    # Fail, and do not skip, so that a wrong environment is visible.
    assert envs.VLLM_NEURON_CPU_MODE, (
        "VLLM_NEURON_CPU_MODE is not set. Set VLLM_NEURON_CPU_MODE=1 to run "
        "the CPU tests."
    )


@pytest.fixture(scope="module")
def reference_dir():
    return get_reference_files()


@pytest.fixture(scope="module")
def config_dict(reference_dir):
    return load_config_dict(reference_dir)


def test_registration_contract(config_dict):
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    # A contrib model is not in the plugin registry. The contract is the
    # architecture string of the checkpoint and the entry point that
    # registers the factory with vLLM.
    assert config_dict["architectures"] == [ARCHITECTURE]
    pyproject = tomllib.loads((FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"nv_embed_neuron": "nv_embed_neuron.plugin:register"}
    setuptools_cfg = pyproject["tool"]["setuptools"]
    assert setuptools_cfg["package-dir"] == {"nv_embed_neuron": "src"}
    assert setuptools_cfg["packages"] == ["nv_embed_neuron", "nv_embed_neuron.kernels"]

    # vLLM ships no class for this architecture string.
    assert ARCHITECTURE not in ModelRegistry.get_supported_archs()
    # register() uses the lazy "module:Class" form, so it imports nothing.
    src_module("plugin").register()
    registered = ModelRegistry.models[ARCHITECTURE]
    assert (registered.module_name, registered.class_name) == (
        "nv_embed_neuron.factory",
        "NVEmbedModel",
    )

    factory_cls = src_package().NVEmbedModel
    assert src_module("factory").NVEmbedModel is factory_cls
    assert is_vllm_model(factory_cls)
    assert is_pooling_model(factory_cls)
    assert not is_text_generation_model(factory_cls)
    assert factory_cls.default_seq_pooling_type == "MEAN"
    assert factory_cls.attn_type == "encoder_only"
    # The tests register the class object, as the integration test does.
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    assert ModelRegistry.models[ARCHITECTURE].load_model_cls() is factory_cls


def _assert_real_geometry(cfg) -> None:
    assert cfg.vocab_size == 32000
    assert cfg.hidden_size == 4096
    assert cfg.intermediate_size == 14336
    assert cfg.num_hidden_layers == 32
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.max_position_embeddings == 32768
    assert cfg.rms_norm_eps == pytest.approx(1e-5)
    assert cfg.rope_theta == pytest.approx(10000.0)
    assert not cfg.rope_scaling
    assert cfg.hidden_act == "silu"
    # config.json gives only the model_type of the latent head. The values
    # are the defaults of the HF LatentAttentionConfig.
    assert cfg.num_latents == 512
    assert cfg.num_cross_heads == 8
    assert cfg.latent_dim == 4096
    assert cfg.cross_hidden_dim == 4096
    assert cfg.cross_dim_head == 4096
    assert cfg.output_normalize is True
    # The top-level dtype is FP16. The nested text_config says float32.
    assert cfg.torch_dtype == torch.float16


def test_config_from_checkpoint(reference_dir, config_dict):
    from transformers import AutoConfig

    config_cls = src_module("config").NVEmbedConfig
    _assert_real_geometry(
        config_cls.from_configs(os.path.join(reference_dir, "config.json"))
    )
    _assert_real_geometry(config_cls.from_configs(config_dict))

    # vLLM builds the remote-code config object (trust_remote_code). With
    # transformers 5 the RoPE theta is under rope_parameters.
    hf_config = AutoConfig.from_pretrained(reference_dir, trust_remote_code=True)
    assert hf_config.get_text_config().rope_parameters["rope_theta"] == 10000.0
    _assert_real_geometry(config_cls.from_configs(hf_config))


def test_tokenizer_matches_encode_path(reference_dir):
    # HF encode() appends EOS to the text, and the tokenizer adds BOS only.
    tokenizer = load_tokenizer(reference_dir)
    ids = tokenize(tokenizer, "The color of the sky is")
    assert ids[0] == tokenizer.bos_token_id == 1
    assert ids[-1] == tokenizer.eos_token_id == 2
    assert tokenizer("The color of the sky is</s>")["input_ids"] == ids


def _vllm_config(tp: int, chunked: bool, prefix: bool, dtype=None):
    from vllm.config import ParallelConfig, VllmConfig

    vllm_config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=tp))
    vllm_config.scheduler_config.enable_chunked_prefill = chunked
    vllm_config.cache_config.enable_prefix_caching = prefix
    if dtype is not None:

        class _ModelConfig:
            pass

        vllm_config.model_config = _ModelConfig()
        vllm_config.model_config.dtype = dtype
    return vllm_config


def test_factory_rejects_unsupported_config(config_dict):
    from vllm.config import set_current_vllm_config

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = src_module("factory").NVEmbedModel
    config_cls = src_module("config").NVEmbedConfig

    def validate(cfg_dict, tp=TESTED_TP, chunked=False, prefix=False, **kwargs):
        vllm_config = _vllm_config(tp, chunked, prefix, kwargs.pop("dtype", None))
        with set_current_vllm_config(vllm_config):
            factory._validate_config(cfg_dict, NeuronConfig(**kwargs))

    validate(config_dict)
    validate(config_dict, dtype=torch.float16)
    with pytest.raises(ValueError, match="Chunked prefill"):
        validate(config_dict, chunked=True)
    with pytest.raises(ValueError, match="Prefix caching"):
        validate(config_dict, prefix=True)
    with pytest.raises(ValueError, match="quantization"):
        validate(config_dict, quantization="fp8")
    with pytest.raises(ValueError, match="checkpoint dtype"):
        validate(config_dict, dtype=torch.bfloat16)

    def variant(**text_overrides) -> dict:
        out = dict(config_dict)
        out["text_config"] = dict(config_dict["text_config"], **text_overrides)
        return out

    with pytest.raises(ValueError, match="rope_scaling"):
        validate(variant(rope_scaling={"rope_type": "yarn", "factor": 4.0}))
    with pytest.raises(ValueError, match="hidden_act"):
        validate(variant(hidden_act="gelu"))
    latent = dict(config_dict, latent_attention_config={"latent_dim": 2048})
    with pytest.raises(ValueError, match="latent_dim"):
        validate(latent)

    cfg = config_cls.from_configs(config_dict)
    for tp in (1, 2, 4, 8, 16, 32):
        factory.validate_tp_degree(cfg, tp)
    for tp in (3, 12, 24):
        with pytest.raises(ValueError, match="does not divide"):
            factory.validate_tp_degree(cfg, tp)
    with pytest.raises(ValueError, match="does not divide"):
        validate(config_dict, tp=12)


def test_weight_coverage(reference_dir):
    """Every checkpoint tensor is mapped, with the shape and the dtype of the config."""
    import json

    cfg = src_module("config").NVEmbedConfig.from_configs(
        os.path.join(reference_dir, "config.json")
    )
    mappings = src_module("model").nv_embed_weight_mappings(cfg.num_hidden_layers)
    mapped = set()
    for value in mappings.values():
        mapped.update([value] if isinstance(value, str) else value)

    with open(os.path.join(reference_dir, "model.safetensors.index.json")) as f:
        index_keys = set(json.load(f)["weight_map"])
    header = weights_header(reference_dir)
    assert set(header) == index_keys
    assert len(index_keys) == 304
    assert mapped == index_keys, (
        f"Unmapped checkpoint keys: {sorted(index_keys - mapped)}. "
        f"Mapped keys that are absent: {sorted(mapped - index_keys)}."
    )

    h, inter, hd = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    inner = cfg.num_cross_heads * cfg.cross_dim_head
    ff = cfg.latent_dim * cfg.ff_mult
    expected = {
        "embedding_model.embed_tokens.weight": (cfg.vocab_size, h),
        "embedding_model.norm.weight": (h,),
        "latent_attention_model.latents": (cfg.num_latents, cfg.latent_dim),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"embedding_model.layers.{i}"
        expected.update(
            {
                f"{p}.input_layernorm.weight": (h,),
                f"{p}.post_attention_layernorm.weight": (h,),
                f"{p}.self_attn.q_proj.weight": (q, h),
                f"{p}.self_attn.k_proj.weight": (kv, h),
                f"{p}.self_attn.v_proj.weight": (kv, h),
                f"{p}.self_attn.o_proj.weight": (h, q),
                f"{p}.mlp.gate_proj.weight": (inter, h),
                f"{p}.mlp.up_proj.weight": (inter, h),
                f"{p}.mlp.down_proj.weight": (h, inter),
            }
        )
    b0 = "latent_attention_model.cross_attend_blocks.0"
    b1 = "latent_attention_model.cross_attend_blocks.1"
    d = cfg.latent_dim
    expected.update(
        {
            f"{b0}.norm.weight": (d,),
            f"{b0}.norm.bias": (d,),
            f"{b0}.norm_context.weight": (cfg.cross_hidden_dim,),
            f"{b0}.norm_context.bias": (cfg.cross_hidden_dim,),
            f"{b0}.fn.to_q.weight": (inner, d),
            f"{b0}.fn.to_kv.weight": (2 * inner, cfg.cross_hidden_dim),
            f"{b0}.fn.to_out.weight": (d, inner),
            f"{b1}.norm.weight": (d,),
            f"{b1}.norm.bias": (d,),
            f"{b1}.fn.net.0.weight": (2 * ff, d),
            f"{b1}.fn.net.0.bias": (2 * ff,),
            f"{b1}.fn.net.2.weight": (d, ff),
            f"{b1}.fn.net.2.bias": (d,),
        }
    )
    assert set(expected) == index_keys
    for name, shape in expected.items():
        assert header[name] == (shape, "F16"), (
            f"{name}: the checkpoint has {header[name]}, the config gives "
            f"({shape}, 'F16')"
        )

    # The tested TP degree shards each of these dimensions evenly. The KV
    # heads divide by it, so no KV head is replicated.
    for value in (cfg.num_attention_heads, inter, cfg.cross_dim_head, ff):
        assert value % TESTED_TP == 0
    assert cfg.num_key_value_heads % TESTED_TP == 0
    assert (cfg.cross_dim_head // TESTED_TP) % 128 == 0
    src_module("factory").NVEmbedModel.validate_tp_degree(cfg, TESTED_TP)


def test_checkpoint_is_pinned_revision(reference_dir):
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    test_src = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert "REVISION = utils.HF_REVISION" in test_src
    readme = (FOLDER / "README.md").read_text()
    assert HF_REVISION in readme
    if not os.environ.get("NV_EMBED_V2_CHECKPOINT"):
        # snapshot_download keeps the files under snapshots/<revision>/.
        assert pathlib.Path(reference_dir).name == HF_REVISION
