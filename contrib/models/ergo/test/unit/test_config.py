# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests of the Ergo config, the factory checks and two weight transforms.

No Neuron device and no checkpoint are needed.
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    name = "contrib_ergo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ergo_reference")


def test_layer_pattern():
    config = _local_src.load("config").ErgoNeuronConfig()
    local = [config.is_local_layer(i) for i in range(config.num_hidden_layers)]
    assert local.count(False) == 16
    assert not local[3] and not local[63] and local[0] and local[62]
    assert not config.is_moe_layer(0) and config.is_moe_layer(1)


def test_config_from_hf_dict():
    ErgoNeuronConfig = _local_src.load("config").ErgoNeuronConfig
    config = ErgoNeuronConfig.from_configs({"num_hidden_layers": 4, "unknown": 1})
    assert config.num_hidden_layers == 4
    assert config.torch_dtype == torch.bfloat16


def test_hf_config_model_type():
    ErgoHFConfig = _local_src.load("hf_config").ErgoHFConfig
    assert ErgoHFConfig.model_type == "ergo"
    assert ErgoHFConfig(num_hidden_layers=2).num_hidden_layers == 2


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "fp8", "fp8_e4m3", None])
def test_kv_cache_dtype_accepted(dtype):
    _local_src.load("factory").check_kv_cache_dtype(dtype)


def test_kv_cache_dtype_rejected():
    with pytest.raises(ValueError):
        _local_src.load("factory").check_kv_cache_dtype("fp8_e5m2")


def test_quantization_config():
    check = _local_src.load("factory").check_quantization_config
    check({})
    check({"quantization_config": {}})
    check({"quantization_config": {"quant_method": ""}})
    with pytest.raises(ValueError, match="hf-overrides"):
        check({"quantization_config": {"quant_method": "mxfp8"}})


def test_fp8_halving_keeps_dequantized_weight():
    """B2: halving each e4m3fn value and adding 1 to the UE8M0 scale keeps the
    dequantized weight, and no value keeps exponent 15 (|x| >= 256)."""
    torch.manual_seed(0)
    w = (torch.randn(4, 64) * 120).clamp(-448, 448).to(torch.float8_e4m3fn)
    s = torch.randint(110, 130, (4, 2), dtype=torch.uint8)
    w2 = (w.to(torch.float32) * 0.5).to(torch.float8_e4m3fn)
    s2 = (s.to(torch.int16) + 1).clamp(max=254).to(torch.uint8)
    a, b = _reference.dequant_mx(w, s), _reference.dequant_mx(w2, s2)
    normal = (
        w.to(torch.float32).abs() >= 2.0**-5
    )  # e4m3 values that stay normal after halving
    assert torch.equal(a[normal], b[normal])
    assert w2.to(torch.float32).abs().max() <= 224


def test_interleave_to_half_permutation():
    """Permuting head_dim with [0, 2, ..., 1, 3, ...] turns interleaved RoPE
    into the half-split (rotate_half) RoPE of the kernels."""
    D = 8
    perm = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)])
    x = torch.randn(3, 1, D)
    pos = torch.arange(3)
    ref = _reference.ErgoReference.__new__(_reference.ErgoReference)
    ref.HD, ref.theta = D, 10000.0
    interleaved = ref._rope(x, pos)[..., perm]
    inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    ang = pos.float()[:, None] * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1)[:, None, :]
    sin = torch.cat([ang.sin(), ang.sin()], -1)[:, None, :]
    xp = x[..., perm]
    rot = torch.cat([-xp[..., D // 2 :], xp[..., : D // 2]], -1)
    torch.testing.assert_close(interleaved, xp * cos + rot * sin)
