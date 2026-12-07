# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Adapted from ``_from_hf_sub_config`` in ``vllm_neuron/model/qwen3_vl/config.py``."""

from dataclasses import fields

import torch
from transformers import PretrainedConfig


def from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build the dataclass ``cls`` from an HF config sub-object.

    Keeps only the keys that are fields of ``cls``, turns a ``torch_dtype``
    string into a ``torch.dtype``, and attaches ``neuron_config``.

    Args:
        cls: The target dataclass.
        hf_sub_config: A ``PretrainedConfig`` or its dict.
        neuron_config: Attached as the ``neuron_config`` field when given.

    Returns:
        An instance of ``cls``.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class C:
        ...     hidden_size: int = 1
        ...     neuron_config: object = None
        >>> from_hf_sub_config(C, {"hidden_size": 8, "other": 0}).hidden_size
        8
    """
    if isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        if getattr(hf_sub_config, "torch_dtype", None) is not None:
            config_dict["torch_dtype"] = hf_sub_config.torch_dtype
    elif isinstance(hf_sub_config, dict):
        config_dict = hf_sub_config
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}

    # config.json can name the dtype "dtype"; the dataclass field is torch_dtype.
    if (
        "torch_dtype" not in filtered
        and "dtype" in config_dict
        and "torch_dtype" in field_names
    ):
        filtered["torch_dtype"] = config_dict["dtype"]

    if "torch_dtype" in filtered and isinstance(filtered["torch_dtype"], str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config

    return cls(**filtered)
