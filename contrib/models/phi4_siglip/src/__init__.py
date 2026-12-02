# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Phi-4-reasoning-vision text decoder (``Phi4ForCausalLMV``) for vLLM on Neuron.

The submodules load lazily. The plugin imports ``hf_config`` before vLLM parses
the model config, and the factory imports the plugin model code, so a lazy
import keeps that early import small.
"""

import importlib as _importlib

_EXPORTS = {
    "Phi4ForCausalLMV": ".factory",
    "Phi4SiglipTextConfig": ".config",
    "Phi4SiglipHFConfig": ".hf_config",
    "register_hf_config": ".hf_config",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(_importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
