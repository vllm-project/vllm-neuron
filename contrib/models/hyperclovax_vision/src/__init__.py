# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HyperCLOVAX-SEED-Vision text decoder (``HCXVisionForCausalLM``) contrib package.

The names below load on first use, so that importing the package (for example
for the ``plugin.register`` entry point) does not import the model code.
"""

import importlib

_EXPORTS = {
    "HCXTextConfig": ".config",
    "HCXVisionForCausalLM": ".factory",
    "HCXVisionHFConfig": ".hf_config",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
