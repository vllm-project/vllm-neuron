# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Phi-3-Vision (``Phi3VForCausalLM``) contrib model package.

The names below load on first use, so that importing the package (for example
for the ``plugin.register`` entry point) does not import vLLM's model code.
"""

import importlib

_EXPORTS = {
    "Phi3VConfig": ".config",
    "Phi3VTextConfig": ".config",
    "Phi3VVisionConfig": ".config",
    "Phi3VForCausalLM": ".factory",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
