# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``LimiteForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes. vLLM 0.32 has no class of its own for ``LimiteForCausalLM``.
"""

ARCHITECTURE = "LimiteForCausalLM"
IMPLEMENTATION = "limite_neuron.factory:LimiteForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
