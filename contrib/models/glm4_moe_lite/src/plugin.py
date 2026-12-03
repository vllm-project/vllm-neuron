# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Glm4MoeLiteForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``Glm4MoeLiteForCausalLM`` class. This registration
replaces that entry of vLLM's model registry, so that vLLM builds the Neuron
implementation in this folder.
"""

ARCH = "Glm4MoeLiteForCausalLM"
IMPL = "glm4_moe_lite_neuron.factory:Glm4MoeLiteForCausalLM"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCH, IMPL)
