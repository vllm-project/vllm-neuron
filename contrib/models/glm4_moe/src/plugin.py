# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Glm4MoeForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes. vLLM 0.32 ships its own ``Glm4MoeForCausalLM``; this
registration replaces that entry with the Neuron implementation.

The implementation is given as a ``"module:Class"`` string, so registration
stays cheap and is safe to call more than once: vLLM imports the class only
when it builds the model.
"""

ARCHITECTURE = "Glm4MoeForCausalLM"
IMPLEMENTATION = "glm4_moe_neuron.factory:Glm4MoeForCausalLM"


def register() -> None:
    """Register the Neuron implementation of ``Glm4MoeForCausalLM`` with vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
