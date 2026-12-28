# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``InternLM2ForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes. vLLM 0.32 maps ``InternLM2ForCausalLM`` to its own InternLM2 class;
this registration replaces that entry with the Neuron implementation.
"""

ARCHITECTURE = "InternLM2ForCausalLM"
IMPLEMENTATION = "internlm2_neuron.factory:InternLM2ForCausalLM"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
