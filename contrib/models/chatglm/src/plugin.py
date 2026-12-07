# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ChatGLM implementation with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

ChatGLM3-6B declares ``ChatGLMModel`` in ``config.json``. vLLM maps
``ChatGLMModel`` and ``ChatGLMForConditionalGeneration`` to its own ChatGLM
class; this registration replaces both with the Neuron implementation.
"""

ARCHITECTURES = ("ChatGLMModel", "ChatGLMForConditionalGeneration")


def register() -> None:
    """Register the model with vLLM. Safe to call more than once.

    The string form keeps the call cheap: vLLM imports the factory only when
    it builds the model.
    """
    from vllm import ModelRegistry

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, "chatglm_neuron.factory:ChatGLMForCausalLM")
