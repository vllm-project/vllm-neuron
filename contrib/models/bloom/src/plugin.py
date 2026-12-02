# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``BloomForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes. vLLM also ships its own ``BloomForCausalLM``; this registration
replaces it with the Neuron implementation.
"""


def register() -> None:
    """Register the model with vLLM. Safe to call more than once.

    The string form keeps the call cheap: vLLM imports the factory only when
    it builds the model.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "BloomForCausalLM", "bloom_neuron.factory:BloomForCausalLM"
    )
