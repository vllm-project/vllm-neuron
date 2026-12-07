# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``SmolVLMForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM ships its own class for ``SmolVLMForConditionalGeneration``. This
registration replaces it with the text-only decoder of this folder. The
factory is given as a ``"<module>:<class>"`` string, so vLLM imports it only
when it builds the model and ``register()`` stays cheap.
"""


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "SmolVLMForConditionalGeneration",
        "smolvlm_neuron.factory:SmolVLMForConditionalGeneration",
    )
