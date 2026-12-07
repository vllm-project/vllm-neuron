# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Mistral3ForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM ships its own class for ``Mistral3ForConditionalGeneration``. This
registration replaces it with the factory of this folder, which serves the
text path of the checkpoint (see the folder README).
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Mistral3ForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: inspects or builds the model, so ``register()`` stays cheap.
FACTORY = f"mistral3_neuron.factory:{ARCHITECTURE}"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
