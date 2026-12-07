# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``InternVLForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM maps ``InternVLForConditionalGeneration`` to its own multimodal class.
This registration replaces that mapping with the text decoder of this folder.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "InternVLForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: builds the model, so ``register()`` stays cheap.
FACTORY = "internvl_neuron.factory:InternVLForConditionalGeneration"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
