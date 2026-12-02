# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Glm4vForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM ships its own class for ``Glm4vForConditionalGeneration``
(``vllm/model_executor/models/glm4_1v.py``, which takes image and video
input). This registration replaces it with the text-only decoder of this
folder while the package is installed.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Glm4vForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: builds the model, so ``register()`` stays cheap.
FACTORY = "glm4v_neuron.factory:Glm4vForConditionalGeneration"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
