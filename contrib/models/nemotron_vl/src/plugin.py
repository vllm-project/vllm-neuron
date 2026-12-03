# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron text decoder of Llama-3.1-Nemotron-Nano-VL with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

``register()`` does two things:

1. It registers ``LlamaNemotronNanoVLConfig`` (``hf_config.py``) for the model
   type ``Llama_Nemotron_Nano_VL`` with ``transformers.AutoConfig``, so vLLM
   parses the checkpoint config without its remote code.
2. It registers the factory of this folder for the architecture
   ``Llama_Nemotron_Nano_VL`` with vLLM's ``ModelRegistry``. vLLM ships its own
   class for this architecture (``LlamaNemotronVLChatModel``, text and image
   input). This registration replaces it with the text-only factory of this
   folder.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Llama_Nemotron_Nano_VL"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: inspects or builds the model, so ``register()`` stays cheap.
FACTORY = "nemotron_vl_neuron.factory:LlamaNemotronNanoVLForCausalLM"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .hf_config import MODEL_TYPE, LlamaNemotronNanoVLConfig

    AutoConfig.register(MODEL_TYPE, LlamaNemotronNanoVLConfig, exist_ok=True)
    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
