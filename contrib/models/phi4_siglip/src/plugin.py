# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Phi4ForCausalLMV`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are separate
processes.

``register`` does two things:

1. It registers the native ``phi4-siglip`` HF config class with transformers'
   ``AutoConfig`` (see ``hf_config.py``), so vLLM can read the checkpoint
   config on transformers 5.
2. It registers the factory for the ``Phi4ForCausalLMV`` architecture. vLLM
   ships its own ``Phi4ForCausalLMV`` (text and image); this registration
   replaces it with the text decoder of this folder.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Phi4ForCausalLMV"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: inspects or builds the model, so ``register()`` stays cheap.
FACTORY = "phi4_siglip_neuron.factory:Phi4ForCausalLMV"


def register() -> None:
    """Register the HF config and the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    from .hf_config import register_hf_config

    register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
