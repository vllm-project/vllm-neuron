# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``HCXVisionForCausalLM`` and its config class with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

``register()`` does two things:

1. It registers ``HCXVisionHFConfig`` (``hf_config.py``) for the model type
   ``hyperclovax_vlm`` with ``transformers.AutoConfig``. The checkpoint's
   ``config.json`` names its config class through ``auto_map``, which is
   remote code. ``AutoConfig`` prefers a registered class from outside the
   ``transformers`` package over the ``auto_map`` entry, so vLLM parses the
   config with this class and does not run the remote code.
2. It registers the factory of this folder for the architecture
   ``HCXVisionForCausalLM`` with vLLM's ``ModelRegistry``. vLLM has no class
   of its own for this architecture.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "HCXVisionForCausalLM"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: builds the model, so ``register()`` stays cheap.
FACTORY = "hyperclovax_vision_neuron.factory:HCXVisionForCausalLM"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .hf_config import HCXVisionHFConfig

    AutoConfig.register(HCXVisionHFConfig.model_type, HCXVisionHFConfig, exist_ok=True)
    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
