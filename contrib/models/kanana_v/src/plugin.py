# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``KananaVForConditionalGeneration`` and its config class.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

``register()`` does two things:

1. It registers ``KananaVHFConfig`` (``hf_config.py``) for the model type
   ``kanana-1.5-v`` with ``transformers.AutoConfig``. The checkpoint's
   ``config.json`` names its config class through ``auto_map``, which is
   remote code. ``AutoConfig`` prefers a registered class from outside the
   ``transformers`` package over the ``auto_map`` entry, so vLLM parses the
   config with this class and does not run the remote code.
2. It registers the factory of this folder for the architecture
   ``KananaVForConditionalGeneration`` with vLLM's ``ModelRegistry``. vLLM
   ships its own class for this architecture (text and image input). This
   registration replaces it with the text-only factory of this folder.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "KananaVForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: inspects or builds the model, so ``register()`` stays cheap.
FACTORY = "kanana_v_neuron.factory:KananaVForConditionalGeneration"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .hf_config import KananaVHFConfig

    AutoConfig.register(KananaVHFConfig.model_type, KananaVHFConfig, exist_ok=True)
    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
