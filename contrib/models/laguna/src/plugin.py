# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``LagunaForCausalLM`` and its config class with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

``register()`` does two things:

1. It registers ``LagunaNeuronHFConfig`` (``hf_config.py``) for the model
   type ``laguna`` with ``transformers.AutoConfig``. vLLM then parses the
   checkpoint's ``config.json`` with this class. It is the transformers
   ``LagunaConfig`` with one change: ``sliding_window`` can be ``None``. See
   ``hf_config.py`` for why vLLM 0.32.0 needs that.
2. It registers the factory of this folder for the architecture
   ``LagunaForCausalLM`` with vLLM's ``ModelRegistry``. vLLM 0.32.0 ships its
   own ``LagunaForCausalLM``; this registration replaces that entry with the
   Neuron implementation. The factory is given as a ``"module:Class"``
   string, so vLLM imports it only when it builds the model.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "LagunaForCausalLM"
#: The factory class, as ``"<module>:<class>"``.
IMPLEMENTATION = "laguna_neuron.factory:LagunaForCausalLM"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .hf_config import LagunaNeuronHFConfig

    AutoConfig.register(
        LagunaNeuronHFConfig.model_type, LagunaNeuronHFConfig, exist_ok=True
    )
    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
