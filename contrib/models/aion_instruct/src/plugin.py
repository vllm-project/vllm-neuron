# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``AionInstructForCausalLM`` and its config class with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

``register()`` does two things:

1. It registers ``AionInstructHFConfig`` (``hf_config.py``) for the model type
   ``aion_instruct`` with ``transformers.AutoConfig``. vLLM then parses the
   checkpoint's ``config.json`` with this class, without
   ``--trust-remote-code``.
2. It registers the factory of this folder for the architecture
   ``AionInstructForCausalLM`` with vLLM's ``ModelRegistry``. The factory is
   given as a ``"module:Class"`` string, so vLLM imports it only when it builds
   the model.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "AionInstructForCausalLM"
#: The factory class, as ``"<module>:<class>"``.
FACTORY = "aion_instruct_neuron.factory:AionInstructForCausalLM"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    from .hf_config import register_hf_config

    register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
