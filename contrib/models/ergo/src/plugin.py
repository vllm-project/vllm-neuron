# SPDX-License-Identifier: Apache-2.0
"""Register the Neuron ``ErgoForCausalLM`` and its config class with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``.

``register()`` does two things:

1. It registers ``ErgoHFConfig`` (``hf_config.py``) for the model type
   ``ergo`` with ``transformers.AutoConfig``, so vLLM can parse the
   checkpoint ``config.json``.
2. It registers the factory of this folder for the architecture
   ``ErgoForCausalLM`` with vLLM's ``ModelRegistry``. The factory is given as
   a ``"module:Class"`` string, so vLLM imports it only when it builds the
   model.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "ErgoForCausalLM"
#: The factory class, as ``"<module>:<class>"``.
FACTORY = "ergo_neuron.factory:ErgoForCausalLM"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .hf_config import MODEL_TYPE, ErgoHFConfig

    AutoConfig.register(MODEL_TYPE, ErgoHFConfig, exist_ok=True)
    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
