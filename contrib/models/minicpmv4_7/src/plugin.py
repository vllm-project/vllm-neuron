# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``MiniCPMV4_7ForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

transformers 5.17 has no ``minicpmv4_7`` config class and the checkpoint ships
no remote code, so ``register()`` also adds the config class to
``transformers.AutoConfig``. vLLM can then read ``config.json``.
"""

ARCHITECTURE = "MiniCPMV4_7ForConditionalGeneration"
IMPLEMENTATION = "minicpmv4_7_neuron.factory:MiniCPMV4_7ForConditionalGeneration"


def register() -> None:
    """Register the config class and the model. Safe to call more than once."""
    from vllm import ModelRegistry

    from .config import register_hf_config

    register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
