# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Qwen3_5MoeForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

transformers ships the ``qwen3_5_moe`` config class, so no config class is
registered here.
"""

ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
IMPLEMENTATION = "qwen3_5_moe_neuron.factory:Qwen3_5MoeForConditionalGeneration"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
