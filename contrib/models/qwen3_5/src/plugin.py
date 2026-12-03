# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``MiniCPMV4_6ForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.
"""

ARCHITECTURE = "MiniCPMV4_6ForConditionalGeneration"
IMPLEMENTATION = "qwen3_5_neuron.factory:MiniCPMV4_6ForConditionalGeneration"


def register() -> None:
    """Register the model. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
