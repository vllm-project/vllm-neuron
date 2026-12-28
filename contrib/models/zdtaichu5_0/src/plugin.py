# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``ZDTaichu5_0_ForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes. vLLM 0.32 has no class for this architecture.
"""

ARCHITECTURE = "ZDTaichu5_0_ForConditionalGeneration"
IMPLEMENTATION = "zdtaichu5_0_neuron.factory:ZDTaichu5_0_ForConditionalGeneration"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
