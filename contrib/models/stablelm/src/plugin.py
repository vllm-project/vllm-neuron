# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``StableLmForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``StableLmForCausalLM`` (``vllm/model_executor/models/
stablelm.py``). This call replaces that registry entry, so the Neuron class is
the one vLLM builds while this package is installed. The string form keeps the
call cheap: vLLM imports the factory only when it builds the model.
"""

ARCHITECTURE = "StableLmForCausalLM"
IMPLEMENTATION = "stablelm_neuron.factory:StableLmForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
