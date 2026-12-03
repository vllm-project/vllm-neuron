# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``GraniteMoeSharedForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM 0.32 registers ``GraniteMoeSharedForCausalLM`` itself
(``vllm/model_executor/models/granitemoeshared.py``). This registration
replaces that entry with the Neuron implementation of this folder.
"""

ARCHITECTURE = "GraniteMoeSharedForCausalLM"
IMPLEMENTATION = "granitemoeshared_neuron.factory:GraniteMoeSharedForCausalLM"


def register() -> None:
    """Register the architecture with the lazy ``"module:Class"`` string form.

    The string form imports nothing until vLLM resolves the architecture, so
    the call is cheap and safe to repeat.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
