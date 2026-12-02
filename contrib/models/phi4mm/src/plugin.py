# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Phi4MMForCausalLM`` text decoder with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM 0.32 ships its own multimodal ``Phi4MMForCausalLM`` (text, image and
audio input). While this folder is installed, the registration below replaces
that entry with the Neuron text decoder, which takes text input only.
"""

ARCHITECTURE = "Phi4MMForCausalLM"
IMPLEMENTATION = "phi4mm_neuron.factory:Phi4MMForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
