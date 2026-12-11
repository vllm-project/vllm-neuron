# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Step3p7ForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own multimodal ``Step3p7ForConditionalGeneration``. This
registration replaces it, so that the Neuron text model of this folder serves
the architecture.
"""

ARCH = "Step3p7ForConditionalGeneration"
IMPL = "step3p7_neuron.factory:Step3p7ForConditionalGeneration"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCH, IMPL)
