# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``GritLM`` architecture with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM 0.32.0 ships no ``GritLM`` model class: its registry lists the
architecture as supported only up to vLLM 0.28.0 and refuses it. vLLM loads
the general plugins before it validates the model config, so this
registration makes the architecture known, as a text-generation model.
"""

ARCHITECTURE = "GritLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        ARCHITECTURE, "gritlm_neuron.factory:GritLMForCausalLM"
    )
