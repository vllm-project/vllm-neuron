# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``IQuestCoderForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes. vLLM has no class of its own for this architecture. Without the
registration, vLLM resolves the checkpoint's ``auto_map`` to its generic
Transformers backend instead of the Neuron implementation.
"""

ARCHITECTURE = "IQuestCoderForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        ARCHITECTURE, "iquestcoder_neuron.factory:IQuestCoderForCausalLM"
    )
