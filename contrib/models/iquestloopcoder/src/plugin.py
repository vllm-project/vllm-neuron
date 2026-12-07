# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``IQuestLoopCoderForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``IQuestLoopCoderForCausalLM``
(``vllm/model_executor/models/iquest_loopcoder.py``). ``register_model``
replaces that entry, so while this package is installed the architecture
resolves to the Neuron implementation in this folder.
"""

ARCHITECTURE = "IQuestLoopCoderForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        ARCHITECTURE, "iquestloopcoder_neuron.factory:IQuestLoopCoderForCausalLM"
    )
