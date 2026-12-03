# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Qwen2MoeForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``Qwen2MoeForCausalLM`` for GPUs. This registration replaces
that entry, so that vLLM builds the Neuron implementation in this folder.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Qwen2MoeForCausalLM", "qwen2_moe_neuron.factory:Qwen2MoeForCausalLM"
    )
