# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``MellumForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM maps ``MellumForCausalLM`` to its Transformers backend. This registration
replaces that entry, so that vLLM builds the Neuron implementation in this
folder.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "MellumForCausalLM", "mellum_neuron.factory:MellumForCausalLM"
    )
