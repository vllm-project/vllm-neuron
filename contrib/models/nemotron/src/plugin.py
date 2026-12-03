# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``NemotronForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. A registration made only
in a user script reaches the engine core and the workers only when they are
forked from that script, and it never reaches ``vllm serve``.

vLLM 0.32 ships its own ``NemotronForCausalLM``. Registering the same
architecture string here replaces that entry, so vLLM builds this Neuron
implementation instead.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "NemotronForCausalLM", "nemotron_neuron.factory:NemotronForCausalLM"
    )
