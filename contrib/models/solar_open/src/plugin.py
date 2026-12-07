# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``SolarOpenForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes. vLLM 0.32.0 ships no class for this architecture, so the
registration adds it.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "SolarOpenForCausalLM", "solar_open_neuron.factory:SolarOpenForCausalLM"
    )
