# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Step3p5ForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``Step3p5ForCausalLM``. This registration replaces it, so
that the Neuron model of this folder serves the architecture.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Step3p5ForCausalLM", "step_3_5_flash_neuron.factory:Step3p5ForCausalLM"
    )
