# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``DeepseekV4ForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``DeepseekV4ForCausalLM``. This registration replaces it in
every process where the plugin loads.
"""

ARCHITECTURE = "DeepseekV4ForCausalLM"
IMPLEMENTATION = "deepseek_v4_flash_neuron.factory:DeepseekV4ForCausalLM"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
