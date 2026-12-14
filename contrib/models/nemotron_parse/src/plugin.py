# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``NemotronParseForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

``register`` does two things:

1. It registers the native config classes of ``hf_config.py`` with
   ``transformers.AutoConfig``. The checkpoint config is remote code that needs
   ``timm``. With the native classes, vLLM loads the config without remote code.
2. It registers the factory for the architecture. vLLM also ships its own GPU
   ``NemotronParseForConditionalGeneration``; this registration replaces it
   with the Neuron implementation.
"""

ARCHITECTURE = "NemotronParseForConditionalGeneration"


def register() -> None:
    from vllm import ModelRegistry

    from .hf_config import register_hf_configs

    register_hf_configs()
    ModelRegistry.register_model(
        ARCHITECTURE,
        "nemotron_parse_neuron.factory:NemotronParseForConditionalGeneration",
    )
