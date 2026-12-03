# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron Kimi-VL text decoder with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

The architecture is the one in the checkpoint ``config.json``. vLLM ships its
own ``KimiVLForConditionalGeneration`` (text and images). This registration
replaces vLLM's entry for that architecture while the folder is installed, and
the class it points to serves text only.
"""

ARCHITECTURE = "KimiVLForConditionalGeneration"
FACTORY = "kimi_vl_neuron.factory:KimiVLForConditionalGeneration"


def register() -> None:
    """Register the factory with the lazy ``"module:Class"`` string form.

    The string form imports nothing until vLLM resolves the architecture, so
    the registration is cheap, and a second call only replaces the entry.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
