# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Kolibri1ForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

The function also registers the Hugging Face config class of ``model_type``
``kolibri1`` with ``AutoConfig``, so that vLLM and the tokenizer can read the
checkpoint's ``config.json``.
"""

ARCH = "Kolibri1ForCausalLM"
IMPL = "kolibri1_neuron.factory:Kolibri1ForCausalLM"


def register() -> None:
    """Register the config class and the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    from .hf_config import register_hf_config

    register_hf_config()
    ModelRegistry.register_model(ARCH, IMPL)
