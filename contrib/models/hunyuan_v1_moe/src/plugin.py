# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``HunYuanMoEV1ForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM already maps ``HunYuanMoEV1ForCausalLM`` to its Transformers backend
(``TransformersMoEForCausalLM``), so this registration replaces that entry
while the package is installed.

It also registers the ``hunyuan_v1_moe`` tokenizer mode (``tokenizer.py``),
which adds the checkpoint's BOS token to plain-text prompts. vLLM uses the mode
only when ``--tokenizer-mode hunyuan_v1_moe`` selects it.
"""

ARCHITECTURE = "HunYuanMoEV1ForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    from .tokenizer import register_tokenizer_mode

    ModelRegistry.register_model(
        ARCHITECTURE, "hunyuan_v1_moe_neuron.factory:HunYuanMoEV1ForCausalLM"
    )
    register_tokenizer_mode()
