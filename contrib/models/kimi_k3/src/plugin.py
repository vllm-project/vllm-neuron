# SPDX-License-Identifier: Apache-2.0
"""Register the Neuron Kimi-K3 / Kimi-K3.1 model with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. vLLM ships its own GPU
``KimiK3ForConditionalGeneration``; this registration replaces it. One factory
serves both architectures.
"""

ARCHITECTURES = ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration")


def register() -> None:
    from vllm import ModelRegistry

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(
            arch, "kimi_k3_neuron.factory:KimiK3ForConditionalGeneration"
        )
