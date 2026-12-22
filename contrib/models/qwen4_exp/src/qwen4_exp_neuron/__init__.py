# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next (``qwen4_exp``) and Qwen4-35B-A3B (``qwen4_moe``) for vllm-neuron 0.32 (Neuron 2.34 and
2.34.1), Model Runner V2.

Register with ``register()`` before vLLM builds the model config (a ``vllm.general_plugins`` entry point calls it in
every process: frontend, engine core and each worker).
"""

from .factory import Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration
from .mtp import Qwen4ExpMTP

__all__ = ["Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP", "register"]

ARCHITECTURES = ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM")
# Qwen4-35B-A3B (model_type qwen4_moe): the same model class under its own names (qwen4_moe.py).
MOE_ARCHITECTURES = ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")


def register() -> None:
    """Register the architectures with vLLM (frontend / engine) and with the vllm-neuron worker registry.

    ``platform_compat.install`` first checks and then applies the runtime changes to vLLM / vllm-neuron that the
    model needs. It raises RuntimeError if the installed vllm-neuron does not have an object that it changes.
    Idempotent.
    """
    from vllm import ModelRegistry

    from . import platform_compat, qwen4_moe

    classes = {"Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGeneration,
               "Qwen4ExpForCausalLM": Qwen4ExpForCausalLM}
    worker_models = [(arch, classes[arch]) for arch in ARCHITECTURES] + [("Qwen4ExpMTP", Qwen4ExpMTP)]
    worker_models += [(arch, classes[same]) for arch, same in zip(MOE_ARCHITECTURES, ARCHITECTURES)]
    platform_compat.install(worker_models)
    qwen4_moe.register_hf_configs()

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, f"qwen4_exp_neuron.factory:{arch}")
    for arch, same in zip(MOE_ARCHITECTURES, ARCHITECTURES):
        ModelRegistry.register_model(arch, f"qwen4_exp_neuron.factory:{same}")
