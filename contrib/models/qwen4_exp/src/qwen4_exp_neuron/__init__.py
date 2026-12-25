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
    ``bucket_check.install`` makes the runner refuse the prefill buckets that vllm-neuron's blockwise MoE mapping gets
    wrong (vllm-project/vllm-neuron#338).
    ``levers.install`` then installs the speed-ups that are on (all by default; ``levers.py``) and one line per process
    logs which are on. Idempotent.
    """
    import logging
    import os

    from vllm import ModelRegistry

    from . import bucket_check, levers, platform_compat, qwen4_moe

    classes = {"Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGeneration,
               "Qwen4ExpForCausalLM": Qwen4ExpForCausalLM}
    worker_models = [(arch, classes[arch]) for arch in ARCHITECTURES] + [("Qwen4ExpMTP", Qwen4ExpMTP)]
    worker_models += [(arch, classes[same]) for arch, same in zip(MOE_ARCHITECTURES, ARCHITECTURES)]
    platform_compat.install(worker_models)
    bucket_check.install(ARCHITECTURES + MOE_ARCHITECTURES)
    qwen4_moe.register_hf_configs()
    logging.getLogger(__name__).warning("QWEN4_EXP_LEVERS pid=%d %s", os.getpid(), levers.banner(levers.install()))

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, f"qwen4_exp_neuron.factory:{arch}")
    for arch, same in zip(MOE_ARCHITECTURES, ARCHITECTURES):
        ModelRegistry.register_model(arch, f"qwen4_exp_neuron.factory:{same}")
