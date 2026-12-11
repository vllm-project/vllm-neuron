# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (``model_type: qwen4_moe``, ``Qwen4MoeForConditionalGeneration``) on the qwen4_exp implementation.

The checkpoint has the Qwen4-Exp structure (the same weight names, the same 3 x Gated DeltaNet + 1 x attention
pattern, hyper-connections, n-gram PLE and one MTP layer) with other sizes. Every size comes from the config, so the
model code is the same. Three names are new:

1. transformers does not know ``qwen4_moe``. ``register_hf_configs`` registers subclasses of the Qwen4-Exp config
   classes for ``qwen4_moe`` / ``qwen4_moe_text`` / ``qwen4_moe_vision``. The fields and their defaults are the same.
2. The architecture names ``Qwen4MoeForConditionalGeneration`` / ``Qwen4MoeForCausalLM`` select the same model class
   (``__init__.register``). vLLM keys some per-architecture settings by name; ``platform_compat`` (change 10) gives
   the new names the Qwen4-Exp entries (``MODELS_CONFIG_MAP``: mamba state dtype, M-RoPE removal for a text-only run;
   the n-gram layer field of ``EngramConfig``).
3. MTP: vLLM converts only ``qwen4_exp`` / ``qwen4_exp_text`` to the draft config (``qwen4_exp_mtp``, architecture
   ``Qwen4ExpMTP``). ``platform_compat`` (change 9) gives ``qwen4_moe`` / ``qwen4_moe_text`` the same conversion, so
   the draft is ``Qwen4ExpMTP`` with all of vLLM's handling for it.
"""

from __future__ import annotations

from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)

MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
# Architecture name of this checkpoint -> the Qwen4-Exp name whose vLLM settings it takes.
ARCH_ALIASES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"


class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"
    sub_configs = {"vision_config": Qwen4MoeVisionConfig, "text_config": Qwen4MoeTextConfig}


def register_hf_configs() -> None:
    """Register the qwen4_moe config classes with transformers (``AutoConfig.register``). Idempotent."""
    from transformers import AutoConfig

    for cls in (Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig):
        AutoConfig.register(cls.model_type, cls, exist_ok=True)
