# SPDX-License-Identifier: Apache-2.0
"""GLM-5.x (``GlmMoeDsaForCausalLM``) for vllm-neuron.

The factory class is imported lazily, so ``python -m glm_dsa.convert_checkpoint``
does not import vLLM.
"""

__all__ = ["GLMDsaForCausalLM"]


def __getattr__(name: str):
    if name == "GLMDsaForCausalLM":
        from .model import GLMDsaForCausalLM

        return GLMDsaForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
