# SPDX-License-Identifier: Apache-2.0
"""The class vLLM's ``ModelRegistry`` builds for ``GlmMoeDsaForCausalLM`` checkpoints.

``GLMDsaForCausalLM.from_configs`` validates the converted checkpoint (see
``python -m glm_dsa.convert_checkpoint``) and builds the model.
"""

from .model import GLMDsaForCausalLM

__all__ = ["GLMDsaForCausalLM"]
