# SPDX-License-Identifier: Apache-2.0
"""Patched copy of nkilib 2.34 moe_cte shard_on_block with a GELU / GELU-tanh gate activation. See README.md."""

from .bwmm_shard_on_block import bwmm_shard_on_block
from .moe_cte_utils import compute_intermediate_states

__all__ = ["bwmm_shard_on_block", "compute_intermediate_states"]
