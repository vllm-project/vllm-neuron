# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The intermediate-size bound of the prefill MLP kernel that ``NF.mlp`` runs.

``vllm_neuron/functional/mlp.py`` checks this bound in ``_cte_i_tiles_fit`` but
does not export it as a value, so the model computes it here from the same
module constants.
"""

from vllm_neuron.functional.mlp import (
    _NUM_HW_PSUM_BANKS,
    _SRC_PROJ_INT_DIM_TILE_SIZE,
)


def max_cte_intermediate_size() -> int:
    """Return the largest intermediate size that the prefill MLP kernel accepts.

    The value applies when the kernel does not shard the intermediate
    dimension, for example when a projection has a bias. The intermediate
    tiles must fit in the PSUM banks. A caller with a larger intermediate size
    can split it into chunks of this size or less, and then call ``NF.mlp``
    once for each chunk.

    Returns:
        The maximum unsharded intermediate size for the prefill path of
        ``NF.mlp``.

    Example:
        >>> max_cte_intermediate_size()
        4096
    """
    return _NUM_HW_PSUM_BANKS * _SRC_PROJ_INT_DIM_TILE_SIZE
