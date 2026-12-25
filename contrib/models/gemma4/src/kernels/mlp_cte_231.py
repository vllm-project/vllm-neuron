# SPDX-License-Identifier: Apache-2.0
"""Prefill (CTE) MLP kernel from nki-library 2.31, vendored for the TP32 shape of Gemma 4 31B.

At TP32 each rank's MLP intermediate width is 21504 / 32 = 672. On that shape the nki-library 2.34 CTE MLP ("basic"
rewrite) took 4.27 ms per layer at 16K tokens on trn2 and this 2.31 kernel 4.05 ms. The Tensor-engine work is the same;
2.34 issues its weight loads on the Sync queue and spends 1.4 ms of that queue per layer, 2.31 streams them on the GpSimd
queue. At TP16 (I = 1344) the 2.31 kernel was 3 % slower end to end, so it is not used there. Results match the 2.34 kernel (simulator test).

``nkilib_mlp_cte_231/`` holds the unmodified 2.31 files the CTE path needs (``core/mlp/mlp_cte/*``, ``mlp_parameters``,
nine ``core/utils`` helpers), laid out as in nki-library so their relative imports resolve inside the copy. Only this
entry point is new: the CTE branch of 2.31 ``core/mlp/mlp.py`` (TKG and MX paths dropped). Used by ``model.py`` for
prefill only, behind ``GEMMA4_MLP_CTE231`` (see the README); decode keeps the plugin's ``NF.mlp``.

Source: aws-neuron/nki-library tag ``2.31`` (commit ee20d3f23edf62ff29781e778ffcc70d51873e44); md5 of every copied file
in ``README.md`` of this folder (Provenance). Using the 2.31 CTE MLP kernel at this shape is Armin Agha-Ebrahim's
(GitHub ``arminagha1234-aws``) choice, used with permission.
"""

import nki
import nki.language as nl

from .nkilib_mlp_cte_231.core.mlp.mlp_cte.mlp_cte import mlp_cte
from .nkilib_mlp_cte_231.core.mlp.mlp_parameters import (
    MLPParameters,
    is_mlp_tkg,
    mlpp_store_fused_add,
    validate_mlp_arguments,
)
from .nkilib_mlp_cte_231.core.utils.common_types import ActFnType, NormType

__all__ = ["ActFnType", "NormType", "mlp_cte_231", "mlp_cte_231_kernel"]


def mlp_cte_231(
    hidden_tensor,
    gate_proj_weights_tensor,
    up_proj_weights_tensor,
    down_proj_weights_tensor,
    normalization_weights_tensor=None,
    activation_fn=ActFnType.GELU_Tanh_Approx,
    normalization_type=NormType.NO_NORM,
    eps: float = 1e-6,
):
    """GeGLU / SwiGLU MLP with an optional fused pre-norm on ``hidden_tensor`` ``[1, T, H]``; returns ``[1, T, H]``.

    Weights: gate / up ``[H, I]``, down ``[I, H]``; ``normalization_weights_tensor`` ``[1, H]``. bf16, no bias.
    """
    mlp_params = MLPParameters(
        hidden_tensor=hidden_tensor,
        gate_proj_weights_tensor=gate_proj_weights_tensor,
        up_proj_weights_tensor=up_proj_weights_tensor,
        down_proj_weights_tensor=down_proj_weights_tensor,
        normalization_weights_tensor=normalization_weights_tensor,
        activation_fn=activation_fn,
        normalization_type=normalization_type,
        output_dtype=hidden_tensor.dtype,
        eps=eps,
        force_cte_mode=True,
    )
    validate_mlp_arguments(mlp_params)
    assert not is_mlp_tkg(mlp_params), "mlp_cte_231: prefill (CTE) shapes only"  # noqa: S101
    assert not mlpp_store_fused_add(mlp_params)  # noqa: S101
    out = nl.ndarray(
        (mlp_params.batch_size, mlp_params.sequence_len, mlp_params.hidden_size),
        dtype=mlp_params.output_dtype,
        buffer=nl.shared_hbm,
        name="output_tensor_hbm",
    )
    mlp_cte(mlp_params, out, None)
    return out


mlp_cte_231_kernel = nki.jit()(mlp_cte_231)
