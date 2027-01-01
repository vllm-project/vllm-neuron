# SPDX-License-Identifier: Apache-2.0
"""Vendored nkilib mlp_cte_basic (nki 0.8.0) for the Mistral-Small-24B TP4 LNC2 FP8 ROW prefill MLP.

Only ``fp8_mlp.fp8_row_mlp`` reaches it, behind an exact-config guard and
``MISTRAL_FP8_MLP_CTE_VENDORED=1``. Imports nkilib for everything not vendored and
never imports back from ``fp8_mlp``.
"""
