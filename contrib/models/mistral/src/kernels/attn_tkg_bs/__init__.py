# SPDX-License-Identifier: Apache-2.0
"""Vendored nkilib attention_block_tkg / attention_tkg / attention_tkg_utils (nki 0.8.0).

Reached only from ``mistral_neuron.attn_tkg_bs_dispatch`` behind an exact-config guard
and ``MISTRAL_ATTN_TKG_BATCH_SHARD=1``. Imports nkilib for everything not vendored
and never imports back from the dispatch module.
"""
