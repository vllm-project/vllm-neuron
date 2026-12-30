# SPDX-License-Identifier: Apache-2.0
"""The long-context and MTP speed-ups ("levers") of this package: one module each, on by default, one off switch each.

Each module reads its switch at import (``QWEN4_EXP_<NAME>=0`` turns it off) and its ``install()`` replaces a module
attribute of ``layers`` / ``model_bf16`` / ``mtp`` or of another lever module. With a switch off the module is not
imported here and nothing of it is patched: the original function runs. :func:`install` imports and installs them in a
fixed order (some capture, at import, the function bound by an earlier one) and returns ``{name: on}``.

  name               switch                        replaces
  qsa_prefill_v2     QWEN4_EXP_QSA_PREFILL_V2      layers._paged_prefill (QSA prefill chunks: NKI block select +
                                                   attention_cte with an on-chip block bias)
  qsa_decode_v2      QWEN4_EXP_QSA_DECODE_V2       layers._paged_decode (QSA decode: T = 1 window, NKI top-k)
  qsa_decode_tkg     QWEN4_EXP_QSA_DECODE_TKG      layers._paged_decode (QSA decode attention on attention_tkg)
  zero_kv            QWEN4_EXP_ZERO_KV             bind_kv_cache of the target and the MTP draft (zero K / V /
                                                   indexer caches once; NaN guard for the attention_tkg paths)
  pooled_keys        QWEN4_EXP_POOLED_KEYS         the QSA indexer-cache writers and the decode window (pooled-key
                                                   side cache)
  fast_topk          QWEN4_EXP_FAST_TOPK           _topk_dim of the QSA decode modules (unsorted kernel + rank sort)
  qsa_decode_multi   QWEN4_EXP_QSA_DECODE_MULTI    layers._paged_prefill (QSA steps of T = 2..4: MTP verify / draft)
  mtp_warmup_blocks  QWEN4_EXP_MTP_WARMUP_BLOCKS   NeuronModelRunnerV2 warmup_prefill / _build_prefill_synthetic_inputs
                                                   (the prefill warm-up row gets block IDs; host only)
  mtp_prefill_read   QWEN4_EXP_MTP_PREFILL_READ    verify_adapter.with_recurrent_read_page (an MTP prefill keeps the
                                                   host's recurrent read fields)
  qsa_verify_tkg     QWEN4_EXP_QSA_VERIFY_TKG      qsa_decode_multi.qsa_sparse_multi (attention on attention_tkg)
  state_pages_v2     QWEN4_EXP_STATE_PAGES_V2      v2._write_states / v2._prewarm_page_writes (the GDN state page
                                                   writes of a multi-token step in one NKI call per group)
  gdn_ckpt           QWEN4_EXP_GDN_CKPT            Qwen4ExpGatedDeltaNet._delta_rule (prefix-cache checkpoint
                                                   selected in the kernel) and Qwen4ExpSparseMoe._routed_kernels
                                                   (prefill router affinities of this rank only)
  moe_prefill        QWEN4_EXP_MOE_PREFILL         kernels.moe_cte_dynamic.moe_cte_dynamic (prefill FP8 MoE kernel
                                                   with the scheduling changes)
  hc_feature_split   QWEN4_EXP_HC_FEATURE_SPLIT    Qwen4ExpGatedResidual._split_local (prefill HC read, feature
                                                   split for <= 128 rows per rank)
  qsa_select_width   QWEN4_EXP_QSA_SELECT_WIDTH    qsa_prefill_v2.select_blocks (per-tile width; needs
                                                   qsa_prefill_v2)
  prefill_sp         QWEN4_EXP_PREFILL_SP          Qwen4ExpDecoderLayer.forward, layers._hcs_tag, layers.all_reduce
                                                   (sequence-parallel residual streams in the target prefill)
  prefill_wio        QWEN4_EXP_PREFILL_WIO         layers._WEIGHTS_IN_OUT_MAX_T (prefill projections read the
                                                   [in, out] weight copies)
  wio_free           QWEN4_EXP_WIO_FREE            Qwen4ExpForCausalLM / Qwen4ExpMTP.load_weights (free the [out, in]
                                                   originals that no step reads; needs prefill_wio)
  ple_device         QWEN4_EXP_PLE_DEVICE          no attribute: model_bf16 calls ple_device.place below TP 32 (PLE
                                                   table on the device when its share per rank fits, else on the host;
                                                   "auto" default, "1" device, "0" host)
  guard_filter       QWEN4_EXP_GUARD_FILTER        vllm_neuron.envs.get_precompile_guard_filter_fn (drop the Dynamo
                                                   guards on the model's own state when the PLE table is on the host)
  ep_place           QWEN4_EXP_EP_PLACE            model_bf16._load_per_expert (static expert placement over the TP
                                                   ranks: the shipped table of the model and TP size; "0" off, or
                                                   <path>.npz:<key>)
"""

import importlib
import os

SWITCHES = {
    "qsa_prefill_v2": "QWEN4_EXP_QSA_PREFILL_V2",
    "qsa_decode_v2": "QWEN4_EXP_QSA_DECODE_V2",
    "qsa_decode_tkg": "QWEN4_EXP_QSA_DECODE_TKG",
    "zero_kv": "QWEN4_EXP_ZERO_KV",
    "pooled_keys": "QWEN4_EXP_POOLED_KEYS",
    "fast_topk": "QWEN4_EXP_FAST_TOPK",
    "qsa_decode_multi": "QWEN4_EXP_QSA_DECODE_MULTI",
    "mtp_warmup_blocks": "QWEN4_EXP_MTP_WARMUP_BLOCKS",
    "mtp_prefill_read": "QWEN4_EXP_MTP_PREFILL_READ",
    "qsa_verify_tkg": "QWEN4_EXP_QSA_VERIFY_TKG",
    "state_pages_v2": "QWEN4_EXP_STATE_PAGES_V2",
    "gdn_ckpt": "QWEN4_EXP_GDN_CKPT",
    "moe_prefill": "QWEN4_EXP_MOE_PREFILL",
    "hc_feature_split": "QWEN4_EXP_HC_FEATURE_SPLIT",
    "qsa_select_width": "QWEN4_EXP_QSA_SELECT_WIDTH",
    "prefill_sp": "QWEN4_EXP_PREFILL_SP",
    "prefill_wio": "QWEN4_EXP_PREFILL_WIO",
    "wio_free": "QWEN4_EXP_WIO_FREE",
    "ple_device": "QWEN4_EXP_PLE_DEVICE",
    "guard_filter": "QWEN4_EXP_GUARD_FILTER",
    "ep_place": "QWEN4_EXP_EP_PLACE",
}


def enabled(name: str) -> bool:
    return os.environ.get(SWITCHES[name], "1") != "0"


_STATE: dict[str, bool] = {}


def install() -> dict[str, bool]:
    """Import and install every lever whose switch is on, in the order of ``SWITCHES``. Runs once per process (a
    second call returns the first result: re-running the wrappers in order would drop the later ones)."""
    if not _STATE:
        for name in SWITCHES:
            _STATE[name] = bool(enabled(name) and importlib.import_module(f"{__package__}.{name}").install())
    return dict(_STATE)


def banner(state: dict[str, bool]) -> str:
    return " ".join(f"{k}={'on' if v else 'off'}" for k, v in state.items())
