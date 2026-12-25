# qwen4_exp (Qwen3.8-Flash-Next, hybrid linear / sparse attention MoE, text path)

vllm-neuron model implementation for `Qwen/Qwen3.8-Flash-Next` and its FP8 release (`model_type: qwen4_exp`,
architecture `Qwen4ExpForConditionalGeneration`, served on its text path; `Qwen4ExpMTP` is the MTP draft). The
model is a 48-layer hybrid decoder: gated DeltaNet ×3, then gated full attention with a block indexer ×1, repeated
12 times. Every layer has a 512-expert MoE. The model also has a 4-stream hyper-connection residual, an n-gram
per-layer embedding (PLE) and one MTP layer. The package runs on Model Runner V2.

The package also serves `Qwen/Qwen4-35B-A3B-FP8` (`model_type: qwen4_moe`, architecture
`Qwen4MoeForConditionalGeneration`): the same architecture with other sizes (40 layers, hidden size 2,048, 16
attention heads, 256 experts). Every size comes from the config, so the model code is the same.

## Module structure

| File | Purpose |
|------|---------|
| `__init__.py` | Package exports and `register()` (the `vllm.general_plugins` entry point). |
| `config.py` | HF → model config (layer pattern, DeltaNet / attention / indexer / MoE / hyper-connection / n-gram dimensions) and FP8 checkpoint detection. |
| `factory.py` | The registered model classes and the vLLM class hooks of the hybrid model. |
| `layers.py` | The model math, single rank, in PyTorch (also the CPU path), and the NKI kernel paths (each with its PyTorch fallback). |
| `model_bf16.py` | The decoder, the LM head, the weight loader (BF16 and FP8 checkpoints) and the options that the tensor-parallel degree selects at model construction. |
| `v2.py` | The Model Runner V2 interface: the KV / recurrent state cache specs, the state reads and writes, the forward of a runner step, and the MTP verify forward. |
| `mtp.py` | The MTP draft model (`Qwen4ExpMTP`): the checkpoint's one MTP layer on the hyper-connection streams. |
| `ngram.py` / `ngram_device.py` | The n-gram hash constants of each PLE layer, and the n-gram ids in the graph (int32 only, exact also where an engine computes in fp32). |
| `parallel.py` | The TP / EP layout over one TP group: attention and DeltaNet in attention groups of up to 8 ranks, experts and vocabulary rows over all ranks. |
| `ple_device.py` | Where the n-gram table goes below TP 32: a row-sharded model parameter (as at TP 32) when its share per rank fits, else host memory (`QWEN4_EXP_PLE_DEVICE`). |
| `ple_host.py` | The n-gram table in host memory, when `ple_device.py` puts it there. |
| `platform_compat.py` | Every runtime change of vLLM / vllm-neuron objects that the model needs until the core has them. Each change checks its target first and raises a clear error for another vllm-neuron version. |
| `prefill_ctx.py` | The bucket choice of the prefill context buckets for long context (`max_model_len > 32,768`; on by default, `QWEN4_EXP_PREFILL_CTX_V2`). The runner / worker wrappers are in `platform_compat.py`. |
| `state_layout.py` | Copies of private page-layout helpers of `vllm_neuron.functional.recurrent_state` (the state kernels use them). |
| `qwen4_moe.py` | The config classes of Qwen4-35B-A3B (`model_type: qwen4_moe`), which uses the same model code. |
| `levers.py` | Installs the speed-up modules below in a fixed order from `register()`, reads their switches and logs the `QWEN4_EXP_LEVERS` line. |
| `qsa_prefill_v2.py`, `qsa_select_width.py`, `qsa_decode_v2.py`, `qsa_decode_tkg.py`, `qsa_decode_multi.py`, `qsa_verify_tkg.py`, `pooled_keys.py`, `fast_topk.py`, `zero_kv.py` | The sparse-attention (QSA) speed-ups, one module for each switch (see [Switches](#switches)). |
| `mtp_warmup_blocks.py`, `mtp_prefill_read.py`, `state_pages_v2.py` | The MTP speed-ups and fixes. |
| `gdn_ckpt.py`, `moe_prefill.py`, `hc_feature_split.py`, `prefill_sp.py`, `prefill_wio.py`, `wio_free.py` | The prefill speed-ups. |
| `guard_filter.py` | The precompile guard filter when the n-gram table is in host memory (`QWEN4_EXP_GUARD_FILTER`). |
| `bucket_check.py` | Refuses, when the model loads, the prefill buckets that the blockwise MoE mapping of vllm-neuron gets wrong (change 14 of [Runtime changes](../../README.md#runtime-changes-to-vllm-neuron-that-this-package-applies); vllm-project/vllm-neuron#338). |
| `ep_place.py`, `placements/` | The static expert placement and its tables (`QWEN4_EXP_EP_PLACE`). |
| `kernels/` | The model's NKI kernels. |

## Switches

Every speed-up is on by default and has its own off switch, `QWEN4_EXP_<NAME>=0` (read when the package is imported).
A switch that a model or configuration does not reach has no effect. Each process logs one line
`QWEN4_EXP_LEVERS pid=<pid> <name>=on|off ...` with the state of every switch.

| Variable | Effect |
|---|---|
| `QWEN4_EXP_QSA_PREFILL_V2` | Sparse-attention (QSA) prefill: the block selection in one NKI kernel, and the attention with the mask built on chip. |
| `QWEN4_EXP_QSA_DECODE_V2` | QSA one-token decode: the indexer window and the block scores without the reads that grow with the decode bucket. |
| `QWEN4_EXP_QSA_DECODE_TKG` | QSA one-token decode: the attention core on nkilib `attention_tkg`. |
| `QWEN4_EXP_ZERO_KV` | Zeros the attention and indexer caches once before the model binds them (the `attention_tkg` paths read masked rows). |
| `QWEN4_EXP_POOLED_KEYS` | A side cache of pooled indexer keys, so that a decode step does not pool the whole key window again. |
| `QWEN4_EXP_FAST_TOPK` | A shorter QSA decode block top-k with the same output. |
| `QWEN4_EXP_QSA_DECODE_MULTI` | QSA steps of 2 to 4 tokens per request (MTP verify, the first pass of the MTP draft) without the full-window key gather and pooling of the prefill form. |
| `QWEN4_EXP_QSA_VERIFY_TKG` | The attention core of those steps on `attention_tkg` (needs `QWEN4_EXP_QSA_DECODE_MULTI`). |
| `QWEN4_EXP_MTP_WARMUP_BLOCKS` | MTP: the prefill warm-up request gets its own block IDs (change 13 of [Runtime changes](../../README.md#runtime-changes-to-vllm-neuron-that-this-package-applies)). |
| `QWEN4_EXP_MTP_PREFILL_READ` | MTP: the prefill keeps the recurrent read fields that the host computed (change 12). |
| `QWEN4_EXP_STATE_PAGES_V2` | MTP verify: the recurrent state page writes of all pools in one kernel call. |
| `QWEN4_EXP_GDN_CKPT` | Prefill: the prefix-cache checkpoint of the recurrent state selected in the delta-rule kernel, and the MoE router affinities without a scatter. |
| `QWEN4_EXP_MOE_PREFILL` | Prefill MoE: a copy of the FP8 MoE kernel with a different scheduling. |
| `QWEN4_EXP_HC_FEATURE_SPLIT` | Prefill hyper-connections: the two LNC programs split the features instead of the rows, for short steps. |
| `QWEN4_EXP_QSA_SELECT_WIDTH` | QSA prefill block selection on the used width of each tile only (needs `QWEN4_EXP_QSA_PREFILL_V2`). |
| `QWEN4_EXP_PREFILL_SP` | Prefill: sequence-parallel residual streams inside each attention group. |
| `QWEN4_EXP_PREFILL_WIO` | Prefill: the projections read the weight copies in [in, out] layout, as the decode kernels do. |
| `QWEN4_EXP_WIO_FREE` | Frees the [out, in] weight copies that no step reads then (needs `QWEN4_EXP_PREFILL_WIO`). |

The README describes `QWEN4_EXP_PLE_DEVICE` ([PLE table placement](../../README.md#ple-table-placement)),
`QWEN4_EXP_GUARD_FILTER` ([Guard filter](../../README.md#guard-filter-host-ple-table)) and `QWEN4_EXP_EP_PLACE`
([Expert placement](../../README.md#expert-placement)).

## Long-context variables

| Variable | Effect |
|---|---|
| `QWEN4_EXP_PREFILL_CTX_V2` | Prefill context buckets, for `max_model_len` above 32,768. A prefill step reads the attention block table at the width of the smallest context bucket that holds its positions, not at the full `max_model_len` width. On by default; `=0` turns it off. |
| `QWEN4_EXP_PREFILL_CTX_BUCKETS` | The bucket list of that feature (comma-separated, default `8192,20480`). |
| `QWEN4_EXP_QSA_DENSE_SHORT` | A dense form of the sparse attention for short prefill windows. On by default; `=0` turns it off. |
| `QWEN4_EXP_MTP_IDX_IN_TARGET` | The MTP draft's indexer cache in one KV cache group (with MTP only; without MTP it has no effect). On by default; `=0` turns it off. |
