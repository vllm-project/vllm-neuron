# Kimi-K3 and Kimi-K3.1 (Moonshot AI)

This folder serves the text model of Moonshot AI's Kimi-K3 and Kimi-K3.1 with
vLLM through the `vllm-neuron` plugin. One config-driven implementation covers
both checkpoints:

| Checkpoint | Architecture string | Attention |
| --- | --- | --- |
| `moonshotai/Kimi-K3` | `KimiK3ForConditionalGeneration` (`model_type` `kimi_k3`) | 69 KDA linear-attention layers + 24 dense MLA layers |
| `moonshotai/Kimi-K3.1-Pro` | `KimiK31ForConditionalGeneration` (`model_type` `kimi_k31`) | same, plus a DSA indexer (top-2048) on every MLA layer |

Both have 93 layers, a latent MoE (896 MXFP4 experts, top-16, 2 shared experts,
SiTU), block attention residuals and a 163840 vocabulary. `src/README.md` has the
architecture, the cache design and the feature-status card.

> **Status:** CPU-validated (tiny configs and real-weight layers). On Trn3, two nodes
> (TP 128 / EP 128, Model Runner V2, vLLM-Neuron 0.32.0.1.4.0): the full 93-layer
> Kimi-K3 and Kimi-K3.1 compile and run with real weights; on the three
> integration-test prompts their 16 greedy tokens equal the FP32 CPU reference's
> (one Kimi-K3.1 prompt: the first 14). `vllm serve` smoke, long-prompt smoke and
> GSM8K (50/50) pass for both models, and so do `test_model_accuracy[1-2048]` for
> Kimi-K3 and `test_k31_sparse_accuracy`. `test_model_accuracy` fails for Kimi-K3
> `[4-2048]` and for Kimi-K3.1 `[1-2048]` and `[4-2048]` (logit error against the
> CPU goldens; see "Validation report" and "Exceptions").

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`.

## Usage

Install `vllm-neuron` in your Neuron environment, then install this folder as a
vLLM plugin (option 3 of `contrib/README.md`):

```bash
pip install -e contrib/models/kimi_k3
```

The `vllm.general_plugins` entry point (`src/plugin.py`) registers both
architectures in every vLLM process. vLLM ships its own GPU
`KimiK3ForConditionalGeneration`; this registration replaces it while the package
is installed.

Serve on Neuron Model Runner V2: set `VLLM_USE_V2_MODEL_RUNNER=1`. In vLLM-Neuron
0.32.0.1.4.0 a Mixture-of-Experts architecture registered outside vLLM Neuron
selects Model Runner V1 when the variable is unset (`docs/guides/features-guide.md`,
"Configurations that use MRv1"), and Model Runner V1 is being removed. The worker
log shows `Using the standalone V2 Neuron model runner.` when V2 is active.

Kimi-K3.1 has no config class in vLLM, so it needs `--trust-remote-code` (the
checkpoint's `configuration_kimi_k3.py`). The KDA state cache needs
`--block-size` to be a multiple of 16. When the 96 attention heads (MLA and KDA)
do not divide by the tensor-parallel size (TP 128 on two Trn3 nodes), the model pads
them with zero heads to a multiple of the TP size; a zero head adds exactly 0 to the
output (`test_padded_heads_equal_unpadded`).

### Serve with the OpenAI-compatible server

The full model needs two Trn3 nodes: one tensor-parallel group of 128 NeuronCores
(64 per node at LNC 2), with expert parallelism. Run on both nodes, with
`--node-rank 0` on the head (`HEAD_IP`, which also serves the API) and
`--node-rank 1 --headless` on the other:

```bash
export NEURON_LOGICAL_NC_CONFIG=2  # the MXFP4 MoE kernel runs at LNC2; vLLM-Neuron defaults to 1
export VLLM_USE_V2_MODEL_RUNNER=1
export MASTER_ADDR=HEAD_IP
vllm serve /path/to/Kimi-K3 \
    --trust-remote-code \
    --tensor-parallel-size 128 --enable-expert-parallel \
    --nnodes 2 --node-rank 0 --master-addr HEAD_IP --master-port 29611 \
    --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 256 \
    --block-size 128 --no-enable-prefix-caching --no-async-scheduling --host 127.0.0.1 --port 8300 \
    --hf-overrides '{"quantization_config": {}, "text_config": {"num_attention_heads": 128, "unpadded_num_attention_heads": 96}}' \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [256], "kv_segment_size_buckets": [512], "num_seqs_buckets": [1], "on_device_sampling_config": {"all_greedy": true}}}'
```

For Kimi-K3.1 use `/path/to/Kimi-K3.1-Pro`, `--max-model-len 4096` and a prefill
bucket of 128 (`--max-num-batched-tokens 128`, `"num_batched_tokens_buckets": [128]`).
The prefill buckets are the largest whose 93-layer prefill graph fits (see "Prefill
bucket" under Testing); a longer prompt prefills in several steps.

`text_config.num_attention_heads` 128 with `unpadded_num_attention_heads` 96 tells
vLLM the padded head count (vLLM requires the head count to divide by the TP size)
and the model the real one; the override must be nested under `text_config` (see
`src/README.md`, "Padded head count and vLLM").

Model Runner V2 splits a prompt longer than `--max-num-batched-tokens` over several
prefill steps only with segmented prefill, so set `kv_segment_size_buckets` (the
model reads its context from the cache and ignores the segment size). Without it a
long prompt stops the workers with `V2 runner invariant violated: received prefill
with num_computed>0 but no KV segment size`.

Multi-node uses vLLM's own launcher (`docs/guides/features-guide.md`, "Run vLLM
Neuron on multiple nodes"). In vLLM 0.32.0 the headless workers on node 1 do not exit
when the head shuts down (they wait on the broadcast queue,
`multiproc_executor.py`, `dequeue(indefinite=True)`); stop them after the head exits.

### Offline inference with the Python API

```python
import os

os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"  # before the engine is built

from vllm import LLM, SamplingParams

llm = LLM(
    model="/path/to/Kimi-K3",
    trust_remote_code=True,
    tensor_parallel_size=32,
    enable_expert_parallel=True,
    max_model_len=8192,
    block_size=128,
    hf_overrides={"quantization_config": {}},
)
out = llm.generate(["The capital of France is"], SamplingParams(temperature=0.0, max_tokens=32))
print(out[0].outputs[0].text)
```

Without the plugin install, register the factory before building `LLM(...)`
(option 1 of `contrib/README.md`, single process only):

```python
from vllm import ModelRegistry
from kimi_k3_neuron.factory import ARCHITECTURES, KimiK3ForConditionalGeneration

for arch in ARCHITECTURES:
    ModelRegistry.register_model(arch, KimiK3ForConditionalGeneration)
```

Supported settings: BF16 model, BF16 KV cache (`kv_cache_dtype=auto`), chunked
prefill, prefix caching (the runner requires `kv_segment_size_buckets` for it),
on-device sampling (Model Runner V2 requires it). Rejected: speculative decoding /
MTP, FP8 KV cache, multimodal inputs.

### MXFP4 experts

The release checkpoints store the routed experts as compressed-tensors
`mxfp4-pack-quantized`. The experts stay packed in HBM (uint8 E2M1 pairs plus E8M0
scales) and the graph dequantizes them to BF16 per layer (`e2m1_planes` in
`src/weight_loaders.py`; exact: an E2M1 value times a power of two). Packed, the
experts take about 1.45 TB in total (4.25 bits per value); as BF16 they would take 5.45 TB (5.56 TB for the
whole text model, from the release safetensors headers), more than two Trn3
UltraServer nodes hold.

On Neuron the routed experts run through nkilib's LNC2 blockwise MX MoE kernel with
SiTU (`nkilib.experimental.kimi_k3.situ_moe_kernel`, `bwmm_shard_on_block_mx`; wrapper
in `src/kernels.py`) for prefill and decode. The kernel quantizes the expert inputs to
MXFP8 (Kimi-K3 is trained with MXFP4 weights and MXFP8 activations). Without the
kernel, the in-graph dequant makes the compiled graphs much larger: at 4 layers
(TP 32) the prefill graph has 6,231,468 instructions against 216,818 with the kernel
(see "Current status"), too large for the 93-layer model. On CPU the experts use the
dense BF16 path.

Pass `--hf-overrides '{"quantization_config": {}}'` (`hf_overrides=` in the Python
API). It hides the checkpoint's top-level quantization config from vLLM's and the
platform's quantization checks (the GPT-OSS pattern); the model reads
`text_config.quantization_config` itself to keep the experts packed. No platform
change is needed.

## Compatibility Matrix

| Instance / SDK version | 2.34.1 (vLLM-Neuron 0.32.0.1.4.0) | 2.34 (vLLM-Neuron 0.32.0.1.3.0) | 2.33 (vLLM-Neuron 0.29.0.1.2.0) | 2.32 and earlier |
| --- | --- | --- | --- | --- |
| Trn3 (`trn3.48xlarge`, `NEURON_LOGICAL_NC_CONFIG=2`) | Full Kimi-K3 and Kimi-K3.1 on two nodes, TP 128 / EP 128, Model Runner V2 (see "Validation report"); both at 8 layers on one node, TP 32 / EP 32 | Kimi-K3 and Kimi-K3.1 real weights at 8 layers, one node, TP 32 / EP 32, Model Runner V1 | Real weights up to 32 layers, one node, TP 32 / EP 32, Model Runner V1 (see "Current status"); full model not tested | Not tested |
| Trn2 | Not tested | Not tested | Not tested | Not tested |
| CPU mode (`VLLM_NEURON_CPU_MODE=1`) | Tiny random configs, Model Runner V2 (see "Current status") | Tiny random configs (see "Current status") | Tiny random configs (see "Current status") | Not tested |

## Example Checkpoints

- <https://huggingface.co/moonshotai/Kimi-K3>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro>

The tests check the weight mapping against the tensor names of both release
`model.safetensors.index.json` files (count and SHA-256 recorded in
`test/unit/test_config_and_weights.py`).

## Testing

All CPU tests run in CPU mode. The HF reference is Moonshot's
`modeling_kimi_linear.py` from the Hugging Face repo, loaded from a local
directory (`KIMI_K3_HF_DIR`, the files of `moonshotai/Kimi-K3`); its fla Triton
kernels are replaced by fla's own torch references, so `fla-core` must be
installed (`pip install --no-deps fla-core==0.6.0`), and fla imports Triton (`pip install
--no-deps triton==3.7.1` where the image has none). Kimi-K3.1 tests also need
`KIMI_K31_HF_DIR` (the files of `moonshotai/Kimi-K3.1-Pro`, for its
`configuration_kimi_k3.py`). HF ships no Kimi-K3.1 modeling code: the indexer
reference (`kimi_test_utils.reference_index_selection`) is written from
upstream vLLM 0.35 (`vllm/models/kimi_k3/nvidia/dsa.py`).

```bash
export VLLM_NEURON_CPU_MODE=1 NEURON_LOGICAL_NC_CONFIG=2 KIMI_K3_HF_DIR=/path/to/Kimi-K3 KIMI_K31_HF_DIR=/path/to/Kimi-K3.1-Pro

# Unit: factory, KV spec, release checkpoint names, MXFP4 dequant and EP/TP loaders
pytest contrib/models/kimi_k3/test/unit/test_config_and_weights.py -v
# Module: KDA math vs fla, KDA / MLA / MoE / AttnRes vs HF, DSA selection vs reference
pytest contrib/models/kimi_k3/test/module -v
# Full model on MPExecutor ranks (TP 1/2, EP 2; prefill, chunked prefill, decode, prefix hit)
pytest contrib/models/kimi_k3/test/unit/test_tiny_model.py -v
# Through vLLM on Model Runner V2 (scheduler + runner + KV allocation), incl. prefix caching + chunked prefill
pytest contrib/models/kimi_k3/test/unit/test_vllm_e2e.py -v
# MoE kernel on the NKI CPU simulator (skipped without NKI_SIMULATOR=1)
NKI_SIMULATOR=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn3 pytest contrib/models/kimi_k3/test/unit/test_moe_situ_kernel.py -v
```

`test_release_header_shapes_and_dtypes` also needs `KIMI_K3_HEADERS`, a directory with
`Kimi-K3.json.gz` and `Kimi-K3.1-Pro.json.gz` (the safetensors headers of the release
shards); it skips without it.

The Trn3 accuracy test (`test/integration/test_model.py`) does the DeepSeek-V4
check: 16 greedy tokens per prompt, full-vocabulary raw logits, three ways (FP32
HF, BF16 HF and Neuron) with `multi_prompt_logit_validation`, asserting
`result.passed` and `pp_max_linf_1.5x` / `pp_max_l2_1.5x` for every prompt.

| Test | Checkpoint | Prompts | Model length | Batch |
|---|---|---|---|---|
| `test_model_accuracy` | `KIMI_K3_CHECKPOINT` (Kimi-K3 or Kimi-K3.1-Pro) | the DSV4 set: 6, 24 and 1,952-2,016 tokens | 2,048 | 1 and 4 |
| `test_k31_sparse_accuracy` | `KIMI_K31_CHECKPOINT` | one prompt of 3,968-4,080 tokens (the DSA top-2048 drops keys) | 4,096 (prefill bucket and KV segment 2,048) | 1 |
| `test_k31_sparse_path_matches_dense_on_short_prompts` | `KIMI_K31_CHECKPOINT` | two short prompts; no goldens | 2,048 vs 4,096 | 2 |

The goldens come from `test/kimi_k3_test_utils.py`, a CPU reference that does not
use `src/`: Moonshot's `modeling_kimi_linear.py` of `moonshotai/Kimi-K3`
(`KIMI_K3_HF_DIR`, pinned by SHA-256) with fla's torch references for its Triton
kernels, eager attention, and, for Kimi-K3.1 (which ships no modeling code), a DSA
indexer written from upstream vLLM 0.35 (`vllm/models/kimi_k3/nvidia/dsa.py`); the docstring of
`ReferenceDSAIndexer` cites each formula. The indexer does not apply the GPU
kernels' FP8 quantization of the index query and key. The whole model does not
fit in host memory (the MXFP4 experts alone are 1.45 TB; FP32 about 11 TB), so the
reference streams it: one decoder layer is built and loaded at a time, the routed
experts are dequantized on first use, and the hidden states and the per-layer
caches (MLA keys/values, KDA convolution and recurrent states, DSA index keys)
stay on the host. FP32 decodes greedily (all layers once per step); BF16 is
teacher-forced along the FP32 tokens in one pass over the layers.
`kimi_k3_test_utils.py validate` checks the streaming run against the same model
held in memory and run through `vllm_neuron.accuracy`'s
`generate_reference_logits` / `generate_teacher_forced_logits`; `coverage` checks
that every text key of either release maps onto the reference (Kimi-K3.1 = Kimi-K3
+ 120 indexer keys); `test/unit/test_reference_indexer.py` checks the indexer
against brute force.

The goldens are cached in `VLLM_NEURON_GOLDEN_CACHE_DIR` (key: model id, BF16, 16
tokens, the prompts and `kimi_k3_test_utils.golden_variant`); a miss computes them
inside the test. Precompute them on a host with the checkpoint, the HF files and
about 300 GB of free memory (CPU only, no NeuronCores):

```bash
pip install --no-deps fla-core==0.6.2 einops && pip install --no-deps triton==3.7.1
export VLLM_NEURON_GOLDEN_CACHE_DIR=/path/to/goldens KIMI_K3_HF_DIR=/path/to/Kimi-K3
python contrib/models/kimi_k3/test/kimi_k3_test_utils.py coverage --checkpoint /path/to/Kimi-K3.1-Pro
python contrib/models/kimi_k3/test/kimi_k3_test_utils.py validate --checkpoint /path/to/Kimi-K3 \
    --layers 4 --dtype float32 --out validate.json
# All cases of one model in one pass (Kimi-K3.1: the 2,048-token set and the sparse case)
python contrib/models/kimi_k3/test/kimi_k3_test_utils.py goldens --checkpoint /path/to/Kimi-K3 --out k3.pt
python contrib/models/kimi_k3/test/kimi_k3_test_utils.py goldens --checkpoint /path/to/Kimi-K3.1-Pro --out k31.pt
```

One node (TP 32):

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_GOLDEN_CACHE_DIR=/path/to/goldens \
KIMI_K3_CHECKPOINT=/path/to/Kimi-K3 KIMI_K31_CHECKPOINT=/path/to/Kimi-K3.1-Pro \
    pytest contrib/models/kimi_k3/test/integration/test_model.py -v -s --timeout=36000
```

Prefill bucket. Every case prefills in segments of a per-model bucket
(`PREFILL_BUCKETS` in `test_model.py`: Kimi-K3 256 tokens, Kimi-K3.1 128 tokens,
KV segment 512 for both; `KIMI_K3_BUCKET` and `KIMI_K3_KV_SEGMENT` override them,
and `KIMI_K31_SPARSE_BUCKET` overrides the sparse case's bucket). DSV4 prefills each
prompt in one 2,048-token step; here that prefill graph of the 93 layers would be far
larger than any graph we compiled. neuronx-cc stops a graph with too many instructions
with `NCC_EVRF007` ("The number of instructions generated exceeds the limit.",
<https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/error-codes/EVRF007.html>);
neither that page nor `neuronx-cc compile --help` gives the limit (the backend option
`--internal-max-instruction-limit`, default 0, overrides it). The largest prefill graph
compiled for this model is the 93-layer Kimi-K3 graph at bucket 256: 5,164,849
instructions, no compiler error (Kimi-K3.1 at bucket 128: 3,770,742). The table lists the prefill NEFF
instructions (the engine instruction streams, 64 bytes each) at TP 128 / EP 128, V2,
LNC 2, for the real checkpoints truncated to N layers. Kimi-K3 runs at
`max_model_len` 2048 and Kimi-K3.1 at 4096.

| Model, prefill bucket | 4 layers | 8 layers | 16 layers | 32 layers | 93 layers, estimated |
|---|---|---|---|---|---|
| Kimi-K3, 256 | 158,424 | 348,584 | 537,950 | 1,112,544 | 4.01M (measured: 5,164,849) |
| Kimi-K3, 512 | 180,322 | 394,923 | 542,728 | | 4.67M |
| Kimi-K3, 2048 | 411,256 | 920,256 | | | 11.7M |
| Kimi-K3.1, 128 | 123,669 | 261,312 | 555,477 | | 3.39M (measured: 3,770,742) |
| Kimi-K3.1, 256 | 215,530 | 463,281 | 737,125 | | 5.51M |
| Kimi-K3.1, 512 | 289,720 | 613,970 | | | 7.50M |
| Kimi-K3.1, 2048 | 1,017,272 | 2,055,468 | | | 24.1M |

The counts do not grow linearly with depth: for Kimi-K3 at bucket 256, a block of
4 layers (3 KDA, 1 MLA, 4 MoE) adds 190,160 instructions from 4 to 8 layers, 94,683
per 4 layers from 8 to 16, and 143,649 per 4 layers from 16 to 32. The estimate takes
the deepest measured point and adds the largest per-block step for the remaining
layers; the buckets in use are the largest whose estimate stays under 4.5M. The
estimate is low: the measured 93-layer graphs are 29% (Kimi-K3) and 11% (Kimi-K3.1)
above it.
Decode is not a constraint (at most about 1.3M estimated for both models).
Other ways to fit a larger bucket, not used: compiling groups of decoder layers as
separate graphs (Model Runner V2's `uses_explicit_neuron_compile_regions` /
`prepare_neuron_compile_regions` hook, `neuron_model_runner_v2.py`, which the runner
marks temporary and which no model uses), or a lower optimization level.

Two nodes (TP 128, one TP group): run the same command on both nodes with the
multi-node variables; rank 0 runs the tests against the goldens, rank 1 serves its
workers headless for each engine the tests build (so both nodes must select the
same tests in the same order). TP 128 does not divide the 96 heads, so the test
passes the padded head count (`hf_overrides.text_config.num_attention_heads` 128,
`unpadded_num_attention_heads` 96).

```bash
# both nodes; KIMI_K3_NODE_RANK=0 on the head (HEAD_IP), 1 on the other
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_GOLDEN_CACHE_DIR=/path/to/goldens \
KIMI_K3_CHECKPOINT=/path/to/Kimi-K3 KIMI_K31_CHECKPOINT=/path/to/Kimi-K3.1-Pro \
KIMI_K3_TP=128 KIMI_K3_NNODES=2 KIMI_K3_NODE_RANK=0 KIMI_K3_MASTER_ADDR=HEAD_IP KIMI_K3_MASTER_PORT=29611 \
MASTER_ADDR=HEAD_IP \
    pytest contrib/models/kimi_k3/test/integration/test_model.py -v -s --timeout=36000
```

## Validation report

### vLLM Neuron 0.32.0.1.4.0 (2026-12-19)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04` (Neuron SDK 2.34.1, Python 3.14.6, libtorch-neuronx-lite 2.13.0.1.0.5225) | 2 × `trn3.48xlarge` (kernel 7.0.0-1014-aws) | 2 (`NEURON_LOGICAL_NC_CONFIG=2`) | 128 (64 per node), with EP 128 | 0.32.0 | 0.32.0.1.4.0 | 2.13.0+cpu | 5.19.0 | 2.29.40821.0+49bd17bc |

Model Runner V2 (`VLLM_USE_V2_MODEL_RUNNER=1`), one compiled graph per bucket, no
debug mode, heads padded 96 -> 128. Checkpoints: `moonshotai/Kimi-K3` at revision
`f831ab66814297da540d832a5235f8e904f29d06` and `moonshotai/Kimi-K3.1-Pro` at
`d9e99b0792a5e93b78ea9bea62a68167e36ddd9e`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit and module tests, `test/unit/` `test/module/` | `VLLM_NEURON_CPU_MODE=1 NEURON_LOGICAL_NC_CONFIG=2`, in the image above | 86 passed, 0 failed, 19 skipped (the NKI-simulator kernel tests) |
| MoE kernel on the NKI CPU simulator, `test_moe_situ_kernel.py` | `NKI_SIMULATOR=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn3` | 26 passed |
| Full Kimi-K3, greedy decode | TP 128 / EP 128, BF16, batch 1, model length 2,048, prefill bucket 256, KV segment 512, the 3 prompts of `test_model_accuracy` (6, 24 and 2,007 tokens) × 16 tokens | Ran: compile and run 1,074 s; finite logits; outputs below |
| Full Kimi-K3.1, greedy decode | TP 128 / EP 128, model length 2,048, prefill bucket 128, KV segment 512, the same prompts | Ran: compile and run 1,022 s; finite logits; outputs below |
| `test_model_accuracy[1-2048]`, Kimi-K3 | TP 128 / EP 128, BF16, batch 1, model length 2,048, prefill bucket 256, KV segment 512, the 3 prompts × 16 greedy tokens, against the CPU goldens | PASSED (σ-ratio 0.9173; 1/3 prompts within the two-way bounds), 783 s |
| `test_model_accuracy[4-2048]`, Kimi-K3 | The same, batch 4 (each prompt in all 4 rows) | FAILED: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/3 (prompt 1, generated token 10, see "Exceptions"); σ-ratio 1.0508 |
| `test_model_accuracy[1-2048]`, Kimi-K3.1 | Batch 1, model length 2,048, prefill bucket 128, KV segment 512 | FAILED: σ-ratio 1.1017, `agg_bc` FAIL, 1/3 prompts within the two-way bounds (the per-prompt checks 3/3) |
| `test_model_accuracy[4-2048]`, Kimi-K3.1 | The same, batch 4 | FAILED: σ-ratio 1.0876, `agg_bc` FAIL, `pp_max_linf_1.5x` 2/3 |
| `test_k31_sparse_accuracy`, Kimi-K3.1 | Model length 4,096, prefill bucket 128, a 4,080-token prompt (the top-2,048 selection runs), batch 1 | PASSED (σ-ratio 0.9915, `agg_bc` PASS; the sparse-selection checks pass), 655 s |
| `vllm serve` smoke | The serve command under Usage (Kimi-K3; Kimi-K3.1 with model length 4,096 and bucket 128), `--host 127.0.0.1` | Passed, both models (3/3 prompts, 32 completion tokens each) |
| `vllm serve` long-prompt smoke | The same servers, a 1,783-token prompt (a synthetic ledger of 83 trade records and a request for a report), `max_tokens` 128, `temperature` 0, `ignore_eos` | Passed, both models: 1,783 prompt tokens, 128 completion tokens, `finish_reason` `length` |
| GSM8K | `/v1/completions`, greedy, 5-shot (the first 5 of `train`), the first 50 of `test`, `max_tokens` 320 | Kimi-K3: 50/50 (strict and flexible match); Kimi-K3.1: 50/50 |

Compiled graphs and memory of the full models:

| Model | Prefill graph (bucket) | Decode graph (1 sequence) | HBM per NeuronCore before the KV cache | Host peak, head node |
|---|---|---|---|---|
| Kimi-K3 | 5,164,849 instructions (256; NEFF `5af474f0`) | 679,366 (`e702b1ab`) | 22.16 GiB used, 13.84 GiB free | 295 GB |
| Kimi-K3.1 | 3,770,742 (128; `055b358b`) | 681,701 (`6e2856a5`) | 22.49 GiB used, 13.51 GiB free | 267 GB |

Full-model outputs (16 greedy tokens), and how many equal the greedy tokens of the
FP32 CPU reference (`fp32_tokens` of the cached goldens):

| Model | Prompt | Output | Min top-1/top-2 logit gap | Tokens = FP32 reference |
|---|---|---|---|---|
| Kimi-K3 | `The color of the sky is` (6 tokens) | `' blue because of the scattering of sunlight by the atmosphere. The atmosphere is made up'` | 0.125 | 16/16 |
| Kimi-K3 | genome (24 tokens) | `' This vast amount of information is organized into 23 pairs of chromosomes, with'` | 0.375 | 16/16 |
| Kimi-K3 | weather log (2,007 tokens), "Which station reported the lowest temperature?" | `' River Bend\nQuestion: Which station reported the highest temperature?\nAnswer: North Ridge'` | 0.25 | 16/16 |
| Kimi-K3.1 | sky | `' blue because the blue light is scattered more than the other colors. The blue light'` | 0.0 (a tie) | 16/16 |
| Kimi-K3.1 | genome | `' Within this vast genetic landscape, single nucleotide polymorphisms (SNPs)'` | 0.125 | 16/16 |
| Kimi-K3.1 | weather log | `' River Bend\nQuestion: Which station reported the highest temperature?\nAnswer: North Ridge'` | 0.375 | the first 14 |

The weather-log answer is correct: the log's lowest reading, -5, is at North Ridge and
at River Bend.

At 8 layers (real weights truncated), TP 128 on two nodes against the CPU reference on
the same code (teacher-forced on the device tokens): Kimi-K3 (16- and 300-token prompts,
bucket 256) picks the CPU reference's token at 5/5 comparable steps (TP 32: 4/5), with
per-step relative logit errors 0.022-0.092 (TP 32: 0.022-0.076); Kimi-K3.1 (1,500-,
3,000- and 4,000-token prompts, bucket 2,048, model length 4,096; the 3,000- and
4,000-token prompts run the top-2,048 selection) at 9/9, mean errors 0.043 (1,500
tokens; TP 32 0.034) and 0.010-0.013 (3,000 tokens; TP 32 0.033-0.036), finite logits
at 4,000 tokens.

#### Logit validation

Neuron against the CPU BF16 reference (two-way bounds); token is the generated token
(0 is the first). For `[4-2048]` the maxima are those the log reports for batch row 0.

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence |
|---|---|---|---|---|---|---|---|
| Kimi-K3 `[1-2048]` | 1/3, sky (6 tokens) | FAILED | 0.0356 at token 15 | 0.0469 at token 15 | 0.0682 at token 15 | 0.0795 at token 15 | none |
| Kimi-K3 `[1-2048]` | 2/3, genome (24 tokens) | PASSED | 0.0181 at token 4 | 0.0257 at token 0 | 0.0512 at token 0 | 0.0528 at token 0 | none |
| Kimi-K3 `[1-2048]` | 3/3, weather log (2,007 tokens) | FAILED | 0.0949 at token 12 | 0.1648 at token 12 | 0.1675 at token 12 | 0.2085 at token 12 | token 14 (Δ 0.25, teacher-forced) |
| Kimi-K3 `[4-2048]` | 1/3, sky | FAILED | 0.0573 at token 10 | 0.0761 at token 10 | 0.1024 at token 10 | 0.2416 at token 10 | none |
| Kimi-K3 `[4-2048]` | 2/3, genome | PASSED | 0.0206 at token 9 | 0.0346 at token 7 | 0.0512 at token 0 | 0.0528 at token 0 | none |
| Kimi-K3 `[4-2048]` | 3/3, weather log | FAILED | 0.0990 at token 12 | 0.1835 at token 14 | 0.1835 at token 14 | 0.2119 at token 12 | token 14 in all 4 rows (Δ 0.25) |
| Kimi-K3.1 `[1-2048]` | 1/3, sky | PASSED | 0.0116 at token 10 | 0.0232 at token 15 | 0.0334 at token 7 | 0.0383 at token 7 | none |
| Kimi-K3.1 `[1-2048]` | 2/3, genome | FAILED | 0.0135 at token 14 | 0.0637 at token 13 | 0.1037 at token 12 | 0.1037 at token 12 | none |
| Kimi-K3.1 `[1-2048]` | 3/3, weather log | FAILED | 0.0457 at token 6 | 0.0582 at token 4 | 0.0771 at token 14 | 0.0967 at token 0 | none |
| Kimi-K3.1 `[4-2048]` | 1/3, sky | PASSED | 0.0140 at token 3 | 0.0182 at token 12 | 0.0294 at token 12 | 0.0304 at token 1 | none |
| Kimi-K3.1 `[4-2048]` | 2/3, genome | FAILED | 0.0185 at token 11 | 0.0707 at token 13 | 0.1034 at token 12 | 0.1034 at token 12 | none |
| Kimi-K3.1 `[4-2048]` | 3/3, weather log | FAILED | 0.0500 at token 6 | 0.0777 at token 4 | 0.0868 at token 9 | 0.0967 at token 0 | none |
| Kimi-K3.1 sparse | 1/1, 4,080 tokens | FAILED | 0.0301 at token 15 | 0.1067 at token 0 | 0.1148 at token 0 | 0.1254 at token 0 | token 14 (Δ 0, teacher-forced) |

Aggregate: σ-ratio 0.9173 (Kimi-K3 `[1-2048]`, pass), 1.0508 (`[4-2048]`), 1.1017
and 1.0876 (Kimi-K3.1 `[1-2048]`, `[4-2048]`), 0.9915 (sparse, pass); `agg_bc` PASS only
in the sparse case.

Error against the FP32 reference, per prompt (max over the 16 generated tokens; batch
row 0 for `[4-2048]`):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| Kimi-K3 `[1-2048]` | 1/3 | 0.0765 | 0.0636 | 0.83x | 0.1165 | 0.1057 | 0.91x |
| Kimi-K3 `[1-2048]` | 2/3 | 0.0471 | 0.0284 | 0.60x | 0.0466 | 0.0399 | 0.86x |
| Kimi-K3 `[1-2048]` | 3/3 | 0.2666 | 0.2302 | 0.86x | 0.2864 | 0.2458 | 0.86x |
| Kimi-K3 `[4-2048]` | 1/3 | 0.0765 | 0.2386 | 3.12x | 0.1165 | 0.1901 | 1.63x |
| Kimi-K3 `[4-2048]` | 2/3 | 0.0471 | 0.0355 | 0.75x | 0.0466 | 0.0430 | 0.92x |
| Kimi-K3 `[4-2048]` | 3/3 | 0.2666 | 0.2255 | 0.85x | 0.2864 | 0.2469 | 0.86x |
| Kimi-K3.1 `[1-2048]` | 1/3 | 0.0295 | 0.0425 | 1.44x | 0.0285 | 0.0318 | 1.12x |
| Kimi-K3.1 `[1-2048]` | 2/3 | 0.0608 | 0.0531 | 0.87x | 0.0653 | 0.0692 | 1.06x |
| Kimi-K3.1 `[1-2048]` | 3/3 | 0.1072 | 0.1142 | 1.07x | 0.1607 | 0.1960 | 1.22x |
| Kimi-K3.1 `[4-2048]` | 1/3 | 0.0295 | 0.0471 | 1.60x | 0.0285 | 0.0324 | 1.14x |
| Kimi-K3.1 `[4-2048]` | 2/3 | 0.0608 | 0.0575 | 0.95x | 0.0653 | 0.0709 | 1.09x |
| Kimi-K3.1 `[4-2048]` | 3/3 | 0.1072 | 0.1032 | 0.96x | 0.1607 | 0.1600 | 1.00x |
| Kimi-K3.1 sparse | 1/1 | 0.9505 | 0.9313 | 0.98x | 0.9081 | 0.9035 | 0.99x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt; first
60 characters of each output as a Python string literal.

| Model | Prompt | Output |
|---|---|---|
| Kimi-K3 | `The capital of France is` | `' Paris. The city is known for its art, fashion, and culture.'` |
| Kimi-K3 | `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| Kimi-K3 | `def fibonacci(n):` | `' \n    if n == 0: \n        return 0 \n    elif n == 1: \n      '` |
| Kimi-K3.1 | `The capital of France is` | `' Paris. It is known for the Eiffel Tower and the Louvre Muse'` |
| Kimi-K3.1 | `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| Kimi-K3.1 | `def fibonacci(n):` | `' # 生成器函数 - 斐波那契\n    a, b, counter = 0, 1, 0\n    while True:\n'` (the whole output; the comment reads "generator function - Fibonacci") |

The long-prompt smoke checks lengths and the finish reason only; its completion starts
`' The ledger contains 83 trade records involving 8 commoditie'` (Kimi-K3, correct) and
`' The ledger contains 83 trade records involving 10 commoditi'` (Kimi-K3.1; the ledger
has 8).

### Exceptions

- Only TP 128 with EP 128 at LNC 2 on two Trn3 nodes ran the full model; TP 32 and
  TP 16 ran truncated checkpoints on one node only. Trn2 and LNC 1 are untested.
- Prefill runs in segments of 256 (Kimi-K3) or 128 (Kimi-K3.1) tokens; one-step
  prefill of 2,048 tokens is not compiled for the full model (see "Prefill bucket").
- On the full model, batch 1 and batch 4 (`test_model_accuracy`) and the serve tests
  ran; larger batches are untested.
- Kimi-K3 `test_model_accuracy[4-2048]` fails on one token: prompt 1, generated token 10.
  - Its logit error against the FP32 reference is 4.73x (L-inf) the BF16 CPU
    reference's own error.
  - At decode batch 1 the same token is at 1.28x, and in prefill of the same context
    at 0.99x.
  - It is deterministic and does not depend on the other batch rows: one real row and
    three padding rows give the same bits as four copies.
  - Decode graphs rebuilt with one part computed once per row, at batch 4:
    - the KDA input projections (q/k/v and the gate projections) per row: the token
      drops to 1.23x (decode cost 115.4 vs 114.5 ms per token);
    - the whole KDA block per row: 0.96x;
    - the MoE kernel, the MLA attention, the KDA state update or the KDA conv per row:
      still 4.7-4.8x.
  - Adding a second reader of the projection outputs also removes it.
  - On CPU, the KDA decode at batch 4 is bit-identical to 4 x batch 1 (BF16). On one
    NeuronCore, the projections alone and the whole KDA decode layer, compiled at
    batch 4 and batch 1, give bit-identical row-0 outputs.
  - So the batch-4 difference comes from how the full decode graph lowers the KDA
    input projections. It is not reproduced in isolation, and whether that lowering
    is wrong or only differently rounded is not settled.
  - No source change was made.
- Refused: speculative decoding and multi-token prediction, the FP8 KV cache,
  multimodal inputs.
- Untested on Neuron: prefix caching (CPU tests only), non-greedy sampling,
  asynchronous scheduling, the chat endpoint.
- Trn3 host observation: the Neuron runtime allocates 4 MB host DMA rings (order-10
  pages), several per NeuronCore process (64 per node here). With a large page cache
  (about 1.8 TB on a 2 TB host) the free order-10 blocks run out, and the runtime then
  fails at start with `TDRV:dmem_alloc_internal Failed to allocate HOST memory
  (4194304 bytes) ret=-12` ("Failed to create tx ring", `nrt_init Failed to initialize
  devices`); its `/proc/buddyinfo` dump shows 0 free order-10 blocks. Seen in ten
  launches (on both nodes; on the head once with 141 GB of host memory in use by
  processes). One launch started with 50 or more free order-10 blocks per NUMA node
  and still failed, so 50 is too few for 64 processes; compaction alone did not keep
  them free. Mitigation in our launch scripts, right before each launch: drop the
  page cache of our own checkpoint files only (`posix_fadvise(POSIX_FADV_DONTNEED)`
  on every file under the checkpoint directories; page cache about 1.5-1.7 TB to
  3-5 GB, free order-10 blocks to about 170,000-216,000), then, if `/proc/buddyinfo`
  still shows fewer than 500 free order-10 blocks on a NUMA node, run
  `echo 1 | sudo tee /proc/sys/vm/compact_memory` once; log `free -g` and
  `/proc/buddyinfo` before and after. No failure in the launches since. Cost: the
  weights are read from disk again, so the median weight load per worker rose from
  about 50 s to about 130 s.

### Investigated and rejected: FP32 tensor-parallel all-reduce

The row-parallel outputs (MLA and KDA `o_proj`, the dense and shared-expert MLP
`down_proj`) are BF16 partials summed over the 128 TP ranks in a BF16 all-reduce
(`src/layers.py` `all_reduce`; vLLM's `DeviceCommunicatorBase.all_reduce` runs in the
input dtype). The routed-expert sum is already reduced in FP32 (`src/moe.py`). A
scratch build upcast every BF16 partial to FP32 for the collective and cast the sum
back. Decode cost at 8 layers: +0.5% per token (within run-to-run noise); the compiled
graphs' engine instruction counts barely changed (-63 prefill, +23 decode).
`test_model_accuracy` at 93 layers, two nodes, TP 128, against the BF16-collective
build (same tests and tolerances):

| Case | BF16 all-reduce: sigma ratio, BC, result | FP32 all-reduce: sigma ratio, BC, result |
|---|---|---|
| Kimi-K3.1 `[1-2048]` | 1.1017, FAIL, failed | 1.0160, PASS, failed (`pp_max_linf_1.5x` 2/3: prompt 1, generated token 1, 2.53x) |
| Kimi-K3.1 `[4-2048]` | 1.0876, FAIL, failed | 1.0244, PASS, passed |
| Kimi-K3 `[1-2048]` | 0.9173, FAIL, passed | 1.0895, FAIL, failed |
| Kimi-K3 `[4-2048]` | 1.0508, FAIL, failed | not run |

It helps Kimi-K3.1 and breaks Kimi-K3 `[1-2048]` (prompt 3, generated token 14, 2.45x),
so it is not applied. The source keeps the BF16 all-reduce.

## Current status

Verified on CPU with `VLLM_NEURON_CPU_MODE=1 NEURON_LOGICAL_NC_CONFIG=2`, on the unpatched
tree with `hf_overrides={"quantization_config": {}}`, in the DLCs
`pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04`,
`0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` and
`0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04` (the last two with `triton==3.7.1`
added; on 0.32.0.1.4.0 the vLLM tests run on Model Runner V2):
`pytest contrib/models/kimi_k3/test/unit contrib/models/kimi_k3/test/module`
-> `57 passed, 19 skipped` in each (the skips are the NKI-simulator kernel tests; with
`NKI_SIMULATOR=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn3`, `test_moe_situ_kernel.py`
-> `26 passed`). Tiny random configs, the release layer mix and checkpoint layout:

- Full model on `MPExecutor` ranks against HF, TP 1 / TP 2 / EP 2, one prefill and
  chunked prefill (start mid-block and mid-chunk), decode, a prefix-cache-style start
  on shared blocks, a padded 4-row decode batch:
  - FP32 == FP32 HF (rtol / atol 2e-3) for Kimi-K3 and for Kimi-K3.1 on the DSA
    top-k path (top-16 over contexts up to 85 tokens).
  - BF16 three-way against FP32 / BF16 HF (every token routed to every expert, K3.1
    dense), passes.
- Through vLLM (scheduler, runner, KV allocation from `get_kv_spec`, the release
  `quantization_config`): Kimi-K3 and Kimi-K3.1 (`trust_remote_code`), and Kimi-K3
  with prefix caching + 64-token chunked prefill (a 96-token prefix-cache hit):
  generated-token logits three-way against HF.
- Module: KDA math == fla `naive_recurrent_kda`; KDA layer with the paged
  snapshots, MLA, latent MoE, AttnRes == HF; DSA selection == the torch indexer reference
  (`reference_index_selection`) except at fp32 near-ties.
- Unit: factory / KV spec / rejections; the mapping names exactly the language-model
  tensors of both release index files; MXFP4 dequant == compressed-tensors; EP/TP
  expert loaders.

Verified on the release checkpoints (moonshotai/Kimi-K3 and Kimi-K3.1-Pro, headers of
all 96 shards; tensors extracted header-only and compared on CPU in FP32):

- Every language-model tensor name, shape and dtype goes through its loader transform
  into the parameter (`test_release_header_shapes_and_dtypes`, `KIMI_K3_HEADERS`). One
  layout quirk: `self_attn.A_log` is stored `F32[128]` for 96 KDA heads; entries 96..127
  are zero, and the loader keeps the first 96.
- Real-weight layers against the HF modules on the same weights (a head subset: KDA
  heads 0-3 of layer 1, MLA heads 0-7 of layer 3; one TP rank's partial sum):
  KDA (T=70, and T=300 as 2 chunked prefills + 50 decode steps): rel. error <= 1.2e-6;
  MLA K3 (T=70, 300) <= 1.8e-7; MLA + DSA K3.1 with the full real indexer (T=70, and
  T=2100 as 512-token chunks + 4 decode steps, 52 rows on the top-2048 path) <= 5.3e-7;
  latent MoE of layer 1 (real router, shared experts, latent norm, and the 31 experts
  that 2 tokens hit, loaded from the real MXFP4 bytes by our loader) <= 1.2e-7.
- MXFP4 dequant on real bytes: 102 expert tensors (34 experts x w1/w2/w3) bit-exact
  against compressed-tensors (`unpack_fp4_from_uint8` x `decompress_mx_scale`) and
  sglang-neuron's `fp4_dequant`; E8M0 scales 112..122, no non-finite values.

Verified on Trn3 (`trn3.48xlarge`, LNC2, the 0.29.0.1.2.0 DLC unless noted), one node, TP 32 /
EP 32, real weights truncated to the first N layers, greedy decode of 8 tokens on a
16-token and a 300-token prompt, compared with CPU references on the same code
(teacher-forced on the device tokens):

- vLLM-Neuron 0.32.0.1.3.0 (DLC `0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
  `NEURON_LOGICAL_NC_CONFIG=2`): the 8-layer Kimi-K3 (16- and 300-token prompts) and
  Kimi-K3.1 (1500- and 3000-token prompts) runs give the same tokens as on 0.29.0.1.2.0,
  with logits within 0.7-0.9% (max per step); the errors against the CPU references
  below are unchanged. In CPU mode the same suite passes in both DLCs (57 passed).
- One compiled graph per bucket, no debug mode. Instruction counts below are the engine
  instruction streams of the NEFF (64 bytes per instruction), TP 32, prefill bucket 256
  tokens, decode 1 sequence, `max_model_len` 2048. With the MoE kernel, 4 layers compile
  in about 2 minutes to 216,818 prefill (NEFF `c74a7d50`) and 132,101 decode (`60290608`)
  instructions; with the in-graph dequant instead, 6,231,468 (`cc8ec633`) and 3,782,610
  (`24b708d0`). 16 layers with the kernel: 705,087 (`97a6c17c`) and 388,671
  (`9f1eca2c`).
- Numerics, dense MoE path, against an FP32 CPU reference: the device is as close to
  FP32 as the BF16 CPU reference is (mean per-step max logit error over 16 steps:
  4 layers 0.026 device vs 0.036 BF16 CPU; 8 layers 0.033 vs 0.040), with no
  systematic bias. Device and BF16 CPU differ from each other more than either does
  from FP32 (two independent BF16 errors); the gap grows smoothly with depth.
- 32 layers with the MoE kernel (same settings): 1,444,952 prefill (`0881c652`) and
  543,414 decode (`dca0d260`) instructions, about 7 minutes of compile; HBM 31.5 GB per NeuronCore (neuron-monitor, KV cache
  included: 219,136 tokens).
- MoE kernel, same inputs, 8 layers in the model (32 ranks, captured per-rank latent,
  affinities and kernel output of every MoE layer): within 0.018-0.032 (rel. norm) of
  the MXFP4 experts with the kernel's MXFP8 activation rounding in FP32
  (`test_moe_situ_kernel.py::_dense_mxfp8`), every row below 0.1, no dropped token.
- Block mapping: the device `build_blockwise_mapping` flow puts tokens in wrong slots
  when `min(128, T // 16)` does not divide 128 (T = 384, 768, 1536 measured);
  `kernels.mapping_safe_tokens` pads T to a power of two (multiples of 2048 above), and
  the kernel then matches `_dense_mxfp8` at T = 300, 384, 640, 768.
- Determinism: the same NEFF twice, and the same 32-rank CPU reference twice, give
  bit-identical logits.
- Routing sensitivity, 8 layers, 300-token prefill (identical inputs): the top-16
  expert set differs for 52-143 of 300 tokens per MoE layer between device (TP 32) and
  the BF16 CPU reference, and for 46-138 between the device at TP 32 and at TP 16;
  each by 1-3 near-tied experts. TP 16 picks a different first token on the 16-token
  prompt. Decoding the 16-token prompt alone or batched with the 300-token prompt
  (same NEFF) gives identical prefill logits and different decode logits, with the
  tokens diverging at step 5: 0.007 and 0.014 at steps 1-2 with the same top-16 sets,
  0.151 at step 3 where the set differs by 1-2 experts in MoE layers 5-7.
- Kimi-K3.1 (`Kimi-K3.1-Pro` truncated to 4 and 8 layers, DSA indexer on MLA layer 4
  and 8, top-2048), MoE kernel, TP 32, `max_model_len` 4096, prompts of 1500 and 3000
  tokens (the 3000-token prompt runs the top-2048 selection), against the BF16 CPU
  reference: mean per-step max logit error 0.052 / 0.051 (4 layers) and 0.033 / 0.044
  (8 layers); the device and CPU pick the same token at 8/8 steps, except 7/8 on the
  8-layer 3000-token prompt. On the unpatched platform (`hf_overrides` only) the
  device logits are bit-identical to runs with the earlier two-line platform patch.
- Forced routing, 8 layers: with the device's expert ids and weights forced into the
  CPU reference (`cpuref --force-routing`), the mean per-step max logit
  error over 16 steps drops from 0.070 to 0.017 (BF16) and from 0.056 to 0.016 (FP32
  with MXFP8 activations), flat over steps. The FP32 + MXFP8 reference then picks the
  device's token at all 16 steps; the BF16 one at 13, the other 3 being logit ties of
  one BF16 ulp (0.03125).

The full 93-layer model on two nodes (TP 128) is under "Validation report". Not
verified: Trn2, TP other than 16, 32 and 128.

## Remaining work

1. Full-model validation on two Trn3 nodes: the full Kimi-K3.1 run, including a
   > 2048-token prompt (DSA top-k path), the integration test against the goldens,
   the serve smoke and GSM8K (see "Validation report").
2. NKI kernels for KDA, MLA and the DSA indexer (performance; the torch ops are
   correct and compile), sequence-parallel prefill, absorbed MLA decode.
3. Promotion to `vllm_neuron/model/kimi_k3/` (imports are package-relative, so the
   move is a path change).
