# Amazon Ergo (Amazon-FMR/Ergo-mxfp8)

Serve the Amazon Ergo text model with vLLM on AWS Trainium through the
`vllm-neuron` plugin, from the MXFP8 checkpoint. Ergo is a 1.1T-parameter
mixture-of-experts decoder with 64 layers: 64 Q heads and 8 KV heads of
`head_dim` 128 with QK RMSNorm, three local layers (interleaved RoPE,
512-token sliding window) for every global layer (no RoPE, full attention),
sandwich norms with a learned residual mix, a dense ReLU^2 FFN in layer 0,
and in layers 1-63 a sigmoid top-8 router over 256 non-gated ReLU^2 experts
with a per-expert output RMSNorm, plus a shared expert. `src/README.md`
describes the implementation and the parallel layout.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

At LNC 2, Ergo needs the runner change tracked in
[#307](https://github.com/vllm-project/vllm-neuron/issues/307) (see
[Runner change](#runner-change)). Until the fix is in `main`, apply it to your
`vllm-neuron` checkout before you install it (see the top-level `README.md`),
then install this folder:

```bash
git fetch https://github.com/leesjpe/vllm-neuron.git swa-lnc-rounding
git cherry-pick FETCH_HEAD
pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .
pip install -e contrib/models/ergo
```

Skip the `git fetch` and `git cherry-pick` lines once your `vllm-neuron`
includes the #307 fix.

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers the `ergo` config class with `transformers.AutoConfig` and
`ErgoForCausalLM` with vLLM in every vLLM process. Serving needs no
`--trust-remote-code`.

The tested configuration is TP 64 at LNC 2 on one `trn2.48xlarge`. Each rank
holds 1 Q head, a copy of 1 of the 8 KV heads, and 4 of the 256 experts. The
expert weights stay in HBM as MXFP8 and are dequantized to BF16 inside the
graph; the MXFP8 weights take 17.71 GiB of the 24 GiB of HBM of each rank.
The BF16 checkpoint (2.22 TB) does not fit in one `trn2.48xlarge`.

### Serve with the OpenAI-compatible server

The first start reads about 1.17 TB of safetensors files and compiles the
graphs, which takes about 47-49 minutes (about 17 minutes with a warm Neuron
compile cache). Raise the timeouts and set the runtime LNC:

```bash
export NEURON_LOGICAL_NC_CONFIG=2 \
    VLLM_ENGINE_READY_TIMEOUT_S=14400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Amazon-FMR/Ergo-mxfp8 \
    --revision b6194d88041d5270a533cafe46c3855cdc378edb \
    --served-model-name ergo \
    --host 127.0.0.1 --port 8000 \
    --hf-overrides '{"quantization_config": {}}' \
    --tensor-parallel-size 64 \
    --max-model-len 16384 --max-num-seqs 32 --max-num-batched-tokens 1024 \
    --no-enable-prefix-caching --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.92 \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1, 8, 32]}}'
```

The model-specific arguments:

- `--hf-overrides '{"quantization_config": {}}'` is required. The model reads
  the MXFP8 expert weights itself; the factory rejects a config in which vLLM
  still sees a quantization method.
- `--tensor-parallel-size 64` with `"logical_nc_config": 2`: 24 GiB of HBM
  per rank. At LNC 1 (12 GiB per rank) the weights do not fit.
- `--max-num-batched-tokens 1024` with the prefill bucket `[1024]`: a prefill
  bucket of 4096 fails warmup with an HBM allocation failure once the KV cache
  is allocated. Longer prompts prefill in 1024-token chunks.
- `--kv-cache-dtype fp8` (e4m3, scale 1) or `auto` (BF16). With
  `--max-model-len 16384` and `--gpu-memory-utilization 0.92`, vLLM reports
  777,730 KV tokens with FP8 and 388,854 with BF16; the BF16 scheduler caps
  concurrency at 23.
- `--max-num-seqs 32` with the decode buckets `[1, 8, 32]`. With
  `--max-num-seqs 48` and a decode bucket of 48 the server starts, but the
  first decode at 47 concurrent requests fails with
  `nrt_tensor_allocate status=4` at `--gpu-memory-utilization 0.92`.
- `--host 127.0.0.1` keeps the server local.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "ergo", "prompt": "The capital of France is", "max_tokens": 32, "temperature": 0}'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Amazon-FMR/Ergo-mxfp8",
    revision="b6194d88041d5270a533cafe46c3855cdc378edb",
    hf_overrides={"quantization_config": {}},
    tensor_parallel_size=64,
    max_model_len=16384,
    max_num_seqs=32,
    max_num_batched_tokens=1024,
    kv_cache_dtype="fp8",
    enable_prefix_caching=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [1, 8, 32],
        },
    },
)
out = llm.generate(
    ["The capital of France is"], SamplingParams(temperature=0.0, max_tokens=32)
)
print(out[0].outputs[0].text)
```

### Runner change

The decode attention of the 48 local layers needs the trimmed sliding-window
block table to be a multiple of `lnc * 128` tokens. The runner rounded it to
a multiple of 128 only, which gives 640 tokens for a 512-token window with
`block_size` 32, and the decode graph failed to compile at LNC 2 with
`NCC_INKI016 ... bucket_len=640, min_multiple=256`, at every decode bucket.

The change that rounds the width to the sharded tile in
`neuron_model_runner.py` and `neuron_input_build.py` is tracked in
[#307](https://github.com/vllm-project/vllm-neuron/issues/307). The results
below were measured with that change applied, as in [Usage](#usage).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 64, LNC 2)          | Not tested       |

Everything outside the tested cell is untested, not known-broken.

Measured on one `trn2.48xlarge` with the serve command above (FP8 KV):
HumanEval pass@1 98.17% (164 problems x 1 sample, temperature 1.0,
top_p 0.99, up to 8,192 output tokens). Output throughput for 1,024 input /
128 output tokens: 1.32 tok/s at concurrency 1, 9.62 at 8, 32.22 at 32.

## Limitations and open work

This contribution targets functional serving; it is not performance-tuned.

- **MoE in torch.** The routed experts, the router and the shared expert run
  as torch ops, not as NKI kernels. `nkilib` `moe_cte` / `moe_block_tkg` (and
  the MLP kernels) take gate and up projections, while Ergo's experts are
  non-gated ReLU^2, and the kernels apply the affinity-weighted sum inside the
  kernel with no hook for Ergo's per-expert output RMSNorm. `nkilib`
  `core/router_topk` adds the bias to the logits rather than to the sigmoid
  scores used for selection.
- **MXFP8 dequantized every step.** Trn2 has no MX matmul path (the
  `nkilib` STATIC_MX path targets Trn3), so the expert weights are
  dequantized to BF16 in the graph on each forward pass.
- **Decode latency.** At concurrency 1 (1,024 input / 128 output tokens) the
  TPOT is about 755 ms; at concurrency 32 about 847 ms.
- **Not tested:** more than one node, Trn3, the BF16 and MXFP4 checkpoints,
  logit accuracy past the 512-token window, speculative decoding (rejected by
  the factory), prefill buckets above 1,024 tokens, and decode buckets above
  32 sequences.

## Example Checkpoints

- <https://huggingface.co/Amazon-FMR/Ergo-mxfp8/tree/b6194d88041d5270a533cafe46c3855cdc378edb>
  — the checkpoint that the tests use, at the pinned revision.

The BF16 and MXFP4 checkpoints are untested. The factory rejects a KV cache
dtype other than BF16 or FP8 e4m3, a visible quantization config, a
`head_dim` other than 128, tied embeddings, and speculative decoding.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`. Collect one contrib model per invocation, or pass
`--import-mode=importlib`.

- `test/unit/test_config.py` (CPU): the layer pattern, the config classes, the
  factory checks, the FP8 weight transform (below) and the RoPE layout
  permutation.
- `test/integration/test_model.py` (one `trn2.48xlarge`): builds a vLLM engine
  at TP 64, LNC 2 and a 1,024-token model length and validates the logits of
  two prompts with 16 generated tokens each, at batch 1 with the BF16 KV cache
  and at batch 8 with the FP8 KV cache. transformers 5.17 has no class for
  `ergo`, so the reference is the torch implementation in
  `test/ergo_reference.py`, passed to `get_cached_reference_goldens` as its
  `compute_fn`. For the FP8 KV case the BF16 reference pass stores K and V in
  FP8 (scale 1, clamped to ±240), as the engine does. Set
  `ERGO_CHECKPOINT_DIR` to a local snapshot of the pinned revision; without it
  the test downloads about 1.17 TB.

Results on one `trn2.48xlarge` (SDK 2.34):

| Case | Argmax divergence | Aggregate σ ratio (pass ≤ 1.0) | Result |
|---|---|---|---|
| Batch 1, BF16 KV | 0 | 0.975 | Passed |
| Batch 8, FP8 KV | 0 | 1.017 | Failed; marked `xfail` |

In both cases prompt 1 fails the per-token thresholds, at the generated
tokens around a year (tokens 9-10), where the CPU BF16 reference itself
differs from the FP32 reference by an L2 of up to 2.19. The cause of the
remaining FP8 excess over the reference is not identified. The serving
evaluation in the compatibility section (HumanEval) uses the FP8 KV cache.

The integration command uses `--timeout`, from `pytest-timeout`, which the
Neuron DLAMI vLLM environment does not include:

```bash
pip install pytest-timeout
pytest contrib/models/ergo/test/unit -v
NEURON_LOGICAL_NC_CONFIG=2 ERGO_CHECKPOINT_DIR=/path/to/snapshot \
    pytest contrib/models/ergo/test/integration/test_model.py -v -s --timeout=36000
```

### FP8 weight transform

The Trn2 compiler path reads FP8 bytes as e4m3 rather than e4m3fn, so an
e4m3fn byte with exponent 15 (|x| >= 256; 5.4-8.7% of the expert weights)
reads as inf or NaN. At load time the model halves every expert weight value
and adds 1 to its UE8M0 block scale. The dequantized weight is the same
(the lowest subnormal bit is rounded), and no value uses exponent 15.
