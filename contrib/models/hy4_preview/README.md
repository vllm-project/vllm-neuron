# Tencent Hy4-preview on Trn2

[`tencent/Hy4-preview`](https://huggingface.co/tencent/Hy4-preview)
(`HYV4ForCausalLM`, 770B total / 49B active) on one trn2.48xlarge, text only,
up to 32K context, on the default native PyTorch route. See `src/README.md` for
the architecture and how it is laid out on the device.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 (Neuron SDK 2.34), then this folder. The
install registers `HYV4ForCausalLM` in every vLLM process through a
`vllm.general_plugins` entry point (`pyproject.toml`, `src/plugin.py`):

```bash
pip install -e contrib/models/hy4_preview
```

Convert the checkpoint once (about 7 min with 24 workers on a trn2.48xlarge;
see "Why the checkpoint is converted"):

```bash
python contrib/models/hy4_preview/scripts/convert_mxfp8_to_neuron_fp8.py \
    --src <dir>/Hy4-preview-FP8 --dst <dir>/Hy4-preview-neuron-fp8 --workers 24
```

The model runs at TP=64 on LNC 2 (64 logical cores of 24 GB each): its weights
take ~15 GiB per rank, which does not fit an LNC 1 core. Set the environment
for the cold compile (see "Known limitations"):

```bash
export NEURON_COMPILE_SERVICE_WORKERS=6     # each neuronx-cc job takes 40-50 GB of host memory
export VLLM_NEURON_BARRIER_TIMEOUT=43200    # ranks wait for the cold compile in a barrier
export NEURON_RT_EXEC_TIMEOUT=1200          # the first 64-rank executions take more than 30 s
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=21600  # a 32K graph compiles for more than 20 min
```

### Serve with the OpenAI-compatible server

```bash
vllm serve <dir>/Hy4-preview-neuron-fp8 \
    --tensor-parallel-size 64 --max-model-len 32768 \
    --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --gpu-memory-utilization 0.8 --no-enable-prefix-caching \
    --distributed-timeout-seconds 43200 \
    --additional-config '{"logical_nc_config": 2,
        "neuron_config": {"quantization": "bf16",
        "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4],
        "on_device_sampling_config": {"all_greedy": true}}}'

curl http://localhost:8000/v1/completions -H "Content-Type: application/json" \
    -d '{"model": "<dir>/Hy4-preview-neuron-fp8", "prompt": "The capital of France is", "max_tokens": 32}'
```

### Offline inference

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="<dir>/Hy4-preview-neuron-fp8",
    tensor_parallel_size=64,
    max_model_len=32768,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    gpu_memory_utilization=0.8,
    enable_prefix_caching=False,
    distributed_timeout_seconds=43200,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "quantization": "bf16",
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [1, 4],
            "on_device_sampling_config": {"all_greedy": True},
        },
    },
)
print(llm.generate(["The capital of France is"], SamplingParams(max_tokens=32))[0].outputs[0].text)
```

## Compatibility Matrix

| Instance / SDK version | 2.34 (vllm-neuron 0.32.0.1.3.0) | earlier |
| ---------------------- | ------------------------------- | ---------- |
| Trn3                   | Not tested                      | Not tested |
| Trn2 (trn2.48xlarge)   | Working                         | Not tested |

## Example Checkpoints

- <https://huggingface.co/tencent/Hy4-preview-FP8> (ModelOpt MXFP8; convert it
  with `scripts/convert_mxfp8_to_neuron_fp8.py`)
- <https://huggingface.co/tencent/Hy4-preview> (BF16, 1.56 TB: does not fit one
  trn2.48xlarge)

## Testing

```bash
pip install -e contrib/models/hy4_preview
HY4_MODEL=<dir>/Hy4-preview-neuron-fp8 \
    pytest contrib/models/hy4_preview/test/integration/test_model.py -v -s --timeout=14400
```

The integration test checks greedy generations of four prompts against recorded
outputs and a pass key hidden at the start of ~30K tokens. Logit validation
against transformers is not used: the reference would need the 770B model in
fp32 on the host.

## Why the checkpoint is converted

The published `Hy4-preview-FP8` is ModelOpt **MXFP8** (one e8m0 exponent per 32
elements), which has no Trn2 kernel, and its values use the OCP e4m3fn range
(448) where Trn2's fp8 tops out at 240. The converter:

* requantises the **routed experts** to fp8 with one scale per output row inside
  the 240 range (`down_proj` is also stored transposed, so that a TP shard is a
  contiguous read). The requantisation error is a median 2.56%, max 2.70%
  relative (Frobenius), on top of the MXFP8 quantisation itself;
* dequantises **everything else** to bf16, which is lossless;
* replaces `quantization_config` in `config.json` with `neuron_quantization`,
  which the model checks for.

## Known limitations

* **Cost grows with the cache span, not with the prompt.** The DSA attention is
  dense attention masked to the 2048 selected keys, so every prefill chunk and
  every decode step reads the whole 32K span.
* **Context is 32K.** The latent cache is replicated on every rank, so the KV
  capacity (~40K tokens at `--gpu-memory-utilization 0.8`) is per rank.
* **Cold compile.** Each `neuronx-cc` job on the 32K graphs takes 40-50 GB of host
  memory, so more than `NEURON_COMPILE_SERVICE_WORKERS=6` parallel compiles run a
  2 TB host out of memory. A 32K graph also compiles for more than the NEFF cache
  lock's default 20 min (`TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=1200`); the waiting
  ranks then break the lock and compile the same graph again, so raise it.
* No MTP (the `mtp_layers.0` tensors are ignored), no prefix caching, no mixed
  prefill/decode batches, no disaggregated prefill/decode.
* The compile cache key does not cover this folder's source. After you edit
  `src/`, clear `$VLLM_CACHE_ROOT`.
