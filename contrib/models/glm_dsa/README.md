# GLM-5.3 (Text)

This folder serves [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3)
(`GlmMoeDsaForCausalLM`: MLA with DSA sparse attention, 256-expert MoE) with
vLLM on one `trn2.48xlarge` through the `vllm-neuron` plugin, text only, at up
to 32K context. See `src/README.md` for the architecture and the
feature-status card.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 (Neuron SDK 2.34) in your Neuron
environment, then install this folder:

```bash
pip install -e contrib/models/glm_dsa
```

The install registers `GlmMoeDsaForCausalLM` in every vLLM process through a
`vllm.general_plugins` entry point (`pyproject.toml`, `src/plugin.py`); it
replaces vLLM's own GPU class for the architecture.

### Convert the checkpoint (once)

The published checkpoint is FP8 with one scale per 128 x 128 tile, and Trn2's
fp8 range is 240, not 448. The converter requantises the routed experts to one
scale per output row (the 710 GiB that keeps the model on one instance),
dequantises every other fp8 weight to bf16, drops the MTP layer and marks
`config.json` with `neuron_quantization.format = fp8_row_experts`, which the
model requires:

```bash
python -m glm_dsa.convert_checkpoint \
    --src <dir>/GLM-5.3 --dst <dir>/GLM-5.3-neuron-fp8 --workers 24
```

### Serve with the OpenAI-compatible server

The model runs at TP64 on LNC 2. vLLM Neuron 0.32 defaults to LNC 1, so set
`logical_nc_config` explicitly:

```bash
# See "Known limitations" for these four.
export NEURON_COMPILE_SERVICE_WORKERS=6 TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=21600
export VLLM_NEURON_BARRIER_TIMEOUT=43200 NEURON_RT_EXEC_TIMEOUT=1200
vllm serve <dir>/GLM-5.3-neuron-fp8 \
    --tensor-parallel-size 64 --max-model-len 32768 \
    --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --gpu-memory-utilization 0.8 --no-enable-prefix-caching \
    --distributed-timeout-seconds 14400 \
    --additional-config '{"logical_nc_config": 2,
        "neuron_config": {"quantization": "bf16",
        "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4],
        "on_device_sampling_config": {"all_greedy": true}}}'
```

### Offline inference

Use the same arguments with `vllm.LLM(...)`; `test/integration/test_model.py`
is a complete example.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vllm-neuron 0.32.0.1.3.0) | 2.33 (vllm-neuron 0.29.0.1.2.0) |
| ---------------------- | ------------------------------- | ------------------------------- |
| Trn3                   | Not tested                      | Not tested                      |
| Trn2 (trn2.48xlarge)   | Working                         | Working                         |

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-5.3> (convert it first, see above)

## Testing

```bash
pip install -e contrib/models/glm_dsa
GLM_MODEL=<dir>/GLM-5.3-neuron-fp8 NEURON_COMPILE_SERVICE_WORKERS=6 \
    VLLM_NEURON_BARRIER_TIMEOUT=43200 NEURON_RT_EXEC_TIMEOUT=1200 \
    pytest contrib/models/glm_dsa/test/integration/test_model.py -v -s --timeout=7200
```

The test checks greedy generations of four prompts against recorded outputs
and a pass key retrieved from ~30K tokens. Logit validation against
transformers would need the whole model in fp32 on the host.

## Known limitations

* **Context is 32K.** The latent cache is replicated on every rank, so the KV
  capacity (~46K tokens at `--gpu-memory-utilization 0.8`) is per rank.
* **The DSA attention is dense attention masked to the selection**: exact, but
  its cost grows with the cache span, not with the 2048 keys it keeps.
* No MTP, no prefix caching, no mixed prefill/decode batches, no expert
  parallelism.
* **Compile memory and time.** Each `neuronx-cc` job on the 32K graphs takes
  40-50 GB of host memory, and the default number of compile-service workers
  (one per 4 vCPUs, 48 on a `trn2.48xlarge`) runs the host out of memory
  (`[F137] neuronx-cc was forcibly killed`). Cap it with
  `NEURON_COMPILE_SERVICE_WORKERS=6`. Ranks wait for the slowest compile in a
  barrier, so raise `VLLM_NEURON_BARRIER_TIMEOUT` (default 3600 s) for a cold
  compile, and `NEURON_RT_EXEC_TIMEOUT` for the first 64-rank executions. A 32K
  graph compiles for more than the NEFF cache lock's default 20 min
  (`TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=1200`); the waiting ranks then break the
  lock and compile the same graph again, so raise it.
