# Qwen3.5 (dense, text)

This folder serves the dense Qwen3.5 checkpoints with vLLM on AWS Trainium
through the `vllm-neuron` plugin. Qwen3.5 is a hybrid decoder: three of every
four layers are gated DeltaNet (linear attention with a recurrent state), the
fourth is full attention. The model runs on Model Runner V2, which keeps the
DeltaNet states in its recurrent state cache. See `src/README.md` for the
architecture and the feature-status card.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen3_5
```

The install registers `Qwen3_5ForConditionalGeneration` in every vLLM process
through a `vllm.general_plugins` entry point (`pyproject.toml`,
`src/plugin.py`).

### Serve with the OpenAI-compatible server

```bash
vllm serve Qwen/Qwen3.5-2B \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --additional-config '{"neuron_config": {
        "num_seqs_buckets": [1, 4],
        "kv_segment_size_buckets": [2048],
        "num_batched_tokens_buckets": [2048]}}'
```

`kv_segment_size_buckets` turns on segmented (chunked) prefill, so prompts
longer than one 2048-token chunk are served. Without it a prompt must fit one
prefill bucket.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.5-2B",
    tensor_parallel_size=4,
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    limit_mm_per_prompt={"image": 0, "video": 0},
    additional_config={"neuron_config": {
        "num_seqs_buckets": [1, 4],
        "kv_segment_size_buckets": [2048],
        "num_batched_tokens_buckets": [2048],
    }},
)
print(llm.generate(["The capital of France is"],
                   SamplingParams(max_tokens=32, temperature=0.0))[0].outputs[0].text)
```

## Compatibility Matrix

| Instance | vLLM Neuron | Neuron SDK | Checkpoint | TP | Status |
|----------|-------------|------------|------------|----|--------|
| trn2.48xlarge | 0.32.0.1.3.0 | 2.34 | Qwen3.5-2B | 4 (LNC 1) | Working: greedy matches the HF FP32 reference on 6/6 short prompts (all tokens) and answers a 6993-token, 4-chunk needle prompt |

Other dense checkpoints (for example Qwen3.5-27B) use the same code but were
not tested with this version.

## Testing

```bash
pytest contrib/models/qwen3_5/test/integration/test_model.py -v -s
```

The test serves the model through vLLM and compares the logits against a
HuggingFace reference. `QWEN35_MODEL_PATH` and `QWEN35_TP` override the
checkpoint and the tensor-parallel size.

## Limits

- Text only. The vision tower of the checkpoint is not loaded.
- No prefix caching and no speculative decoding (MTP).
- The sparse `qwen3_5_moe` checkpoints are not supported.
