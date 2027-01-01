# EmbeddingGemma

Serves [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m)
as a text embedding model with vLLM on AWS Trainium. The checkpoint's
architecture is `Gemma3TextModel` with bidirectional attention. See
[src/README.md](src/README.md) for the implementation.

## Usage

The checkpoint is gated: accept its license on Hugging Face first. From the
repository root:

```bash
pip install -e contrib/models/embedding_gemma

vllm serve google/embeddinggemma-300m \
    --runner pooling \
    --dtype bfloat16 \
    --max-model-len 2048 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --hf-overrides '{"matryoshka_dimensions": [768, 512, 256, 128]}'
```

```bash
curl http://127.0.0.1:8000/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{
        "model": "google/embeddinggemma-300m",
        "input": ["task: search result | query: What is Trainium?"],
        "dimensions": 256
    }'
```

`/v1/embeddings` does not add the model's task prompts, so put them in the input,
as above. vLLM's Cohere-compatible embed API adds them from `input_type`.
`--hf-overrides` is needed only for the `dimensions` field.

## Compatibility Matrix

| Instance | Neuron SDK | Status |
| --- | --- | --- |
| Trn2 | - | Not tested yet |
| Trn3 | - | Not tested yet |
| CPU mode | 2.34.1 (vLLM Neuron 0.32.0.1.4.0) | Accuracy test passed |

## Example Checkpoints

- <https://huggingface.co/google/embeddinggemma-300m>

## Testing

CPU tests, on a tiny random checkpoint (no download, no device):

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/embedding_gemma/test/unit -v
```

Accuracy test against Sentence Transformers, on Neuron. Set
`VLLM_NEURON_CPU_MODE=1` to run it without a device:

```bash
pip install sentence-transformers
pip install -e contrib/models/embedding_gemma
pytest contrib/models/embedding_gemma/test/integration/test_model.py -v -s
```

## Validation

CPU mode, BF16, checkpoint revision `57c266a740f537b4dc058e1b0cda161fd15afa75`.
Three inputs, the longest above the 257-token window limit. Worst cosine
against the FP32 Sentence Transformers reference (floor 0.99):

| Dimensions | This port (BF16) | Sentence Transformers (BF16) |
| --- | --- | --- |
| 768 | 0.999688 | 0.999802 |
| 256 | 0.999747 | 0.999826 |
