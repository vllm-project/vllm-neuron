# Jina Embeddings v5 Text Nano (EuroBERT encoder)

This folder serves the text embedding model `jinaai/jina-embeddings-v5-text-nano`
with vLLM on AWS Trainium through the `vllm-neuron` plugin. The backbone is a
12-layer EuroBERT bidirectional encoder: RMSNorm, rotate-half RoPE, separate
Q/K/V/O projections without bias, and a SiLU gated MLP. It is a pooling model
(the hidden state of the last token, then L2 normalization), not a causal LM:
it has no LM head, no sampler and no decode phase. The registered architecture
is `JinaEmbeddingsV5Model`, the `architectures` value of the checkpoint.
`src/README.md` describes the implementation.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Differences from vLLM's own `JinaEmbeddingsV5Model`.** vLLM ships a class for
the same architecture string, and installing this folder replaces it in every
vLLM process. vLLM's class merges one of the checkpoint's four task LoRA
adapters (`retrieval` by default, or the task that
`--hf-overrides '{"jina_task": ...}'` selects) into the base weights when it
loads them. This implementation does not: it serves the **base encoder
weights**, and it logs a warning at load time that the adapters are not
applied. Its embeddings therefore match the checkpoint's `EuroBertModel`, not
the task embeddings of vLLM's class or of the model card's `encode()` and
sentence-transformers API. `jina_task` has no effect here. Use this folder
where the base encoder embeddings are what you want, or merge the adapter of
your task into the base weights before you serve them.

**License.** The checkpoint is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial
use). Check the model card before you use the weights.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder from the repository root:

```bash
pip install -e contrib/models/jina_embeddings_v5
```

`pyproject.toml` installs `src/` as the `jina_embeddings_v5_neuron` package,
and `src/plugin.py` is a `vllm.general_plugins` entry point that registers
`JinaEmbeddingsV5Model` in every vLLM process (the API server, the engine
core and each tensor-parallel worker), so `vllm serve` and `LLM(...)` find it
with no other setup. `pip uninstall vllm-neuron-contrib-jina-embeddings-v5`
removes the registration.

The configuration and the reference modeling files of the checkpoint are
remote code, so the commands below pass `--trust-remote-code`. The tested
setup is tensor parallelism 2 on one `trn2.48xlarge` at LNC 1 (2 of its 128
logical NeuronCores).

### Serve with the OpenAI-compatible server

```bash
vllm serve jinaai/jina-embeddings-v5-text-nano \
    --revision 8a7f00aac812071b69403df470f1038ec85f8925 \
    --runner pooling \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 1024 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --pooler-config '{"seq_pooling_type": "LAST", "use_activation": true}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [4]}}' \
    --host 127.0.0.1 --port 8000
```

Model-specific arguments:

- `--runner pooling`: the model has no LM head, and the factory rejects any
  other runner.
- `--no-enable-prefix-caching`, and `--max-num-batched-tokens` not smaller
  than `--max-model-len`: the attention is bidirectional, so a prompt cannot
  be split across steps. The model rejects prefix caching and chunked
  prefill.
- `--pooler-config`: the pooling of the checkpoint's `custom_st` module, the
  last token, then L2 normalization.
- `--dtype bfloat16`: `config.json` states `float32`, but the weights are
  BF16.
- `"logical_nc_config": 1`: the 0.32 default, set explicitly. At TP 2 the BF16
  weights are about 0.2 GB per rank.

Then request embeddings. The model card prefixes each input with `Query: ` or
`Document: `:

```bash
curl http://127.0.0.1:8000/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{
        "model": "jinaai/jina-embeddings-v5-text-nano",
        "input": ["Query: What is the color of the sky?",
                  "Document: The color of the sky is blue."]
    }'
```

### Offline inference with the Python API

With this folder installed, vLLM registers the architecture itself, so the
script needs no `register_model` call:

```python
from vllm import LLM
from vllm.config import PoolerConfig

llm = LLM(
    model="jinaai/jina-embeddings-v5-text-nano",
    revision="8a7f00aac812071b69403df470f1038ec85f8925",
    runner="pooling",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=1024,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    pooler_config=PoolerConfig(seq_pooling_type="LAST", use_activation=True),
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [4],
        },
    },
)

for output in llm.embed(["Query: What is the color of the sky?"]):
    print(len(output.outputs.embedding))  # 768
```

Without the `pip install`, register the factory yourself before you build the
engine: copy `src/` into your application as a package, then call
`ModelRegistry.register_model("JinaEmbeddingsV5Model", JinaEmbeddingsV5Model)`
with the class from its `factory` module (option 1 in
[contrib/README.md](../../README.md)). That registration reaches the engine
processes only under the default `fork` start method, and it does not reach
`vllm serve`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Device results pending (TP 2, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| BF16, base encoder weights | Implemented |
| Tensor parallelism | TP 2 is the tested degree. The code requires the head count and the intermediate size to divide by the TP degree |
| Input length | The tests use inputs of 1, 7 and 12 tokens, each padded to a 1,024-token prefill bucket. Longer inputs, up to the 1,024-token `--max-model-len` above or the checkpoint's 8,192, are untested |
| Task LoRA adapters | Not applied (see the note at the top) |
| Prefix caching, chunked prefill, FP8 KV cache, quantized checkpoints, attention / MLP / embedding data parallelism, decode context parallelism | Rejected by the code |

## Example Checkpoints

- <https://huggingface.co/jinaai/jina-embeddings-v5-text-nano> at revision
  `8a7f00aac812071b69403df470f1038ec85f8925`, which the tests pin. Set
  `JINA_V5_CHECKPOINT` to a local snapshot of that revision to skip the
  download.

Other checkpoints of the family are untested. The factory rejects the Qwen3
decoder checkpoints (`is_decoder=True`, for example
`jinaai/jina-embeddings-v5-text-small`), attention or MLP bias, an activation
other than SiLU, a quantized checkpoint, and a RoPE scaling that changes the
default frequencies.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, under
the module name `contrib_jina_embeddings_v5_src`, so they need neither the
repository root on `sys.path` nor the `pip install`. `test/jina_v5_test_utils.py`
holds the HF reference, the tiny random-weight checkpoint and the
`MPExecutor` loaders; `test/conftest.py` puts `test/` on `sys.path` and shuts
down the `MPExecutor` worker pool when the session ends. Every contrib folder
has a `test_model.py`, so run one model's tests per pytest invocation, or pass
`--import-mode=importlib`.

The HF reference is the checkpoint's own `EuroBertModel` (remote code, eager
attention) in FP32 (baseline) and BF16 (expected), with the pooling of the
checkpoint. Each comparison is three-way, as the
[module test guidelines](../../../docs/design/accuracy/module_test_guidelines.md)
describe.

### Integration test

`test/integration/test_model.py` serves the model offline through vLLM with
TP 2 at LNC 1 on one node (2 NeuronCores), with the engine settings of the
Usage section:

```bash
pytest contrib/models/jina_embeddings_v5/test/integration/test_model.py \
    -v -s --timeout=3600
```

It has three cases. `test_model_embeddings[1-1024]` and `[4-1024]` embed the
text prompts `The color of the sky is` and
`A short summary of the history of the printing press:` (7 and 12 tokens) at
`max_num_seqs` 1, and replicated to 4 inputs at `max_num_seqs` 4.
`test_single_token_embeddings` embeds four 1-token inputs: the empty string,
which tokenizes to the EOS token alone, and three random token IDs. Each input
runs as one prefill in the 1,024-token bucket. Each case asserts that vLLM ran
the token IDs of the HF tokenizer, that each embedding has unit L2 norm
(atol 1e-3), and `assert_pooling_close_three_way(task="embed", min_cos=0.99)`:
the cosine of every embedding against the FP32 reference is at least 0.99.

This is not the template's logit test, because an embedding model produces no
logits: `multi_prompt_logit_validation`, `max_logprobs=-1`,
`logprobs_mode="raw_logits"` and `on_device_sampling_config` have nothing to
act on. The cosine floor is the plugin's pooling metric.

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/jina_embeddings_v5/test/unit/ -v
```

The unit tests download only `config.json`, the remote code and the
safetensors header of the pinned revision (no weights), or read them from
`JINA_V5_CHECKPOINT`.

- `test_loading.py`: the registration contract (architecture string, plugin
  entry point, vLLM pooling-model protocol), the config mapping of the real
  `config.json` and the RoPE normalization, the rejection of unsupported
  configurations, and the weight coverage of the checkpoint (every tensor is
  mapped, with its shape and the BF16 dtype).
- `test_tiny_encoder.py`: a tiny random-weight checkpoint of the architecture
  (2 layers, hidden size 256, 4 query heads, with 4 or 2 KV heads) on 2 CPU
  ranks against the checkpoint's `EuroBertModel` on the same weights: the
  layer-0 attention and the full encoder in a padded bucket (inputs of 200,
  37 and 1 tokens), and the rejection of a decode-classified step.
- `test_tiny_e2e.py`: the same tiny checkpoint through the vLLM pooling
  pipeline (`LLM.embed`, TP 2, CPU, eager) against the HF reference.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 2, with the checkpoint at the pinned
revision. It runs the unit tests, the three integration test cases and a
serve smoke: the serve command under Usage, then one `/v1/embeddings` request
with `The capital of France is Paris.`, `Paris is the capital city of France.`
and `Bananas are yellow fruit.`, which checks that the embeddings are finite
and that the related pair has a higher cosine than the unrelated pair.

### Exceptions

- **No logit validation.** The model produces embeddings, not logits. The
  cosine floor of the integration test is its accuracy gate. No
  retrieval-quality evaluation (MTEB or similar) was run.
- **Base encoder only.** The task LoRA adapters are not applied; see the note
  at the top.
- **Untested:** inputs longer than 12 tokens, TP degrees other than 2, LNC 2,
  Trn3, any plugin version other than 0.32.0.1.3.0, throughput and latency.
- **Rejected by the code:** quantized checkpoints, the FP8 KV cache, prefix
  caching, chunked prefill, LoRA, speculative decoding, and attention, MLP or
  embedding data parallelism.
