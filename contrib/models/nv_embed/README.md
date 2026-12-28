# NV-Embed (NV-Embed-v2)

This folder serves the text embedding model `nvidia/NV-Embed-v2` with vLLM on
AWS Trainium through the `vllm-neuron` plugin. The model is a 32-layer
bidirectional Mistral backbone followed by a latent attention head (one
cross-attention block over 512 learned latents and a GEGLU feed forward), then
the mean over the tokens and L2 normalization. It returns one vector of 4096
values for each input. It is a pooling model, not a causal LM: it has no LM
head, no sampler and no decode phase. The registered architecture is
`NVEmbedModel`, the `architectures` value of the checkpoint; vLLM ships no
class for it. `src/README.md` describes the implementation.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**License.** The checkpoint is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial
use). Check the model card before you use the weights.

**Differences from the HF `encode()` of the model card.**

- `encode(prompts, instruction=...)` removes the instruction tokens from the
  mean (`is_mask_instruction`). The vLLM MEAN pooler takes the mean over every
  token of the input, so an input with an instruction prefix (the model card
  prefixes queries with `Instruct: ...\nQuery: `) gives a different embedding
  from `encode()`. The tests compare inputs without an instruction, the
  `encode()` path for passages.
- `encode()` appends the EOS token `</s>` to each text, and the tokenizer adds
  BOS only. To get the token IDs of `encode()`, append `</s>` to the text (the
  tokenizer encodes it as the EOS ID) or send token IDs that end with EOS (ID
  2), as the integration test does.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder from the repository root:

```bash
pip install -e contrib/models/nv_embed
```

`pyproject.toml` installs `src/` as the `nv_embed_neuron` package, and
`src/plugin.py` is a `vllm.general_plugins` entry point that registers
`NVEmbedModel` in every vLLM process (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` find it with no other
setup. `pip uninstall vllm-neuron-contrib-nv-embed` removes the registration.

The configuration of the checkpoint is remote code (`configuration_nvembed.py`),
so the commands below pass `--trust-remote-code`. The test setup is tensor
parallelism 8 on one `trn2.48xlarge` at LNC 1 (8 of its 128 logical
NeuronCores).

### Serve with the OpenAI-compatible server

```bash
vllm serve nvidia/NV-Embed-v2 \
    --revision 3fa59658547db50a1e8e3346cf057fd0c77ed6ef \
    --runner pooling \
    --trust-remote-code \
    --dtype float16 \
    --tensor-parallel-size 8 \
    --max-model-len 1024 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --pooler-config '{"seq_pooling_type": "MEAN", "use_activation": true}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [4]}}' \
    --host 127.0.0.1 --port 8000
```

Model-specific arguments:

- `--runner pooling`: the model has no LM head and needs a pooler config.
- `--no-enable-prefix-caching`, and `--max-num-batched-tokens` not smaller
  than `--max-model-len`: the attention is bidirectional, so a prompt cannot
  be split across steps. The factory rejects prefix caching and chunked
  prefill.
- `--no-async-scheduling`: the plugin's pooling path does not support
  asynchronous scheduling.
- `--pooler-config`: the pooling of the checkpoint, the mean over the tokens,
  then L2 normalization.
- `--dtype float16`: the dtype of the checkpoint. The model runs in it, and the
  factory rejects another `--dtype`.
- `"logical_nc_config": 1`: the 0.32 default, set explicitly. At TP 8 the FP16
  weights are about 2 GB per rank.

Then request embeddings. Each input ends with `</s>`, as in `encode()`:

```bash
curl http://127.0.0.1:8000/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/NV-Embed-v2",
        "input": ["The color of the sky is blue.</s>",
                  "A short summary of the history of the printing press.</s>"]
    }'
```

### Offline inference with the Python API

With this folder installed, vLLM registers the architecture itself, so the
script needs no `register_model` call:

```python
from vllm import LLM
from vllm.config import PoolerConfig

llm = LLM(
    model="nvidia/NV-Embed-v2",
    revision="3fa59658547db50a1e8e3346cf057fd0c77ed6ef",
    runner="pooling",
    trust_remote_code=True,
    dtype="float16",
    tensor_parallel_size=8,
    max_model_len=1024,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    pooler_config=PoolerConfig(seq_pooling_type="MEAN", use_activation=True),
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [4],
        },
    },
)

for output in llm.embed(["The color of the sky is blue.</s>"]):
    print(len(output.outputs.embedding))  # 4096
```

Without the `pip install`, register the factory yourself before you build the
engine: copy `src/` into your application as a package, then call
`ModelRegistry.register_model("NVEmbedModel", NVEmbedModel)` with the class
from its `factory` module (option 1 in [contrib/README.md](../../README.md)).
That registration reaches the engine processes only under the default `fork`
start method, and it does not reach `vllm serve`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Device results pending (TP 8, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| FP16 checkpoint | Implemented |
| Tensor parallelism | TP 8 is the tested degree. The factory requires the TP degree to divide the head count, the MLP and GEGLU intermediate sizes and the latent head dimension (see `src/README.md`) |
| Input length | The integration test uses inputs of 8 and 13 tokens, each padded to a 1,024-token prefill bucket. Longer inputs, up to the 1,024-token `--max-model-len` above or the checkpoint's 32,768, are untested |
| Instruction masking of `encode()` | Not implemented (see the note at the top) |
| Prefix caching, chunked prefill, FP8 KV cache, quantized checkpoints | Rejected by the code |

## Example Checkpoints

- <https://huggingface.co/nvidia/NV-Embed-v2> at revision
  `3fa59658547db50a1e8e3346cf057fd0c77ed6ef`, which the tests pin. Set
  `NV_EMBED_V2_CHECKPOINT` to a local snapshot of that revision to skip the
  download.

Other NV-Embed checkpoints are untested. The factory rejects a quantization
setting, a RoPE scaling, a backbone activation other than SiLU, and a latent
head whose `latent_dim` or `hidden_dim` differs from the backbone
`hidden_size`. `config.json` sets `sliding_window: 4096` for the backbone; the
HF code does not apply it, and neither does this model.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, under the
module name `contrib_nv_embed_src`, so they need neither the repository root on
`sys.path` nor the `pip install`. `test/nv_embed_test_utils.py` holds the
reference, the tiny random-weight checkpoint and the `MPExecutor` loaders;
`test/conftest.py` puts `test/` on `sys.path` and shuts down the `MPExecutor`
worker pool when the session ends. Every contrib folder has a `test_model.py`,
so run one model's tests per pytest invocation, or pass
`--import-mode=importlib`.

The HF remote code of the checkpoint does not run with the vLLM Neuron
0.32.0.1.3.0 image (it imports `datasets`, which the image does not install,
and calls `DynamicCache.from_legacy_cache`, which transformers 5.17 does not
have). The reference is therefore an independent torch transcription of
`modeling_nvembed.py` at the pinned revision, in `test/nv_embed_test_utils.py`:
the `encode()` path with no instruction, in FP32 (baseline) and FP16
(expected). Each comparison is three-way, as the
[module test guidelines](../../../docs/design/accuracy/module_test_guidelines.md)
describe.

### Integration test

`test/integration/test_model.py` serves the model offline through vLLM with
TP 8 at LNC 1 on one node (8 NeuronCores), with the engine settings of the
Usage section:

```bash
pytest contrib/models/nv_embed/test/integration/test_model.py \
    -v -s --timeout=10800
```

It has two cases. `test_model_accuracy[1-1024]` and `[4-1024]` embed the text
prompts `The color of the sky is` and
`A short summary of the history of the printing press:` (8 and 13 tokens with
BOS and EOS) at `max_num_seqs` 1, and replicated to 4 inputs at
`max_num_seqs` 4. Each input runs as one prefill in the 1,024-token bucket.
Each case asserts that vLLM ran the token IDs of the reference, that each
embedding has unit L2 norm (atol 1e-3), and
`assert_pooling_close_three_way(task="embed", min_cos=0.99)`: the cosine of
every embedding against the FP32 reference is at least 0.99. The reference
runs on the host CPU before the engine starts; the FP32 run holds the whole
checkpoint in memory (about 31 GB). `get_or_compute_goldens` caches the
reference embeddings in `VLLM_NEURON_GOLDEN_CACHE_DIR`.

This is not the template's logit test, because an embedding model produces no
logits: `multi_prompt_logit_validation`, `max_logprobs=-1`,
`logprobs_mode="raw_logits"` and `on_device_sampling_config` have nothing to
act on. The cosine floor is the plugin's pooling metric.

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nv_embed/test/unit/ -v
```

The unit tests download only the configs, `configuration_nvembed.py`, the
tokenizer, the weight index and the safetensors headers of the pinned revision
(no weights), or read them from `NV_EMBED_V2_CHECKPOINT`.

- `test_loading.py`: the registration contract (architecture string, plugin
  entry point, vLLM pooling-model protocol), the config mapping of the real
  `config.json` and of the remote-code config object, the tokenization of the
  `encode()` path, the rejection of unsupported configurations, the weight
  coverage of the checkpoint (every tensor is mapped, with its shape and the
  FP16 dtype, and TP 8 divides every sharded dimension), and the pinned
  revision.
- `test_latent_kernels.py`: the two latent attention NKI kernels in the NKI
  CPU simulator against their torch references (three shapes, one of them the
  TP 8 per-rank head slice of 512 with 512 latents), and the torch path for
  shapes outside the kernel limits.
- `test_tiny_model.py`: a tiny random-weight checkpoint of the architecture
  (2 layers, hidden size 256, 4 Q heads and 2 KV heads, 2 latent heads with a
  head dimension of 256, 128 latents) in `MPExecutor` CPU workers against the
  reference on the same weights: layer 0 and the latent head, the full model
  in a padded 128-token bucket (inputs of 2, 77 and 128 tokens, with a check
  that the -1 pad slots leave the KV cache blocks of the prompt and the last
  block unchanged), a decode-classified step of 1-token inputs, each at TP 1
  and TP 2, and the weight load at TP 2 and TP 4 (the shards and the folded
  latent keys and values).
- `test_tiny_e2e.py`: the same tiny checkpoint through the vLLM pooling
  pipeline (`LLM.embed`, TP 2, FP16, CPU, eager) against the reference, for
  inputs of 100, 37, 12, 2 and 1 tokens.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34) | One `trn2.48xlarge` | 1 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0 | 5.17.0 | 2.29.16866.0+afdc7c06 |

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests (`test/unit`) | `VLLM_NEURON_CPU_MODE=1`, CPU only, same image | 19 passed, 0 failed |
| `test_model_accuracy[1-1024]` | TP 8, LNC 1, 2 prompts, `max_num_seqs` 1 | Pending |
| `test_model_accuracy[4-1024]` | TP 8, LNC 1, 2 prompts replicated to 4, `max_num_seqs` 4 | Pending |
| `vllm serve` smoke | Flags under Usage | Pending |

#### Embedding validation

Pending. The table will give, for each case, the minimum and mean cosine of
the Neuron embeddings against the FP32 reference (floor 0.99) and the minimum
cosine of the FP16 reference against the FP32 reference (not gated).

#### Serve smoke

Pending. The serve command under Usage, then one `/v1/embeddings` request with
`The capital of France is Paris.`, `Paris is the capital city of France.` and
`Bananas are yellow fruit.`, which checks that the embeddings are finite
and that the related pair has a higher cosine than the unrelated pair.

### Exceptions

- **No logit validation.** The model produces embeddings, not logits. The
  cosine floor of the integration test is its accuracy gate. No
  retrieval-quality evaluation (MTEB or similar) was run.
- **Instruction masking.** The mean includes the instruction tokens of an
  instruction-prefixed input; see the note at the top.
- **Untested:** inputs longer than 13 tokens, TP degrees other than 8 on
  device, LNC 2, Trn3, any plugin version other than 0.32.0.1.3.0, throughput
  and latency. The decode-classified step of 1-token inputs ran on CPU only.
- **Rejected by the code:** quantized checkpoints, the FP8 KV cache, prefix
  caching, chunked prefill, and a `--dtype` other than FP16.
- **Not supported:** LoRA, speculative decoding.
