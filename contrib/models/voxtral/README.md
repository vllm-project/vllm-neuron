# Voxtral (text decoder, Voxtral-Mini-3B-2507)

Serve the text path of `mistralai/Voxtral-Mini-3B-2507` with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the BF16 text decoder and its
`lm_head`. The decoder is a dense Llama decoder with 30 layers, GQA attention
(32 Q heads, 8 KV heads, head_dim 128, so the Q width 4096 is larger than the
hidden size 3072), no attention or MLP bias, a SiLU gated MLP and 1D RoPE
with `rope_theta` 1e8. The audio encoder and the multimodal projector are not
implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/voxtral
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `VoxtralForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.

vLLM has its own `VoxtralForConditionalGeneration`, which takes audio and
text input; this registration replaces it while the package is installed.
The Neuron class takes text input only, so vLLM serves the checkpoint as a
text model. It reads the HF `config.json` and the text tensors of the two HF
safetensors shards that `model.safetensors.index.json` names, not the
Mistral-format `params.json` or `consolidated.safetensors`.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve mistralai/Voxtral-Mini-3B-2507 \
    --host 127.0.0.1 --port 8000 \
    --revision 3060fe34b35ba5d44202ce9ff3c097642914f8f3 \
    --config-format hf --tokenizer-mode mistral \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--config-format hf` reads the HF `config.json`, which the model needs;
  with the default `auto`, vLLM reads the Mistral-format `params.json`.
- `--tokenizer-mode mistral` reads `tekken.json`, the checkpoint's only
  tokenizer file, with `mistral_common`.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Unless segmented prefill is on (untested on a device), the
  factory rejects a smaller value: a later chunk would not see the earlier
  ones.
- `"logical_nc_config": 1` sets LNC 1 explicitly (the vLLM Neuron 0.32
  default), since a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`. The bucket lists compile one prefill size and
  one decode batch size.
- `--revision` pins the config and the tokenizer, but the weight loader
  downloads the safetensors files of a Hub id from the default branch. To
  serve the weights of the pinned revision, pass a local download of it as
  the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mistralai/Voxtral-Mini-3B-2507",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="mistralai/Voxtral-Mini-3B-2507",
    revision="3060fe34b35ba5d44202ce9ff3c097642914f8f3",
    config_format="hf",
    tokenizer_mode="mistral",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/mistralai/Voxtral-Mini-3B-2507/tree/3060fe34b35ba5d44202ce9ff3c097642914f8f3>
  — the only checkpoint with recorded runs. The tests pin revision
  `3060fe34b35ba5d44202ce9ff3c097642914f8f3`. The model card gives the
  Apache License 2.0.

No other Voxtral checkpoint was run. The config and the factory reject tied
embeddings, a sliding window, an activation other than SiLU, an attention
or MLP bias, a RoPE type other than `default`, a config without
`text_config`, a quantization other than BF16, an FP8 KV cache, an
`encoder_neuron_config`, and a TP degree that the Q heads, KV heads,
intermediate size or vocabulary cannot shard on.

## Testing

The integration test serves the model with `LLM(...)` at TP 8 and LNC 1 and
validates its per-token logits against the HF
`VoxtralForConditionalGeneration` reference on text input. It needs 8
NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/voxtral/test/integration/test_model.py \
    -v -s --timeout=7200
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 at a 2048-token model length, with two short prompts (7 and 12
tokens, the BOS token included) and 16 generated tokens each, compare the raw
logits with FP32 and BF16 HF references using the template's BF16 tolerance
map, and assert `result.passed` of `multi_prompt_logit_validation`.

The tests read the pinned checkpoint from `VOXTRAL_CHECKPOINT_PATH` (a local
snapshot) when it is set, and from the HuggingFace Hub otherwise. The
integration test registers the architecture itself, so it does not need the
`pip install`; the engine-core and worker processes inherit the registration
through the default `fork` start method, and the test fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/voxtral/test/unit -v --timeout=1800
```

- `test_registration.py`: the entry point, a lazy and repeatable
  `register()`, and vLLM's view of the factory as a text generation model.
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations, the TP head layout, and the factory's
  prefill and KV cache checks.
- `test_loading.py`: the weight mappings against the index and tensor shapes
  of the pinned revision, the index filter that skips
  `consolidated.safetensors`, the TP 8 weight-loader shards, the padding slot
  of the prefill KV write, and the revision and prompt lengths stated here.
- `test_tiny_e2e.py`: vLLM at TP 2 on a tiny random checkpoint with the
  tensor names, files and per-rank head layout of the 3B checkpoint. The
  logits of a 37-token prompt and 4 decode steps must match HF (FP32 and
  BF16, three-way), through the NKI kernels in the simulator and through the
  torch fallbacks.

This folder has no module tests. The tests load `src/` by file location
through `test/_local_src.py`, so they need neither the repository root on
`sys.path` nor a particular working directory. Collect one contrib model per
pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `mistralai/Voxtral-Mini-3B-2507` at revision
`3060fe34b35ba5d44202ce9ff3c097642914f8f3`: a local snapshot through
`VOXTRAL_CHECKPOINT_PATH` for the integration test, and the Hub id with
`--revision` for the server, whose weights come from the Hub's default
branch, which points at the pinned revision. `neuron-ls` reports a logical
NeuronCore config of 2 for the instance; the integration test and the server
ran with `NEURON_LOGICAL_NC_CONFIG=1` and `"logical_nc_config": 1`, and every
worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
0.93 GiB of model weights per rank. vLLM logs a KV cache of 231,520 tokens.
Both ran on the plugin's native route with the three timeouts under Usage,
and pytest ran the integration test with `--timeout=14400`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, `--timeout=1800` | 18 passed, 0 failed, 0 skipped (45.80 s): 6 in `test_config.py`, 7 in `test_loading.py`, 2 in `test_registration.py`, 3 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket and one decode bucket of 1, 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (207.125 s), 2/2 prompts within every `TOL_MAP` bound, no argmax divergence |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (243.273 s), 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any of the 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/voxtral` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,444-token prompt (a synthetic ledger of 46 trade records and a request for a report on it), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,444 prompt tokens, 512 completion tokens, `finish_reason` `length`, 2.8 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` (7 tokens) | PASSED | 0.0076 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` (12 tokens) | PASSED | 0.0081 at token 6 | 0.0081 at token 6 | 0.0081 at token 6 | 0.0087 at token 6 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0076 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0081 at token 6 | 0.0081 at token 6 | 0.0081 at token 6 | 0.0087 at token 6 | none |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first), and the per-row maxima are the same in all 4 rows of `[4-2048]`.

Both cases pass on the per-prompt two-way check, not on the aggregate score:
the aggregate σ-ratio is 1.0267 in both, above 1.0, and `agg_bc` is FAIL in
both (the cross-prompt Bhattacharyya coefficient is below 0.99 at 1 of the 16
generated tokens, 0.9816 at token 7). `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
are 2/2 in both cases. The test asserts only `result.passed`.

Error against the FP32 reference (max over the 16 generated tokens of batch
row 0; `[1-2048]` and `[4-2048]` give the same values):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0091 | 0.0079 | 0.87x | 0.0286 | 0.0286 | 1.00x |
| 2/2 | 0.0081 | 0.0098 | 1.21x | 0.0136 | 0.0143 | 1.05x |

Token by token, the largest ratios are 1.33x in L-inf and 1.30x in L2 (both
prompt 1, token 7).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One more
request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. The smoke checks that each request returns non-empty text; it does
not compare the text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' """Return the nth Fibonacci number""" if n == 0: return 0 i'` |

The long-prompt completion starts
`'+++++\n\n**Depot in Quito:**\n\n- On day 126, the depot weighed '`; that
smoke checks only the token counts and the finish reason.

### Model configuration

The architecture class is `VoxtralForConditionalGeneration` (`src/factory.py`
validates the config and builds the text decoder of `src/model.py`). The
tested configuration is BF16 at TP 8 and LNC 1 on one `trn2.48xlarge` (4 Q
heads and 1 KV head per rank, 8 of the instance's 128 logical NeuronCores), a
2048-token model length with each prompt prefilled in one step, one prefill
bucket and one decode bucket, and prefix caching off.

### Exceptions

- Audio input (the audio encoder and the projector) is not implemented.
- TP degrees other than 8 (the factory also accepts TP 1, 2, 4, 16 and 32),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0 are untested.
- Logit accuracy is validated only for the two short prompts (at most 28
  tokens); the long-prompt serve smoke checks token counts, not logits. Model
  lengths other than 2048 (every context above 2048) and batch sizes other
  than 1 and 4 are untested. The checkpoint's `max_position_embeddings` is
  131072.
- Only `/v1/completions` is exercised; the chat template and
  `/v1/chat/completions` are untested.
- Rejected: quantization other than BF16 and the FP8 KV cache. Untested:
  prefix caching, segmented (chunked) prefill on a device, prompt embeddings,
  decode context-length buckets, LoRA, speculative decoding, non-greedy
  on-device sampling, dataset evaluation, latency and throughput.
- The offline `LLM(...)` example was not run as written; the integration test
  builds an equivalent engine from a local snapshot, with its own
  registration, one decode bucket per case and the logit-capture arguments.
