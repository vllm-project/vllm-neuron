# Phi-4-multimodal (Text)

Serve the text decoder of
[Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
(`Phi4MMForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The decoder is a dense Phi-3 style
model with about 3.8B parameters: 32 layers, hidden size 3072, 24 query and 8
KV heads of size 128, partial rotary embedding (96 of 128 dims) with LongRoPE
scaling, and a 200064-entry vocabulary with an LM head tied to the embedding.

This folder serves **text input only**. It loads the base weights of the
decoder and does not load the image encoder, the audio encoder or the vision
and speech LoRA adapters. `src/README.md` describes the implementation, the
kernels it uses and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/phi4mm
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Phi4MMForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup.

vLLM ships its own multimodal `Phi4MMForCausalLM`. While this folder is
installed, the Neuron text decoder replaces it for this architecture string.
The Neuron class implements neither vLLM's multimodal interface nor its LoRA
interface, so vLLM serves the checkpoint as a text-only model with the base
decoder weights, which is also what the HF model computes for text input.

### Serve with the OpenAI-compatible server

This is the command of the validated serve run:

```bash
vllm serve microsoft/Phi-4-multimodal-instruct \
    --revision 93f923e1a7727d1c4f446756212d9d3e8fcc5d81 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code` is required: `config.json` has `model_type` `phi4mm`,
  which the transformers of vLLM Neuron 0.32.0.1.3.0 does not ship, so vLLM
  reads the config through the configuration code of the checkpoint
  repository. The Neuron class does not use the remote modeling code.
- TP 8 puts 3 of the 24 query heads and 1 of the 8 KV heads on each rank.
  `"logical_nc_config": 1` is the default of vLLM Neuron 0.32.0.1.3.0; it is
  set explicitly because the environment can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The LongRoPE factor set is chosen once from `--max-model-len`, as vLLM's own
  LongRoPE embedding does: the short factors up to 4096
  (`original_max_position_embeddings`), the long factors above it.
- `--max-num-batched-tokens` equals the model length, so every prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  smaller value unless `kv_segment_size_buckets` is set, because a later
  prefill step would not read the earlier ones. Prefix caching needs
  segmented prefill, hence `--no-enable-prefix-caching`.
- `"all_greedy": true` makes the server sample greedily for every request.

The checkpoint declares a 262144-token sliding window and 131072 positions,
so the window never applies and the command needs no
`--disable-sliding-window`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-4-multimodal-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="microsoft/Phi-4-multimodal-instruct",
    revision="93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Phi4MMForCausalLM", Phi4MMForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/microsoft/Phi-4-multimodal-instruct> at revision
  `93f923e1a7727d1c4f446756212d9d3e8fcc5d81`, the revision that the tests and
  the commands above pin (BF16, about 11 GB with the encoders, MIT license).

Other checkpoints with this architecture string are untested.
`microsoft/Phi-4-mini-instruct` has the same decoder geometry but declares
`Phi3ForCausalLM` and stores unwrapped projection weights, so this folder
does not serve it.

The factory (`src/factory.py`) raises a `ValueError` for:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- `attention_bias`, `mlp_bias` or `lm_head_bias`, or a `hidden_act` other
  than `silu`;
- untied word embeddings;
- a `sliding_window` smaller than `max_position_embeddings`;
- a RoPE type other than `longrope` or the default;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model also refuses a TP size that does not divide the 24 query heads, the
8 KV heads (or a multiple of them), the 8192 MLP columns and the vocabulary
(the valid sizes are TP 1, 2, 4 and 8), and a partial rotary layout with an
odd number of rotary or pass-through dims. There is no pipeline parallelism.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its per-token logits against a HuggingFace reference. It
needs 8 NeuronCores of one `trn2.48xlarge`. It reads the checkpoint from
`PHI4MM_CHECKPOINT_PATH`, or downloads the weight, configuration and
tokenizer files of the pinned revision (about 11 GB):

```bash
PHI4MM_CHECKPOINT_PATH=/path/to/Phi-4-multimodal-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4mm/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, each prompt in every
batch row, 4096-token model length), and two prompts defined in the test
file, `"The color of the sky is"` (6 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens). It
validates 16 generated tokens per prompt with `multi_prompt_logit_validation`
(FP32 HF, BF16 HF and Neuron) and the template's BF16 tolerance map, and
asserts `result.passed`.

The HF reference is the transformers `Phi3ForCausalLM`, built from the text
fields of `config.json` and loaded with the base weights of the checkpoint
(`load_reference_model` in `test/phi4mm_test_utils.py`); the remote modeling
code of the checkpoint needs `peft`, which the vLLM Neuron image does not
install. The model scores 200064 ids and the tokenizer has 200029 tokens, so
the test requests the logits of all 200064 ids (`_full_vocab_generate_fn`) to
match the width of the reference.

The test does not need the `pip install`: it registers the factory itself
before it builds the engine, and vLLM's engine-core and worker processes
inherit that registration through the default `fork` start method. The test
fails early when `VLLM_WORKER_MULTIPROC_METHOD` names another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

These need no Neuron hardware. `test_checkpoint_mapping_coverage` reads the
pinned `model.safetensors.index.json` (about 200 KB); no other test downloads
anything:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4mm/test/unit/ -v --timeout=1800
```

- `test_loading.py`: the plugin entry point and vLLM's model protocol checks,
  the config parse, the factory checks, the LongRoPE factor selection, the TP
  size checks, the checkpoint mapping coverage at TP 8 (the only unread keys
  are the LoRA adapters and the encoders), the fused QKV and gate/up loaders
  at TP 1 to 8, and a TP 2 load of a tiny checkpoint through `load_weights`.
- `test_components.py`: the RoPE head permutation, the rotary tables against
  the transformers Phi3 rotary embedding for the short and the long factors,
  the meta-device build of the rotary module, and the float32-output MLP of
  `src/mlp_fp32_out.py` (kernel routing, the real nkilib kernel in the NKI
  simulator at the TP 8 shapes of one rank, and the float32 TP reduction).
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on a tiny
  checkpoint with the key layout of the real one (base weights under
  `base_layer`, nonzero LoRA tensors, an encoder tensor), with the raw logits
  of every vocabulary id checked against the reference loader of the
  integration test, for the short and the long LongRoPE factors, each through
  the NKI simulator and the torch fallbacks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_phi4mm_src`. `test/phi4mm_test_utils.py` holds the shared helpers
(the pinned config fields, checkpoint resolution, the HF reference and the
tiny checkpoint). `test/conftest.py` puts the `test/` directory on `sys.path`
and shuts down the plugin's `MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The component checks run in CPU
mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `microsoft/Phi-4-multimodal-instruct` at revision
`93f923e1a7727d1c4f446756212d9d3e8fcc5d81`. The integration test and the
server ran with `VLLM_NEURON_BACKEND=neuron_native` and
`NEURON_LOGICAL_NC_CONFIG=1`. Every worker logs `trn2, LNC 1`, 12.00 GiB of
HBM per logical NeuronCore and 1.04 GiB of model weights per rank, and vLLM
logs a KV cache of 217,024 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 66 passed, 0 failed, 0 skipped (`test_loading.py` 46, `test_components.py` 16, `test_tiny_e2e.py` 4) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, batch 1, model length 4,096, one 4,096-token prefill bucket, 2 prompts × 16 greedy tokens | PASSED (163.347 s) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (238.861 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/phi4mm` | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server, a 3,769-token prompt, `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 256 completion tokens, `finish_reason` `length`, 3.3 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0134 at token 6 | 0.0139 at token 3 | 0.0139 at token 3 | 0.0139 at token 3 | at token 11, Δ 0.0000 |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0137 at token 10 | 0.0137 at token 10 | 0.0186 at token 10 | 0.0186 at token 10 | none (max 0.0000) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0140 at token 3 | 0.0140 at token 3 | 0.0140 at token 3 | 0.0140 at token 3 | at token 11, Δ 0.0000, and token 15, Δ 0.5000, in each of the 4 rows |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0133 at token 7 | 0.0133 at token 7 | 0.0133 at token 7 | 0.0158 at token 7 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). Both cases pass `result.passed` on the per-prompt two-way check, not
on an aggregate rule: the aggregate σ-ratio (1.3738 in `[1-4096]`, 1.4576 in
`[4-4096]`) is above 1.0 and `agg_bc` is FAIL. At token 11 of prompt 1 the
Neuron token equals the FP32 token and the CPU BF16 argmax differs.

Informational, not asserted: the error against the FP32 reference, max over
the 16 generated tokens (batch row 0 for `[4-4096]`). `pp_max_linf_1.5x` is
2/2 and `pp_max_l2_1.5x` is 1/2 in both cases.

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0147 (token 8) | 0.0107 (token 8) | 0.73x | 0.0111 (token 8) | 0.0075 (token 3) | 0.68x |
| `[1-4096]` | 2/2 | 0.0108 (token 0) | 0.0148 (token 10) | 1.37x | 0.0058 (token 15) | 0.0179 (token 10) | 3.09x |
| `[4-4096]` | 1/2 | 0.0147 (token 8) | 0.0117 (tokens 4 and 8) | 0.80x | 0.0111 (token 8) | 0.0122 (token 3) | 1.10x |
| `[4-4096]` | 2/2 | 0.0108 (token 0) | 0.0112 (token 10) | 1.04x | 0.0058 (token 15) | 0.0129 (token 10) | 2.22x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output. The requests returned 23, 32 and 32
completion tokens. The smoke checks that each output is non-empty; it does
not compare the text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The Eiffel Tower is located in Paris. Therefore, the'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return "Input should be a positive'` |

One request with all 3 prompts at `max_tokens` 16 returned a prefix of the
single-request output for prompts 1 and 2; for prompt 3 it returned
`' \n    if n <= 1: \n        return n \n    else:'`.

The long-prompt smoke checks only the prompt length (at least 3,584 tokens)
and the completion length. Its completion starts with
`' The ledger above contains records of various transactions a'`.

### Exceptions

- **Image and audio input, and the vision and speech LoRA adapters:** not
  supported. The Neuron class serves text input with the base decoder only.
- **Untested parallelism and platforms:** TP sizes other than 8 on Neuron
  (TP 2 runs only in the CPU unit tests), LNC 2, more than one node, Trn3, and
  vLLM Neuron versions other than 0.32.0.1.3.0.
- **Accuracy beyond short prompts:** the logit test covers two prompts of 6
  and 11 tokens with 16 generated tokens each, batch sizes 1 and 4, and the
  same prompt in every batch row. The long-prompt smoke checks only token
  counts. Model lengths other than 4096 and the LongRoPE long factors are
  untested on Neuron (CPU unit tests only).
- **Untested features:** segmented prefill (`kv_segment_size_buckets`; the
  code path exists), prefix caching, speculative decoding, non-greedy
  sampling and asynchronous scheduling. Quantization and the FP8 KV cache are
  refused.
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written. The `[4-4096]` case builds `LLM(...)` with the same parallelism,
  length, batch, LNC and prefill-bucket arguments, from a local snapshot,
  with its own registration, `num_seqs_buckets: [4]` and the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **No accuracy-benchmark score and no performance figures.**
