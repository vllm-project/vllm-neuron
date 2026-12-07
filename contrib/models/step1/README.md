# Contrib Model: Step1 (Step-Audio-EditX LLM, Text)

Serve the language model of
[stepfun-ai/Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX),
`Step1ForCausalLM` (`model_type: step1`), with vLLM on AWS Trainium2 through
the `vllm-neuron` plugin, in BF16. It is a 3B-parameter decoder: 32 layers,
hidden size 3072, grouped-query attention with 48 Q heads and 4 KV heads, a
square-root ALiBi position bias instead of RoPE, and an untied LM head over a
74,752-id vocabulary of text and audio tokens.

The model takes token IDs (text, or the audio token IDs of the
Step-Audio-EditX tokenizer) and generates token IDs. The audio tokenizer and
the audio decoder are not part of this folder, and the tests use text prompts
only. The plugin's attention kernels pass no bias, so the folder adds the bias
path of the NKI `attention_cte` kernel (`src/attention_bias_kernel.py`).
[src/README.md](src/README.md) describes the architecture, the attention path
and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

The code in this folder is Apache-2.0; the model card states that the code of
the Step-Audio-EditX repository is Apache 2.0 as well.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step1
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Step1ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own `Step1ForCausalLM`;
while this folder is installed, the registration replaces it.
`pip uninstall vllm-neuron-contrib-step1` removes the registration.

Both classes use the same ALiBi slopes. Unlike vLLM's class, this
implementation runs tensor parallelism only (no pipeline parallelism or EAGLE
drafts) and takes `input_ids` only (no `inputs_embeds`); Example Checkpoints
lists the configurations it rejects.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report:

```bash
vllm serve stepfun-ai/Step-Audio-EditX \
    --revision 5fe2f8a05c2353301ad47d3c1747b262115da138 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1}'
```

- `--trust-remote-code`: the Step1 config class is remote code of the
  checkpoint (`configuration_step1.py`); transformers has no `step1` model
  type.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: 8 logical
  NeuronCores at LNC 1, with 6 Q heads and 1 KV head per rank. LNC 1 is the
  default of vLLM Neuron 0.32.0.1.3.0; the explicit value keeps it when the
  environment presets `NEURON_LOGICAL_NC_CONFIG` to another degree.
- `--max-num-batched-tokens` equal to `--max-model-len`: Step1 has no
  segmented prefill (the plugin's segmented attention kernel has no bias
  input), so every prompt must prefill in one step and `src/factory.py`
  rejects a smaller value.
- `--no-enable-prefix-caching`: the plugin needs segmented prefill for prefix
  caching.
- `--no-async-scheduling`: the tested configuration.

The plugin's weight loader reads the `.safetensors` files of a Hub id from the
default branch; `--revision` pins only the config, the remote code and the
tokenizer. To pin the weights as well, download the revision and serve the
local directory:

```bash
hf download stepfun-ai/Step-Audio-EditX \
    --revision 5fe2f8a05c2353301ad47d3c1747b262115da138 \
    --include "*.json" "*.py" "*.safetensors" "tokenizer.model" \
    --local-dir /data/step-audio-editx
```

The repository also holds the audio decoder (`CosyVoice-300M-25Hz/`), which
this folder does not use.

`config.json` sets `max_seq_len` to 32,768, so vLLM accepts a
`--max-model-len` up to 32,768, but only 2,048 was tested. The prefill bias is
a dense `[heads, T, T]` tensor per rank, so its size grows with the square of
the prefill bucket.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/Step-Audio-EditX",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="stepfun-ai/Step-Audio-EditX",
    revision="5fe2f8a05c2353301ad47d3c1747b262115da138",
    trust_remote_code=True,
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={"logical_nc_config": 1},
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, call
`ModelRegistry.register_model("Step1ForCausalLM", <the factory class in src/>)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)), as `test/integration/test_model.py`
does. That registration reaches the engine-core and worker processes only
because they are forked from your process (the default). A process that misses
it resolves vLLM's own `Step1ForCausalLM`, which has no `from_configs`, and the
Neuron model runner fails. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and for
`vllm serve`, use the install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/Step-Audio-EditX> at revision
  `5fe2f8a05c2353301ad47d3c1747b262115da138`, the revision that the tests pin.

No other `step1` checkpoint was run. The factory rejects a
`quantization_config`, `attention_bias` or `mlp_bias` set to true, tied
embeddings, a checkpoint dtype other than BF16, a hidden size that does not
divide by the head count, a head count that does not divide by
`num_attention_groups`, and an engine whose prefill can span more than one
step (see the serve flags). The model rejects a TP degree that does not shard
the heads, the KV heads, the MLP and the vocabulary (for Step-Audio-EditX: 1,
2, 4, 8 and 16 are valid).

## Testing

The tests read the checkpoint from `STEP1_CHECKPOINT_PATH` (a local directory
of the pinned revision, see the download command above), or download the
pinned revision from the Hugging Face Hub. They reach the implementation
through `test/_local_src.py`, which loads `src/` by file location under the
module name `contrib_step1_src`, so they need neither the install nor the
repository root on `sys.path`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node with
the offline `LLM(...)` API and validates the raw logits of 16 greedy tokens
per prompt against a Hugging Face reference with
`multi_prompt_logit_validation`, at batch 1 and batch 4 with a 2,048-token
model length (one compile bucket per case):

```bash
STEP1_CHECKPOINT_PATH=/data/step-audio-editx \
    pytest contrib/models/step1/test/integration/test_model.py \
    -v -s --timeout=10800
```

- Prompts: `"The color of the sky is"` (7 tokens), `"A short summary of the
  history of the printing press:"` (12 tokens) and a 2,002-token ledger that
  the test builds from fixed word lists (it asserts 1,952 to 2,016 tokens).
  Step1's only position signal is the ALiBi bias of the query-key distance;
  the long prompt covers every distance up to 2,016, in all 16 query tiles of
  the 2,048-token prefill bucket and in the decode steps.
- The test asserts `result.passed` and one result per prompt, with the
  template's BF16 tolerance map (divergence `1e-5`; K5 0.03, K50 0.05, K1000
  0.08, all 0.09).
- The reference is the checkpoint's remote code (`modeling_step1.py`) on the
  CPU with eager attention: the remote classes do not declare SDPA support,
  and their attention module calls SDPA itself.
- The test decodes with `ignore_eos=True`, so every prompt gets all 16 tokens,
  as the reference does.

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (12 tests): the registration contract and the entry point,
  the config parse of the pinned `config.json`, the configurations that the
  factory rejects, the split-prefill engine check, and the valid TP degrees.
- `test_alibi.py` (8 tests): the ALiBi slopes against the formula of
  `modeling_step1.py`, and the prefill and decode biases.
- `test_attention_bias_kernel.py` (20 tests): the PyTorch path of
  `flash_attention_with_bias` against SDPA, the kernel eligibility rules, and
  the query group packing and LNC grid of the kernel path with a stand-in
  kernel.
- `test_tiny_model.py` (8 tests): on a tiny random checkpoint, `load_weights`
  and prefill plus batched decode against an independent transcription of the
  HF forward pass at TP 1, 2 and 4, and pad slots in prefill and decode.

`test_config.py` reads `config.json` from `STEP1_CHECKPOINT_PATH`, or
downloads that one file. The other unit tests need no checkpoint.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step1/test/unit/ -v
```

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `stepfun-ai/Step-Audio-EditX` at
`5fe2f8a05c2353301ad47d3c1747b262115da138`, read by the tests from a local
snapshot and by the server as the Hub id with `--revision`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, default native route | 48 passed |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, 3 prompts × 16 greedy tokens | PASSED, two-way validation 3/3 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, two-way validation 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/step1`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,855-token prompt, `max_tokens` 128, `temperature` 0, `ignore_eos` | Passed: 128 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` (7 tokens) | PASSED | 0.0105 at token 6 | 0.0105 at token 6 | 0.0124 at token 14 | 0.0107 at token 15 | 0.0000 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` (12 tokens) | PASSED | 0.0111 at token 0 | 0.0132 at token 7 | 0.0132 at token 7 | 0.0140 at token 3 | 0.0000 |
| `[1-2048]` | 3/3, 2,002-token ledger | PASSED | 0.0098 at token 0 | 0.0126 at token 13 | 0.0135 at token 1 | 0.0134 at token 1 | 0.0000 |
| `[4-2048]` | 1/3 | PASSED | 0.0091 at token 12 | 0.0098 at token 0 | 0.0098 at token 0 | 0.0103 at token 15 | 0.0000 |
| `[4-2048]` | 2/3 | PASSED | 0.0111 at token 0 | 0.0111 at token 0 | 0.0111 at token 0 | 0.0137 at token 0 | 0.0000 |
| `[4-2048]` | 3/3 | PASSED | 0.0134 at token 13 | 0.0160 at token 13 | 0.0160 at token 13 | 0.0160 at token 13 | 0.0000 |

Both cases pass on the per-prompt two-way check: 3/3 prompts are within
`TOL_MAP` against the CPU BF16 reference at every generated token (token 0 is
the first; in `[4-2048]` all 4 batch rows have the same maxima), with no
argmax divergence. The aggregate σ-ratio is 0.8361 (`[1-2048]`) and 0.8359
(`[4-2048]`) against 1.0, `agg_bc` fails in both cases, and
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |
| 1,855-token ledger of 45 trade records (`max_tokens` 128) | `'\nRecord 1: On day 126, the depot in Quito weighed 955 units '` |

The long-prompt smoke checks the lengths and the finish reason only; its
completion repeats records 1 to 3 of the prompt, then the start of record 4.

### Exceptions

- **Not tested on device:** TP other than 8 (TP 1, 2 and 4 run only in the CPU
  unit tests), LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Not tested:** model lengths above 2,048 (accepted up to 32,768), other batch
  sizes, speculative decoding, non-greedy sampling and asynchronous scheduling.
- **Single-step prefill:** prefix caching, chunked and segmented prefill are
  rejected at construction.
- **Not implemented:** quantized checkpoints, the FP8 KV cache, LoRA and
  pipeline parallelism.
- **Audio:** audio token prompts are accepted and not tested; the audio
  tokenizer and the audio decoder are not in this folder.
- **No dataset evaluation or performance figures.** The serve outputs are not
  checked against a reference; the `LLM(...)` example was not run as written.
