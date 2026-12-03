# IQuestCoder (Text)

Serve the 40B dense code model
[IQuest-Coder-V1-40B-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct)
(architecture `IQuestCoderForCausalLM`, `model_type: iquestcoder`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin, in BF16 with tensor
parallelism. IQuestCoder has the Llama decoder layout and weight names, so
`src/` is adapted from the BF16 path of the plugin's Llama3 model;
[src/README.md](src/README.md) describes the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/iquestcoder
```

The install adds `src/` as the package `iquestcoder_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`IQuestCoderForCausalLM` in every vLLM process (Option 3 in
[contrib/README.md](../../README.md)), so `vllm serve` and `LLM(...)` need no
other setup. vLLM has no class of its own for this architecture; without the
install it resolves the checkpoint's `auto_map` to its generic Transformers
backend.

The checkpoint ships its own config and tokenizer code (`auto_map`), so pass
`--trust-remote-code` (`trust_remote_code=True` offline). vLLM builds the
Neuron class from `src/` and does not import the checkpoint's modeling code.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. The first start compiles the
80-layer graphs, so raise the engine-start, per-graph compile and
model-execution timeouts:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve IQuestLab/IQuest-Coder-V1-40B-Instruct \
    --host 127.0.0.1 \
    --revision 265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The command sets `"logical_nc_config": 2`: vLLM Neuron 0.32.0.1.3.0 defaults
to LNC 1, where a rank has 12 GiB of HBM, and the BF16 weights are about
80 GB, which leaves little room for the KV cache at TP 8. At LNC 2 each rank
has 24 GiB. `--host 127.0.0.1` keeps the server local to the host; it listens on
port 8000.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "IQuestLab/IQuest-Coder-V1-40B-Instruct",
        "prompt": "def fibonacci(n):",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="IQuestLab/IQuest-Coder-V1-40B-Instruct",
    revision="265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["def fibonacci(n):"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Set the environment variables above for the first, compiling run. Without the
install, call `ModelRegistry.register_model("IQuestCoderForCausalLM", ...)`
with the factory from your copy of `src/` before you construct `LLM(...)`, as
`test/integration/test_model.py` does. That registration reaches the engine
core and the workers only when they are forked (the default for a Python
script); the `vllm` command line sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`, so
`vllm serve` needs the install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 2)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct> — the only
  checkpoint with recorded runs. The tests pin revision
  `265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206`.

Other `IQuestCoderForCausalLM` checkpoints are untested, and the Loop variants
(`IQuestLoopCoderForCausalLM`) are a different architecture that this folder
does not register. `src/config.py` rejects a checkpoint with attention or MLP
biases, `clip_qkv`, a sliding window, a RoPE type other than `default`, an
activation other than SiLU, `pretraining_tp` other than 1, quantized weights
or a dtype other than bfloat16.

## Testing

The tests read the checkpoint from `IQUESTCODER_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 80 GB), and the unit tests download only the metadata files
(config, weight index, tokenizer and remote code, about 1.5 MB).

The integration test serves the model through vLLM on Neuron at TP 8 and LNC 2
and validates its logits against a HuggingFace reference. It needs one
trn2.48xlarge:

```bash
IQUESTCODER_CHECKPOINT_PATH=/path/to/IQuest-Coder-V1-40B-Instruct \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestcoder/test/integration/test_model.py \
    -v -s --timeout=14400
```

It runs the two short prompts in the test file (6 and 11 tokens) at batch 1
and batch 4 (`[1-2048]`, `[4-2048]`), 16 greedy tokens each, with the serve
configuration above (`max_num_seqs` equal to the batch size), and compares
the raw logits over the full vocabulary with the template's bf16 tolerance
map. A first run computes the HuggingFace references on the host CPU, the
FP32 model (about 160 GB of host memory) and then the BF16 model (about
80 GB), and then compiles the graphs of each case. The test sets the three
timeouts above (unless they are already set) and `logical_nc_config` 2, and
registers the factory itself, so it does not need the install. Leave
`VLLM_WORKER_MULTIPROC_METHOD` unset: the test fails for any start method
other than `fork`.

The checkpoint's remote modeling code does not run with transformers 5.17 (it
reads `ROPE_INIT_FUNCTIONS["default"]`, which transformers 5 removed), so the
reference is the transformers `LlamaForCausalLM` on the checkpoint weights.
The unit test `test_llama_reference_matches_remote_code` checks on CPU that
the two give the same FP32 logits.

### Unit tests

The 36 unit tests need no Neuron hardware. The 4 that read the weights skip
unless `IQUESTCODER_CHECKPOINT_PATH` is set:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestcoder/test/unit/ -v -s --timeout=3600
```

- `test_iquestcoder_cpu.py`: registration and vLLM's resolution of the
  pinned config to the factory, the config parse and rejected options, the
  factory's prefill check, the Llama reference against the remote modeling
  code, the RoPE tables, and a tiny decoder layer at TP 2 (5 query heads and
  1 KV head per rank, as at TP 8; prefill and 64 decode steps) against the HF
  `LlamaDecoderLayer`, with the PyTorch functionals and with the NKI kernels
  in the CPU simulator. There are no module tests.
- `test_iquestcoder_weight_loading.py`: the 80-layer weight mapping and the
  TP 8 shards against random tensors and, with the checkpoint, the real
  tensors, including the rank-7 load of every parameter (about 10 GB of host
  memory).
- `test_tiny_iquestcoder_e2e.py`: the whole vLLM pipeline on a 2-layer
  random-weight IQuestCoder checkpoint with the real vocabulary and tokenizer,
  against HF, at TP 2 and TP 1, with single-step prefill and with segmented
  prefill of a 600-token prompt in two chunks of at most 512 tokens. The TP 2
  cases skip unless `/dev/shm` has 256 MiB free (start a container with
  `--shm-size` or `--ipc=host`).

Every test reaches `src/` through `test/_local_src.py`, which loads it by file
location as `contrib_iquestcoder_src`, so the folder keeps working when it is
copied into an application. `test/conftest.py` puts `test/` on `sys.path` for
the shared `test/iquestcoder_test_utils.py` and shuts down the plugin's
`MPExecutor` worker pool at the end of the session. Every contrib model has a
`test_model.py`, so run one model's tests per pytest invocation or pass
`--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206`: a local copy
for the tests, the Hub id with `--revision` for the server. After the weights
load, each worker logs
`Neuron HBM: 9.27 GiB used, 14.73 GiB free (trn2, LNC 2)` and a KV cache
budget of 6.62 GiB (173,632 tokens).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `IQUESTCODER_CHECKPOINT_PATH` set | 36 passed (176.92 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, batch 1, model length 2,048 | PASSED (314.028 s) |
| `test_model_accuracy[4-2048]` | TP 8, LNC 2, batch 4 (each prompt in all 4 rows), model length 2,048 | PASSED (177.819 s) |
| `vllm serve` smoke | the Usage command, after `pip install --no-deps -e contrib/models/iquestcoder` | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | the same server, a 1,450-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens, `finish_reason` `length`, 14.4 s |

Both test cases and the server warmed up one prefill graph
(`bucket_size=2048, kv_segment_size=0`) and one decode batch bucket (1 in
`[1-2048]`, 4 in `[4-2048]` and in the server). The serve log shows the
factory building `iquestcoder_neuron.model.IQuestCoderForCausalLM` from the
installed package.

#### Logit validation

| Case | Prompt | Overall Status | Argmax divergence (≤ 1 ULP) | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | none | 0.0123 | 0.0123 | 0.0123 | 0.0123 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | none | 0.0082 | 0.0082 | 0.0084 | 0.0106 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | none | 0.0084 | 0.0084 | 0.0098 | 0.0098 |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | none | 0.0072 | 0.0105 | 0.0119 | 0.0119 |

16 generated tokens per prompt against the HF BF16 reference (FP32 baseline).
The Neuron greedy tokens follow the FP32 greedy sequence for all 16 tokens of
both prompts in every batch row, with no argmax divergence. Both cases pass on
the per-prompt two-way check; the aggregate σ-ratio is 1.1883 (`[1-2048]`) and
1.1179 (`[4-2048]`) and `agg_bc` is FAIL in both.

Error against the FP32 reference (max over the 16 generated tokens; batch
row 0 for `[4-2048]`). `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in
both cases:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0166 | 0.0153 | 0.92x | 0.0313 | 0.0288 | 0.92x |
| `[1-2048]` | 2/2 | 0.0144 | 0.0163 | 1.13x | 0.0567 | 0.0583 | 1.03x |
| `[4-2048]` | 1/2 | 0.0166 | 0.0159 | 0.96x | 0.0313 | 0.0271 | 0.87x |
| `[4-2048]` | 2/2 | 0.0144 | 0.0163 | 1.13x | 0.0567 | 0.0583 | 1.03x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
32 completion tokens each; one 3-prompt request with `max_tokens` 16 returned
a prefix of each output.

| Prompt | First 60 characters of the completion |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n'` (the whole output) |

The long-prompt smoke (a synthetic list of 41 trade records and a request for
a report) prefills its 1,450 tokens in one step and reaches 1,962 of the 2,048
positions. It checks only the lengths and the finish reason; its completion
starts `' The model should group the records by depot and provide a s'`.

### Model configuration

The tested configuration is TP 8 at LNC 2 on one node (5 query heads and 1 KV
head per rank), BF16, a 2048-token model length with a 2048-token
batched-token limit so every prompt prefills in one step, `max_num_seqs` 1 or
4, prefix caching off, async scheduling off and on-device greedy sampling.

### Exceptions

- **Untested on Neuron:** TP sizes other than 8 (CPU mode covers TP 1 and 2
  with tiny models), LNC 1, more than one node, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- **Short logit check.** Logits are validated for the first 16 generated
  tokens of the two short prompts (at most 27 positions) at batch 1 and 4.
  Context beyond the 1,962 positions of the long-prompt smoke is untested; the
  checkpoint has 131072 positions.
- **Chunked and segmented prefill** run in the CPU tests only. Without
  segmented prefill (`kv_segment_size_buckets`) the factory rejects
  `max_num_batched_tokens` below `max_model_len`.
- **Padding ids.** The model scores 76800 ids and the tokenizer decodes the
  first 75885; it raises `IndexError: piece id is out of range` for a padding
  id. Request full-vocabulary logprobs with `SamplingParams(detokenize=False)`,
  as the integration test does. Logprobs through the OpenAI server are
  untested.
- **Untested features:** quantization, the FP8 KV cache, prefix caching, data
  and context parallelism, speculative decoding, non-greedy sampling and
  async scheduling. LoRA is not implemented.
- **Offline example not run as written.** The integration test builds
  `LLM(...)` with the same parallelism, length, prefill and LNC arguments, but
  from a local checkpoint copy, with its own registration and the logit
  arguments.
- **No dataset evaluation** (for example HumanEval or MBPP) and no
  performance figures.
