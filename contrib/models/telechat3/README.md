# TeleChat3 (TeleChat3-36B-Thinking, Text)

Serve [TeleChat3-36B-Thinking](https://huggingface.co/Tele-AI/TeleChat3-36B-Thinking)
(`TeleChat3ForCausalLM`, `model_type: telechat3`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16 with tensor parallelism. It is a
36B parameter dense decoder-only reasoning model with the Llama decoder layout
and weight names, and a YaRN RoPE (factor 4 over 8192 original positions)
with the TeleChat3 attention factor `0.07 * ln(factor) + 1`. The
implementation in `src/` is adapted from the BF16 path of the plugin's Llama3
model; [src/README.md](src/README.md) describes the architecture and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/telechat3
```

The install adds a `vllm.general_plugins` entry point (`telechat3_neuron`,
Option 3 in [contrib/README.md](../../README.md)) that registers
`TeleChat3ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)`
find it with no other setup. vLLM itself maps `TeleChat3ForCausalLM` to its
Llama class; while this package is installed, the entry point replaces that
mapping with the Neuron class. `pip uninstall vllm-neuron-contrib-telechat3`
removes the registration.

The checkpoint ships its own config and tokenizer code (`auto_map`), because
transformers 5.17 does not know `model_type: telechat3`. Pass
`--trust-remote-code` (`trust_remote_code=True` offline). vLLM builds the
Neuron class from `src/` and does not import the checkpoint's modeling code.

The model card on the HuggingFace hub sets no license and has a usage
statement from the publisher; read it before you use the model.

### Serve with the OpenAI-compatible server

This is the tested serve configuration: one trn2.48xlarge, TP 8 at LNC 2, a
2048-token model length and up to 4 sequences. The first start compiles the
64-layer graphs, so raise the engine-start, per-graph compile and
model-execution timeouts:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve Tele-AI/TeleChat3-36B-Thinking \
    --host 127.0.0.1 \
    --revision 390dc4199efb24736b72204e32b831f7d1c23d38 \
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

vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where a rank has 12 GiB of HBM.
The BF16 weights are about 73 GB (8.44 GiB per rank at TP 8), which leaves
little room for the KV cache, so the command sets LNC 2 (24 GiB per rank).
`--max-num-batched-tokens` equals `--max-model-len`, so every prompt prefills
in one step; the factory refuses a smaller value unless segmented prefill is
on (`kv_segment_size_buckets`). `"all_greedy": true` makes on-device sampling
greedy for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Tele-AI/TeleChat3-36B-Thinking",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The generation prompt of the chat template is `<_bot><think>`. The tests use
plain completions, not the chat template.

### Offline inference with the Python API

With the package installed, `LLM(...)` finds the architecture (set the
environment variables above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Tele-AI/TeleChat3-36B-Thinking",
    revision="390dc4199efb24736b72204e32b831f7d1c23d38",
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
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory before you construct `LLM(...)`
(Option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/telechat3/src/, under whatever name you gave it.
from your_package.factory import TeleChat3ForCausalLM

ModelRegistry.register_model("TeleChat3ForCausalLM", TeleChat3ForCausalLM)
```

The registration reaches the engine-core and worker processes only through
the default `fork` start method. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn`
the children do not see it. The `vllm` command line sets `spawn` when the
variable is not set, so `vllm serve` needs the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 2)           | Not tested       |

Tested at TP 8 and LNC 2 on one node with a 2048-token model length.
Everything outside that configuration is untested, not known to be broken.

## Example Checkpoints

- <https://huggingface.co/Tele-AI/TeleChat3-36B-Thinking>, the checkpoint
  the tests run. They pin revision
  `390dc4199efb24736b72204e32b831f7d1c23d38`.

Other `TeleChat3ForCausalLM` checkpoints are untested. TeleChat3-105B-A4.7B
is a mixture-of-experts model with MLA attention, which this folder does not
implement. `src/config.py` rejects attention or MLP biases, a RoPE type other
than YaRN, a partial rotary factor, a YaRN factor other than
`max_position_embeddings / original_max_position_embeddings`, an activation
other than SiLU, `pretraining_tp` other than 1, a quantized checkpoint and a
dtype other than bfloat16. The factory also rejects a TP size that does not
split the heads.

## Testing

The tests read the checkpoint from `TELECHAT3_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the
pinned revision (about 73 GB) from the HuggingFace hub, and the unit tests
download only the metadata files (`config.json`, the weight index and the
tokenizer files, about 2.5 MB).

The checkpoint's remote modeling code does not import with transformers 5.17
(it imports `LossKwargs` from `transformers.utils`). The HuggingFace reference
is therefore the transformers `LlamaForCausalLM` on the checkpoint weights,
with the TeleChat3 rule written as `yarn` rope parameters with an explicit
attention factor (`0.07 * ln(4) + 1`). `test_rope_matches_remote_rule_and_hf`
checks on CPU that these tables, and those of `src/`, equal a transcription
of the checkpoint's `telechat3-yarn` rule.

### Integration test

The integration test serves the model with the offline `LLM(...)` API in the
serve configuration above (with `max_num_seqs` equal to the batch size). It
validates the raw logits of 16 greedy tokens for two short prompts (6 and 11
tokens) against the HuggingFace FP32 and BF16 references, at batch 1 and
batch 4 (cases `[1-2048]` and `[4-2048]`), with the template's BF16 tolerance
map, and asserts `result.passed`. The YaRN RoPE changes the frequencies at
every position, so the short prompts exercise it; the model has no sliding
window or chunked attention that would need a long-prompt case.

```bash
TELECHAT3_CHECKPOINT_PATH=/path/to/TeleChat3-36B-Thinking \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/telechat3/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the references on the host CPU, the FP32 model (about
145 GB of host memory) and then the BF16 model (about 73 GB), then compiles
the graphs of each case. The test sets the three timeouts under Usage unless
they are already set, and sets `logical_nc_config` 2.

The test does not need the `pip install`: it registers the factory itself
and fails early when `VLLM_WORKER_MULTIPROC_METHOD` is not `fork`.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/telechat3/test/unit/ -v -s --timeout=3600
```

There are 45 unit tests; the 4 that read the weights skip unless
`TELECHAT3_CHECKPOINT_PATH` is set.

- `test_telechat3_cpu.py` (32 tests): plugin registration and the
  replacement of vLLM's Llama mapping, the config parse and the rejected
  options, the RoPE tables against the checkpoint's rule and the transformers
  YaRN RoPE up to position 32767, and a tiny TP 2 decoder layer (6 query
  heads and 1 KV head per rank, as at TP 8; prefill and 64 decode steps)
  against the HF `LlamaDecoderLayer`, with the PyTorch functionals and with
  the NKI kernels in the CPU simulator.
- `test_telechat3_weight_loading.py` (9 tests): the weight mapping against
  the checkpoint index and the TP 8 shards of ranks 0, 3 and 7 against
  independent slices of random tensors; with the checkpoint, also the real
  tensors and the rank-7 load of every parameter (about 9 GB of host memory).
- `test_tiny_telechat3_e2e.py` (4 tests): the full vLLM pipeline on a
  random-weight 2-layer checkpoint against HF, at TP 2 and TP 1, with
  single-step prefill and with a 600-token prompt in two segmented-prefill
  chunks. The TP 2 cases need 256 MiB free in `/dev/shm` and skip otherwise;
  start a container with `--shm-size` or `--ipc=host`.

There is no `test/module/` directory; the component checks run in CPU mode
in `test_telechat3_cpu.py`. All tests reach `src/` through
`test/_local_src.py`, which loads it by file location under the module name
`contrib_telechat3_src`. `test/telechat3_test_utils.py` holds the shared
checkpoint and reference helpers, and `test/conftest.py` shuts down the
plugin's `MPExecutor` worker pool at the end of the session. Collect one
contrib model folder per pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `390dc4199efb24736b72204e32b831f7d1c23d38`: a local
snapshot through `TELECHAT3_CHECKPOINT_PATH` for the tests, the Hub id with
`--revision` for the server. The test and the server set
`"logical_nc_config": 2`, with `NEURON_LOGICAL_NC_CONFIG=2` in the
environment; TP 8 uses 8 of the 64 logical NeuronCores of the instance (16
physical NeuronCores). The workers log `Neuron HBM: 8.45 GiB used, 15.55 GiB
free (trn2, LNC 2)` after the weights load, and a KV cache budget of 6.62 GiB
from 24.00 GiB of HBM per logical NeuronCore and 8.44 GiB of model weights (a
KV cache of 217,024 tokens), the same in both test cases and in the server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, with `TELECHAT3_CHECKPOINT_PATH` set | 45 passed, 0 failed, 0 skipped (90.93 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, batch 1, model length 2,048, one 2,048-token prefill step, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (268.089 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (276.215 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/telechat3` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,472-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: one prefill step, 512 completion tokens (1,984 of the 2,048 positions), `finish_reason` `length`, 12.2 s |

The integration test took 545.19 s for both cases: the HuggingFace reference
took 85.48 s (computed once, then read from the cache), and graph compilation
103.36 s (`[1-2048]`) and 112.48 s (`[4-2048]`). The server compiled its
graphs in 97.55 s and built `telechat3_neuron.model.TeleChat3ForCausalLM`
from the installed package. The test and the server log the YaRN parameters
of the checkpoint: theta 1000000, factor 4 and the attention factor
1.0970406052783923 (`0.07 * ln(4) + 1`).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0101 at token 11 | 0.0101 at token 11 | 0.0103 at token 4 | 0.0121 at token 4 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0072 at token 8 | 0.0075 at token 15 | 0.0084 at token 1 | 0.0107 at token 0 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0095 at token 4 | 0.0095 at token 4 | 0.0095 at token 4 | 0.0110 at token 4 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0101 at token 12 | 0.0101 at token 12 | 0.0114 at token 6 | 0.0114 at token 6 | none |

Neuron against the CPU BF16 reference (FP32 baseline), 16 generated tokens
per prompt and batch row; token 0 is the first generated token. In
`[4-2048]` the per-row maxima are the same in all 4 rows. No token has an
argmax divergence, and the Neuron greedy tokens follow the FP32 greedy
sequence for all 16 tokens of both prompts in every row. Both cases pass on
the per-prompt two-way check. Aggregate σ-ratio 0.9985 (`[1-2048]`) and
0.9346 (`[4-2048]`), both ≤ 1.0. Informational, not asserted:
`pp_max_l2_1.5x` and `pp_max_linf_1.5x` 2/2 in both cases, `agg_bc` FAIL in
both.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt.
One request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `" Paris.\n\n\nOkay, let's see. The user wants me to convert the "` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The long-prompt smoke (a synthetic list of 45 trade records and a request for
a report) checks the token counts and the finish reason only. Its completion
starts `'\n\n**Detailed Depot Report**  \n\n**1. Quito**  \n- **Day 126**:'`.

### Exceptions

- **Tested on device:** TP 8 at LNC 2 on one `trn2.48xlarge`, model length
  2,048, batch 1 and 4. TP 1 and TP 2 run only in the CPU unit tests with
  tiny models. TP 4 and TP 16, LNC 1, multiple nodes, Trn3 and other vLLM
  Neuron versions are untested.
- **Context length:** logit accuracy is checked on the first 16 generated
  tokens of the two short prompts (at most 27 positions). The long-prompt
  smoke reaches 1,984 positions with no reference check. Longer contexts,
  including every position past the 8,192 original positions of the YaRN
  scaling (the checkpoint has 32,768), are untested.
- **Batches:** the logit test puts the same prompt in every batch row; other
  batch sizes are untested.
- **Segmented (chunked) prefill** runs only in the CPU unit tests. Without
  it, the factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Not supported:** quantized checkpoints, LoRA, Eagle3 hidden-state capture
  and split sampling for structured outputs.
- **Untested:** the FP8 KV cache, prefix caching, data and context
  parallelism, speculative decoding, non-greedy sampling, asynchronous
  scheduling, the chat template and reasoning output, logprobs through the
  OpenAI server, and dataset evaluation (for example GSM8K).
- **Offline example:** not run as written. The integration test builds
  `LLM(...)` with the same parallelism, length, prefill and LNC arguments,
  plus its own registration, one decode batch bucket per case and the
  logit-capture arguments.
