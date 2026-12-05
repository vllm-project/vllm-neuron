# OLMo-3 (Olmo-3-7B-Instruct)

Serve [`allenai/Olmo-3-7B-Instruct`](https://huggingface.co/allenai/Olmo-3-7B-Instruct)
(architecture `Olmo3ForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16. The model is a 7B dense decoder: 32 post-norm
layers, hidden size 4096, multi-head attention with 32 heads of size 128, a
full-width QK-norm, a SwiGLU MLP of size 11008 and a 100278-token vocabulary.
Three of every four layers use sliding-window attention (a 4,096-token window,
default RoPE); every fourth layer uses full attention with YaRN RoPE. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the kernel paths and the status of each feature.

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
pip install -e contrib/models/olmo3
```

The install makes `src/` importable as the `olmo3_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Olmo3ForCausalLM` in every vLLM process (the API server, the engine core and
each tensor-parallel worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM maps `Olmo3ForCausalLM` to its Transformers backend; while
this package is installed, the registration replaces that entry with the
Neuron implementation for every checkpoint with this architecture.
`pip uninstall vllm-neuron-contrib-olmo3` removes it.

The tested configuration is tensor parallelism 8 at LNC 1 on one
`trn2.48xlarge`: 8 of the 128 logical NeuronCores, each one physical core
with 12 GiB of HBM, and 4 Q heads, 4 KV heads and 1.76 GiB of BF16
weights on each rank. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the
commands set it with the top-level `"logical_nc_config": 1` key of
`--additional-config` so that an inherited `NEURON_LOGICAL_NC_CONFIG` does not
change it.

Three settings are specific to this model:

- **Compile at `-O3`.** Pass `--optimization-level 3` (`optimization_level=3`
  offline). vLLM Neuron maps the vLLM level 1:1 onto the neuronx-cc level, and
  `-O3` is the level the implementation is tested at.
- **Block size 32.** Pass `--block-size 32`, the KV cache block size of the
  tests.
- **Chat template.** Pass `--chat-template contrib/models/olmo3/chat_template.jinja`
  to `vllm serve` (the path is relative to the repository root). At startup
  vLLM 0.32.0 renders the chat template once for its `/v1/messages` endpoint,
  with a system message and no `tools` variable, and catches only
  `jinja2.TemplateError`. The checkpoint's template then calls `tools | tojson`
  on the undefined value, and `vllm serve` exits after the engine is up:

  ```text
  File ".../vllm/entrypoints/anthropic/serving.py", line 288, in _detect_merge_inline_system
    env.from_string(chat_template).render(
  ...
  TypeError: Object of type Undefined is not JSON serializable
  ```

  `chat_template.jinja` is the checkpoint's template with its two `tools`
  checks extended to an undefined `tools`. vLLM passes `tools` (a list or
  `None`) to every chat render, so chat prompts are the same as with the
  checkpoint's template; `test/unit/test_olmo3_chat_template.py` checks both.
  The offline `LLM(...)` API does not run that startup render and needs no
  flag.

### Serve with the OpenAI-compatible server

The first start compiles the 8,192-token prefill graph and the decode graph
at `-O3`: 578.9 s for the batch-1 engine of the integration test. The
integration test raises the vLLM and compiler timeouts to these values unless
they are already set, and the serve command was validated with the same
values:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve allenai/Olmo-3-7B-Instruct \
    --revision 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --optimization-level 3 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 4 \
    --block-size 32 \
    --chat-template contrib/models/olmo3/chat_template.jinja \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [8192], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. The other flags:

- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision after the default branch moves,
  download that revision and pass its local directory as the model.
- `--max-num-batched-tokens 8192` equals the model length, so every prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  smaller value while segmented prefill is off. The two bucket lists compile
  one prefill graph (8,192 tokens) and one decode graph (4 sequences).
- `--no-enable-prefix-caching`, `--no-async-scheduling` and `all_greedy`
  match the integration test; with `all_greedy` every request samples
  greedily.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/Olmo-3-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/Olmo-3-7B-Instruct",
    revision="6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
    dtype="bfloat16",
    tensor_parallel_size=8,
    optimization_level=3,
    max_model_len=8192,
    max_num_batched_tokens=8192,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [8192],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Olmo3ForCausalLM", Olmo3ForCausalLM)` before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)). That
registration reaches vLLM's engine-core and worker processes only through the
default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install
the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_olmo3_tiny_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc>
  at revision `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`, the revision that
  the tests and the commands above pin (BF16, three safetensors files, about
  14.6 GB, Apache 2.0).

Other OLMo-3 checkpoints with the same `Olmo3ForCausalLM` layout are
untested. The config (`src/config.py`), the factory (`src/factory.py`) and
the model (`src/model.py`) raise a `ValueError` for a dtype or quantization other than BF16 (including a
`quantization_config` and a non-BF16 `--kv-cache-dtype`), attention bias, tied
embeddings, a `hidden_act` other than `silu`, a RoPE type other than
`default` on the sliding-window layers or other than `default` or `yarn` on
the full-attention layers, unknown or wrong-length `layer_types`, and a
`max_num_batched_tokens` below `max_model_len` with segmented prefill off. The
model refuses a TP size that does not divide the 32 heads or that leaves an
odd number of Q heads on a rank, which leaves TP 1, 2, 4, 8 and 16.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `OLMO3_CHECKPOINT_PATH` (a
local snapshot of the pinned revision), or downloads the pinned revision from
the Hub (about 15 GB).

```bash
OLMO3_CHECKPOINT_PATH=/path/to/Olmo-3-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmo3/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-8192]` and
`test_model_accuracy[4-8192]`: batch 1 and batch 4 (each prompt in all 4
rows) at an 8,192-token model length, with three prompts: `"The color of the
sky is"`, `"A short summary of the history of the printing press:"`, and a
long prompt of 4,480 to 4,736 tokens built in the test file (a weather station
log with a question about its first entries; 4,602 tokens with the pinned
tokenizer). The long prompt crosses the
4,096-token window of the sliding-window layers in prefill and in every
decode step, and its answer is reachable only through the full-attention
layers.

The test decodes 16 greedy tokens per prompt and compares the raw logits with
FP32 and BF16 passes of the transformers `Olmo3ForCausalLM` on the host CPU
through `multi_prompt_logit_validation`, with the template's BF16 tolerance
map (top-K bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax
bound 1e-5). It asserts `result.passed`: every prompt passes the two-way
check, or the aggregate σ-ratio is at most 1.0, or the aggregate
Bhattacharyya check passes.

The test registers the factory itself, so it needs no `pip install`. vLLM's
engine-core and worker processes inherit that registration only through the
default `fork` start method, so the test stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method. Collect one contrib model
folder per pytest invocation, or pass `--import-mode=importlib`. `--timeout`
comes from the `pytest-timeout` plugin.

### Unit tests (CPU mode)

No Neuron hardware and no weight download are needed. The tests build a tiny
random-weight checkpoint with the OLMo-3 layout in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmo3/test/unit -v --timeout=1800
```

- `test_olmo3_config.py` (9 tests): the plugin entry point and the vLLM model
  protocol, the config parse (transformers 5 `rope_parameters`, raw
  `config.json`), the RoPE tables on the meta device, the factory, engine and
  TP-degree guards, the default and YaRN RoPE against HF over 65,536
  positions, the weight-map coverage against the HF model, and the TP 8
  weight-loader shards with the vocabulary padding.
- `test_olmo3_attention_cpu.py` (8 tests): `decode_attention_kernel.py`
  against an independent reference (MHA, GQA, an active window, a block table
  padded with -1, a context that is not a multiple of 128, two sequences), and
  the prefill and decode KV writes with padding slots (`slot_mapping` -1).
- `test_olmo3_layer_cpu.py` (4 tests): one sliding-window and one
  full-attention decoder layer at TP 2 in prefill, three-way against HF FP32
  and BF16 with an active window: on the tiny checkpoint (window 16) and, when
  `OLMO3_CHECKPOINT_PATH` names a local snapshot, on the real weights of one
  layer (window 48). Without the variable the two real-weight cases skip.
- `test_olmo3_tiny_e2e.py` (1 test): the full vLLM pipeline at TP 2 on the
  tiny checkpoint: load, prefill, 8 decode steps past the 16-token window,
  on-device greedy sampling, and the raw logits of the full vocabulary against
  HF teacher forcing.
- `test_olmo3_chat_template.py` (7 tests): `chat_template.jinja` against the
  checkpoint's template: the SHA-256 of the pinned template after the two
  edits are undone, the same text for 5 conversations (a tool call and a tool
  result among them) with and without tools and the generation prompt, and
  vLLM's startup render, which raises a `TypeError` on the checkpoint's
  template and accepts this one.

`test/_local_src.py` loads `src/` by file location (module name
`contrib_olmo3_src`), so the tests need neither the repository root on
`sys.path` nor the install. `test/olmo3_test_utils.py` holds the pinned
revision, the tiny config and the HF reference helpers, and
`test/conftest.py` shuts down the plugin's `MPExecutor` worker pool at the end
of the session. There is no `test/module/`; the per-component comparisons
against HF are in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `allenai/Olmo-3-7B-Instruct` at the pinned revision
`6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`. The integration test and the
server also ran with `NEURON_LOGICAL_NC_CONFIG=1` and
`VLLM_NEURON_BACKEND=neuron_native` in the environment. After the weights
load, each of the 8 ranks uses 1.77 GiB of its 12 GiB of HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native` on the host CPU, `OLMO3_CHECKPOINT_PATH` set to the pinned snapshot | 29 passed, 0 failed, 0 skipped (the two real-weight decoder-layer cases ran) |
| `test_model_accuracy[1-8192]` | TP 8, LNC 1, `-O3`, BF16, batch 1, model length 8,192, 32-token KV blocks, one 8,192-token prefill bucket, 3 prompts (6, 11 and 4,602 tokens) × 16 greedy tokens | PASSED in 648.4 s (578.9 s of graph compilation), on the per-prompt two-way check (3/3 prompts) |
| `test_model_accuracy[4-8192]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 342.8 s (169.0 s of graph compilation), on the per-prompt two-way check (3/3 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 7,092-token prompt (a synthetic ledger of 269 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 7,092 prompt tokens, 1,024 completion tokens (8,116 of the 8,192 positions), `finish_reason` `length`, 27.0 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0070 at token 1 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0000 (no divergence) |
| `[1-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0085 at token 15 | 0.0103 at token 15 | 0.0103 at token 15 | 0.0122 at token 15 | 0.0000 (no divergence) |
| `[1-8192]` | 3/3, the long prompt (4,602 tokens) | PASSED | 0.0254 at token 15 | 0.0400 at token 15 | 0.0400 at token 15 | 0.0418 at token 15 | 0.0000 (no divergence) |
| `[4-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0070 at token 1 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0000 (no divergence) |
| `[4-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0082 at token 15 | 0.0088 at token 13 | 0.0089 at token 0 | 0.0089 at token 0 | 0.0000 (no divergence) |
| `[4-8192]` | 3/3, the long prompt (4,602 tokens) | PASSED | 0.0271 at token 15 | 0.0430 at token 15 | 0.0440 at token 15 | 0.0459 at token 15 | 0.0000 (no divergence) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-8192]`
give the same values (64 tokens per prompt, 4 × 16). Both cases passed on the
per-prompt two-way check, with all three prompts within every bound. The
aggregate `agg_sigma_ratio` is 0.9327 (`[1-8192]`) and 0.9486 (`[4-8192]`)
against 1.0, `agg_bc` failed in both, and `pp_max_l2_1.5x` is 3/3 and
`pp_max_linf_1.5x` is 2/3 in both; the test asserts only `result.passed`.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3 | 0.0087 (token 8) | 0.0058 (token 13) | 0.67x | 0.0203 (token 10) | 0.0185 (token 10) | 0.91x |
| `[1-8192]` | 2/3 | 0.0090 (token 0) | 0.0062 (token 0) | 0.69x | 0.0220 (token 5) | 0.0203 (token 5) | 0.92x |
| `[1-8192]` | 3/3 | 0.0281 (token 15) | 0.0545 (token 15) | 1.94x | 0.1081 (token 4) | 0.1075 (token 4) | 0.99x |
| `[4-8192]` | 1/3 | 0.0087 (token 8) | 0.0058 (token 13) | 0.67x | 0.0203 (token 10) | 0.0185 (token 10) | 0.91x |
| `[4-8192]` | 2/3 | 0.0090 (token 0) | 0.0062 (token 0) | 0.69x | 0.0220 (token 5) | 0.0203 (token 5) | 0.92x |
| `[4-8192]` | 3/3 | 0.0281 (token 15) | 0.0602 (token 15) | 2.14x | 0.1081 (token 4) | 0.1075 (token 4) | 0.99x |

The `pp_max_linf_1.5x` miss is the last generated token of the long prompt,
which also has the largest top-K errors of the run. At tokens 0 to 14 of the
long prompt the Neuron L-inf is at most 1.13x the CPU BF16 L-inf.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt; the first 60 characters of each output:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' ____. A) Paris B) London C) Rome D) Berlin\nAnswer\nA\nWhich o'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output, 39 characters) |
| `def fibonacci(n):` | `' \n    # Initialize first two Fibonacci numbers \n    if n <= '` |

The first completion turns the prompt into a multiple-choice question,
answers `A` (Paris) and starts the next question. The long-prompt completion
starts `'\nassistant\nCertainly! Below is a detailed summary of the tra'` and
goes on with a depot-by-depot summary of the records; the request sets
`ignore_eos`, and the returned text leaves out special tokens. The serve
outputs are not checked against a reference.

### Exceptions

- **Text only.** The checkpoint is a text model; no multimodal input.
- **Parallelism and hardware.** Only TP 8 at LNC 1 on Trn2 runs on device. Other TP sizes
  (TP 2 only in the CPU tests), LNC 2, multi-node, Trn3 and other vLLM Neuron versions are
  untested.
- **Context length.** Logits are validated on prompts of up to 4,602 tokens (4,618
  positions with the 16 generated tokens) at an 8,192-token `max_model_len`. The
  long-prompt serve smoke reaches 8,116 positions and checks only token counts; logit
  accuracy past 4,618 positions is untested. Other model lengths (the config allows
  65,536) are untested.
- **Prefill and caching.** Every device run prefills each prompt in one step; chunked and
  segmented prefill are untested. Prefix caching is untested.
- **Features.** BF16 weights and KV cache only (no quantization, no FP8 KV cache); no LoRA.
  Speculative decoding, non-greedy sampling and async scheduling are untested.
- **Compiler level.** Only `-O3` is tested.
- **No dataset evaluation and no performance figures.** Batch sizes other than 1 and 4, chat
  requests (the serve smoke sends raw prompts to `/v1/completions`) and the offline `LLM(...)`
  example as written are untested.
