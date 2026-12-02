# InternLM3 (internlm3-8b-instruct)

[internlm3-8b-instruct](https://huggingface.co/internlm/internlm3-8b-instruct)
(`InternLM3ForCausalLM`) is a dense decoder-only chat model with about 8.8B
parameters: 48 layers, hidden size 4096, grouped-query attention with 32
query and 2 KV heads of size 128, a SiLU gated MLP of size 10240, RMSNorm,
RoPE with theta 50,000,000 and dynamic NTK scaling over 32768 positions, no
biases, and a 128512-entry vocabulary with an untied LM head. It has the
Llama decoder layout.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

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
pip install -e contrib/models/internlm3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternLM3ForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` find it
with no other setup. vLLM maps `InternLM3ForCausalLM` to its own Llama class.
While this folder is installed, its Neuron implementation replaces that class
for every checkpoint with this architecture string.
`pip uninstall vllm-neuron-contrib-internlm3` removes it.

The Neuron implementation accepts less than vLLM's class: BF16 checkpoints
only, no quantization, a BF16 KV cache, no biases, an untied LM head, the
`default` or `dynamic` RoPE type, a model length of at most 32768, and TP
sizes that divide the 32 query heads, the 10240 MLP columns and the
vocabulary. The factory and the model raise a `ValueError` for any other of
these settings (see Example Checkpoints). The implementation has no code for
LoRA, prompt embeddings or pipeline parallelism.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`). Both run with
the transformers 5.17 of the 0.32.0.1.3.0 container.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve internlm/internlm3-8b-instruct \
    --revision 28c99415adaf61767bd1c619f4f99f308fdfd223 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- The three timeouts (engine start, graph compile, model execution) give the
  first start time to compile the 48-layer graphs. Their defaults are 600 s,
  600 s and 300 s.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights, the remote config and tokenizer code, and
  the tokenizer files to the revision that the tests use (vLLM uses the model
  revision for the tokenizer when `--tokenizer-revision` is not set).
- `--tensor-parallel-size 4` with `"logical_nc_config": 1`: each rank holds 8
  of the 32 query heads and 1 of the 2 KV heads, so each KV head is on 2
  ranks. At LNC 1 a `trn2.48xlarge` has 128 logical NeuronCores, and TP 4
  uses 4 of them (4 physical NeuronCores, 12 GiB of HBM per rank). In the
  validation run each worker logs 4.15 GiB of model weights.
  LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it
  explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`. The environment of the validation run had
  `NEURON_LOGICAL_NC_CONFIG=2`, and the key gave LNC 1.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested. The factory
  refuses a model length above 32768, where the dynamic NTK scaling of the
  checkpoint would change the RoPE base (see `src/README.md`).
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` when segmented prefill
  is off (no `kv_segment_size_buckets`, from the user or from the vLLM Neuron
  default), because a later prefill step would then not read the earlier
  ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on ("Automatic Prefix Caching
  (APC) requires segmented prefill to be enabled").
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "internlm/internlm3-8b-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/internlm3), the
# plugin entry point registers InternLM3ForCausalLM in every vLLM process.
llm = LLM(
    model="internlm/internlm3-8b-instruct",
    revision="28c99415adaf61767bd1c619f4f99f308fdfd223",
    trust_remote_code=True,
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("InternLM3ForCausalLM", InternLM3ForCausalLM)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a
custom model with vLLM?"). That registration reaches vLLM's engine-core and
worker processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/internlm/internlm3-8b-instruct> at revision
  `28c99415adaf61767bd1c619f4f99f308fdfd223`, the revision that the tests and
  the commands above pin (BF16, two safetensors files, about 17.6 GB, Apache
  2.0 license, with remote config, tokenizer and modeling code).

Other `InternLM3ForCausalLM` checkpoints are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- `qkv_bias: true` or `bias: true`;
- tied word embeddings;
- a RoPE type other than `default` and `dynamic`;
- a model length above 32768 with the `dynamic` RoPE type;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`), or
  `fp8_packed_kv`;
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill
  off (no `kv_segment_size_buckets`);
- the `neuron_config` data-parallel sizes (`attention_dp_size`,
  `mlp_dp_size`, `embedding_dp_size`, `lm_head_dp_size`) above 1, and decode
  context parallelism.

The model refuses a TP size that does not divide the 32 query heads, the
10240 MLP columns or the vocabulary, or that is neither a divisor nor a
multiple of the 2 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`INTERNLM3_CHECKPOINT_PATH` (a local directory with the pinned revision).
Without it, it downloads the pinned revision from the HuggingFace hub (about
18 GB).

```bash
INTERNLM3_CHECKPOINT_PATH=/path/to/internlm3-8b-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm3/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined
in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. Each prompt
prefills in one step (`max_num_batched_tokens` 2048, segmented prefill off).
The test sets the vLLM engine-start, compile and model-execution timeouts to
5400 s, 2400 s and 3600 s unless they are already set.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The HF reference is the transformers `LlamaForCausalLM` on the checkpoint
weights, with the dynamic RoPE settings of the checkpoint, because the remote
modeling code of the checkpoint does not import with transformers 5.17 (it
imports `LossKwargs` from `transformers.utils`). The golden cache key has its
own variant for this reference. The unit test
`test_llama_reference_matches_remote_code` runs the remote modeling code with
a stand-in for that one type name and checks that it gives the logits of the
Llama reference.

The model scores 128512 ids, and the tokenizer decodes 128133. The test
therefore requests the logits of all 128512 ids (`_full_vocab_generate_fn`),
so that every row has the width of the HF reference, with `ignore_eos`, so
that vLLM decodes all 16 tokens as the HF reference does.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no weight download. The tests read the metadata of
the pinned revision (the config, the weight index, the tokenizer and the
remote code, about 3 MB): from `INTERNLM3_CHECKPOINT_PATH` when it is set,
otherwise from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm3/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on
the host CPU of a `trn2.48xlarge` (CPU mode, default `neuron_native` route):
61 passed, 0 failed, 0 skipped.

- `test_loading.py` (49 tests): the plugin entry point and vLLM's model
  protocol checks; the pinned `config.json` and weight index; the remote
  tokenizer; the config parse of the pinned config (raw JSON, a dict, the
  remote config class, and a transformers 5 `rope_parameters` and `dtype`
  layout); the factory checks (dtype, quantization, activation, bias flags,
  tied embeddings, RoPE type, `neuron_config` data-parallel sizes and
  `fp8_packed_kv`, KV cache dtype, decode context parallelism, the 32768
  model-length limit, and chunked prefill without segmented prefill); the TP
  head split and the weight shapes at TP 2, 4 and 8; the refused TP sizes;
  the checkpoint mapping coverage against the pinned weight index; the Llama
  reference config; and a TP 2 and a TP 4 load of a tiny random-weight
  checkpoint through `load_weights`, checked against slices read from the
  safetensors file.
- `test_components.py` (10 tests): the Llama reference against the remote
  modeling code (FP32 logits of random weights); the RoPE tables against the
  remote rotary embedding at positions 0 to 32767, and the change of the
  remote tables past 32768 positions; the prefill KV write of padding slots
  (-1) to the null block; and, against the HF Llama attention of layer 0 of
  the tiny checkpoint, the attention at TP 2 and TP 4 (a 256-token
  single-step prefill and 4 decode steps on the same paged KV cache) and a
  segmented prefill at TP 2 (1224 tokens in chunks of 512, the last chunk
  padded with padding slots, each chunk reading the earlier chunks from the
  KV cache, then 2 decode steps). Each attention case runs once through the
  NKI kernels in the simulator (`NKI_SIMULATOR=1`) and once through the torch
  fallbacks. The rule: the L-inf error against FP32 is at most 5x that of the
  BF16 HF attention (with a floor of 1% of the largest FP32 value).
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 4 on the
  tiny checkpoint with its remote config code (two prompts of 37 and 21
  tokens in one batch, single-step prefill, 4 decode steps at batch 2), with
  the raw logits of every vocabulary id checked against the HF Llama
  reference by the same 5x rule. It runs once through the NKI kernels in the
  simulator and once through the torch fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 2 KV heads of
size 128, an MLP size of 5120 and a 512-entry vocabulary, and keeps the
dynamic RoPE settings with theta 50,000,000 and the untied LM head. At TP 4
each rank holds 1 KV head and each KV head is on 2 ranks, as
internlm3-8b-instruct has at TP 4. At TP 2 a rank has 2560 MLP columns, the
per-rank size of internlm3-8b-instruct at TP 4.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_internlm3_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/internlm3_test_utils.py` holds the shared helpers
(the pinned config, checkpoint resolution, the HF reference, the tiny
checkpoint and the attention harness). `test/conftest.py` puts the `test/`
directory on `sys.path`, provides the `dist_cleanup` fixture, and shuts down
the plugin's `MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against HF run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [internlm/internlm3-8b-instruct](https://huggingface.co/internlm/internlm3-8b-instruct)
at revision `28c99415adaf61767bd1c619f4f99f308fdfd223`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `INTERNLM3_CHECKPOINT_PATH`. The server read the Hub id with
`--revision 28c99415adaf61767bd1c619f4f99f308fdfd223`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance, and the
environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server set `"logical_nc_config": 1`, and the plugin logs in both:
`NEURON_LOGICAL_NC_CONFIG is 2, but additional_config.logical_nc_config is 1. The LNC degree is 1. Set only one of the two, or set both to the same value.`
Every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
4.15 GiB of model weights per rank. TP 4 uses 4 of the 128 logical
NeuronCores of the instance. vLLM logs a KV cache of 144,672 tokens in both
integration cases and in the server. The integration test and the server ran
with `VLLM_NEURON_BACKEND=neuron_native` and with the three timeouts under
Usage, and pytest with `--timeout=14400`. The first case computed the
HuggingFace references on the host CPU (in 34.79 s), and the second case read
them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route) | 61 passed, 0 failed, 0 skipped (80.25 s): 49 in `test_loading.py`, 10 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 7 and 13 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (154.474 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. One argmax divergence (prompt 2, generated token 7) with a Neuron logit gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio is 0.9965 ≤ 1.0, so the σ-ratio rule also passes the case; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (132.615 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. The same divergence at generated token 7 of prompt 2 in each of the 4 rows, gap 0.0000. Aggregate σ-ratio 0.9965 ≤ 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/internlm3` (the entry point `internlm3_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,454-token prompt (a synthetic ledger of 42 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,454 prompt tokens in one prefill step; 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length`, 9.2 s |

The integration test took 288.00 s for both cases. The engine start of each
case took 76.94 s and 71.26 s, mostly graph compilation (76.06 s and 70.39
s). The server warmed up one prefill bucket (2,048 tokens) and three decode
buckets (batch 1, 2 and 4), and its engine start took 76.72 s (compilation
75.79 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger provides a detailed record of trade activities a'`. The
completion then lists records depot by depot under headings such as
`### **Quito**` until the 512-token limit (the request sets `ignore_eos`); the
smoke does not check the content against the prompt.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0061 at token 15 | 0.0063 at token 10 | 0.0068 at token 5 | 0.0068 at token 5 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0062 at token 11 | 0.0068 at token 4 | 0.0084 at token 10 | 0.0097 at token 10 | 0.0000 (one divergence, at token 7) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0061 at token 15 | 0.0063 at token 10 | 0.0068 at token 5 | 0.0068 at token 5 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0062 at token 11 | 0.0068 at token 4 | 0.0084 at token 10 | 0.0097 at token 10 | 0.0000 (one divergence, at token 7, in each row) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows, and every value
that the log prints for `[4-2048]` equals the one for `[1-2048]`. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.041623 (prompt 1) and 0.030821 (prompt 2) in both cases. The
FP32 reference continues the prompts with
`'blue because of the way light interacts with the atmosphere. When sunlight enter'`
and `'the invention of the printing press, the gutenberg press, and the impact'`.

At generated token 7 of prompt 2 (in every batch row of `[4-2048]` too), the
token that Neuron picked greedily is not the argmax of the CPU BF16
reference. The validator measures the gap between Neuron's logits for the two
tokens: it is 0.0000, so the two tokens tie in Neuron's BF16 logits, and a
gap of up to 1 BF16 ULP passes. The validator scores every token along the
FP32 reference sequence and prompts the engine again after the first token
where the Neuron greedy token differs from the FP32 token. For prompt 2 the
log shows two generate calls in each case, and vLLM's progress bar gives 13
prompt tokens for the first call and 23 for the second (in `[1-2048]`, 3.00
input tokens/s over 4.33 s, then 5.99 over 3.84 s). The second call therefore
starts after 10 FP32 tokens: the Neuron greedy token first differs from the
FP32 token at generated token 9, not at token 7. So at token 7 Neuron picked
the FP32 token (id 27980, the comma after `printing press`), and the CPU BF16
reference picked another token. At token 9 (FP32 id 66927, the start of
`gutenberg`) the validator reports no divergence, so the Neuron token there is
the CPU BF16 argmax. The log prints the gap but not the other token ids or
their FP32 and CPU BF16 logits, so it does not show the BF16 ULP at either
token. For prompt 1 the log shows one generate call in each case, so the
Neuron greedy tokens equal the FP32 tokens at all 16 positions, in every batch
row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 0.9965 in both cases. It
is at most 1.0, so the σ-ratio rule passes both cases as well. `agg_bc` is
FAIL in both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 7
of the 16 generated tokens (tokens 1, 4, 5, 8, 9, 11 and 13; lowest 0.9550,
token 4). The test asserts only `result.passed`; the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0; they equal the `[1-2048]` rows:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0082 (token 1) | 0.0088 (token 1) | 1.07x | 0.0158 (token 14) | 0.0162 (token 1) | 1.03x |
| `[1-2048]` | 2/2 | 0.0097 (token 10) | 0.0100 (token 10) | 1.03x | 0.0315 (token 10) | 0.0306 (token 10) | 0.97x |
| `[4-2048]` | 1/2 | 0.0082 (token 1) | 0.0088 (token 1) | 1.07x | 0.0158 (token 14) | 0.0162 (token 1) | 1.03x |
| `[4-2048]` | 2/2 | 0.0097 (token 10) | 0.0100 (token 10) | 1.03x | 0.0315 (token 10) | 0.0306 (token 10) | 0.97x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It
holds for both prompts in L-inf and in L2; the largest ratio above is 1.07x.

Token by token, the Neuron error is below 1.5 × the CPU BF16 error at every
generated token of both prompts, in both cases. The largest L-inf ratio is
1.34x (prompt 2, token 9: 0.0081 against 0.0061) and the largest L2 ratio is
1.45x (prompt 1, token 4: 0.0087 against 0.0060). The other checks that the
log prints for information are `pp_tok_linf_1.5x` 2/2, `pp_tok_l2_1.5x` 2/2,
`pp_static_0.03` 2/2 and `pp_static_0.05` 2/2, and, across prompts,
`agg_linf_1.5x` and `agg_l2_1.5x` PASS and `agg_linf_1.2x` and `agg_l2_1.2x`
FAIL. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal, as the server
returned it. The smoke checks that each request returns a non-empty output;
it does not compare the text with a reference. Each request returned 32
completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.Paris is the capital of France. It is a city that is '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n == 0:\r\n        return 0\r\n    elif n == 1:\r\n      '` |

One more request sent all 3 prompts at `max_tokens` 16. It returned a prefix
of each output above:
`' Paris.Paris is the capital of France. It is a city that is known'`,
`' 6, 7, 8, 9, 10,'` and `'\r\n    if n == 0:\r\n        return 0'`.

### Exceptions

Not tested or not supported:

- TP sizes other than 4 on Neuron (TP 2 and TP 4 run in the CPU unit tests,
  and TP 8 is only built there), LNC 2, more than one node, Trn3, and vLLM
  Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 13 tokens, each with 16 generated tokens). The long-prompt serve
  smoke (one 1,454-token prompt, 512 generated tokens) checks only the token
  counts and the finish reason, not the logits or the text. Model lengths
  other than 2048, up to 32768, are untested. The CPU RoPE test checks the
  tables to position 32767, but no Neuron run goes past 2048 positions. Model
  lengths above 32768 are refused.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  prompt embeddings, speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Chat-template prompts. The tests send plain-text prompts.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
