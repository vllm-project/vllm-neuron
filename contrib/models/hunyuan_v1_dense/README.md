# HunYuan Dense V1 (Hunyuan-7B-Instruct, Text)

[Hunyuan-7B-Instruct](https://huggingface.co/tencent/Hunyuan-7B-Instruct)
(`HunYuanDenseV1ForCausalLM`) is a dense decoder-only chat model with about
7.5B parameters: 32 layers, hidden size 4096, grouped-query attention with 32
query and 8 KV heads of size 128 and a per-head QK-norm that runs after RoPE,
dynamic NTK-alpha RoPE (theta 10,000, alpha 1,000, 32768 positions), a SiLU
gated MLP of size 14336, RMSNorm and a 128,167-entry vocabulary with the LM
head tied to the embedding.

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
pip install -e contrib/models/hunyuan_v1_dense
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find the model with no other setup. It
registers two things:

- `HunYuanDenseV1ForCausalLM`. vLLM 0.32.0 maps this architecture string to
  its Transformers backend. While this folder is installed, the Neuron
  implementation replaces that mapping for every checkpoint with this
  architecture string.
- The `hunyuan_v1_dense` tokenizer mode (`src/tokenizer.py`), which adds the
  checkpoint's BOS token to plain-text prompts (see "Prompt format" below).
  vLLM uses it only when `--tokenizer-mode hunyuan_v1_dense` (or
  `tokenizer_mode=` in `LLM(...)`) selects it.

`pip uninstall vllm-neuron-contrib-hunyuan-v1-dense` removes both.

The Neuron implementation accepts less than vLLM's Transformers backend: BF16
checkpoints only, no cross-layer attention (`use_cla`), the QK-norm on, no
attention or MLP bias, the `default` or the `dynamic` (NTK-alpha) RoPE type,
no `inputs_embeds`, and TP sizes that divide the 32 query heads, the 8 KV
heads (or a multiple of them) and the 14336 MLP columns. The factory and the
model raise a `ValueError` for any other of these settings (see Example
Checkpoints). The implementation has no code for LoRA or pipeline
parallelism.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
vllm serve tencent/Hunyuan-7B-Instruct \
    --revision 6fd6ecb05e76589bc43b79f49e3619445c6b4593 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --tokenizer-mode hunyuan_v1_dense \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: each rank holds 4
  of the 32 query heads and 1 of the 8 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 8 uses 8 of them (8 physical
  NeuronCores, 12 GiB of HBM per rank). The BF16 weights are about 2 GB per
  rank. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it
  explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` without
  `kv_segment_size_buckets`, because a later prefill step would then not read
  the earlier ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request. The server reads the checkpoint's `generation_config.json`
  (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05) as request
  defaults; the greedy on-device sampler uses none of them.
- `--tokenizer-mode hunyuan_v1_dense` adds the BOS token to plain-text
  prompts (next section).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tencent/Hunyuan-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

#### Prompt format

Hunyuan-7B-Instruct starts a sequence with `<|startoftext|>`, the BOS token of
its tokenizer (id 127958): its chat template puts it at the start of the
conversation and before every user turn that does not directly follow the
system prompt. The checkpoint's tokenizer never adds the BOS token itself, so
with vLLM's default tokenizer mode a plain-text `/v1/completions` prompt
reaches the model without it.

The `hunyuan_v1_dense` tokenizer mode loads the same tokenizer with
`add_bos_token=True`, so every prompt that vLLM tokenizes with special tokens
starts with `<|startoftext|>`: `/v1/completions` and `/tokenize` requests
(their `add_special_tokens` defaults to true in vLLM 0.32.0) and
`LLM.generate` on text. Chat requests are unchanged, because vLLM tokenizes
the rendered chat template without special tokens (`add_special_tokens`
defaults to false for `/v1/chat/completions`) and the template already holds
the marker. Without the tokenizer mode, write the marker into a completion
prompt yourself: `"prompt": "<|startoftext|>The capital of France is"`.

For questions and instructions, use the chat endpoint, which applies the chat
template. The model can reason before it answers, so leave room in
`max_tokens`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tencent/Hunyuan-7B-Instruct",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 256
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/hunyuan_v1_dense),
# the plugin entry point registers HunYuanDenseV1ForCausalLM and the
# hunyuan_v1_dense tokenizer mode in every vLLM process.
llm = LLM(
    model="tencent/Hunyuan-7B-Instruct",
    revision="6fd6ecb05e76589bc43b79f49e3619445c6b4593",
    tokenizer_mode="hunyuan_v1_dense",
    tensor_parallel_size=8,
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
register the factory and the tokenizer mode before you construct `LLM(...)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a
custom model with vLLM?"):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/hunyuan_v1_dense/src/, under the name you gave it.
from your_package.factory import HunYuanDenseV1ForCausalLM
from your_package.tokenizer import register_tokenizer_mode

ModelRegistry.register_model("HunYuanDenseV1ForCausalLM", HunYuanDenseV1ForCausalLM)
register_tokenizer_mode()  # for tokenizer_mode="hunyuan_v1_dense"
```

That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_hunyuan_e2e.py`). The
`VLLM_NEURON_*` environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/tencent/Hunyuan-7B-Instruct> at revision
  `6fd6ecb05e76589bc43b79f49e3619445c6b4593`, the revision that the tests and
  the commands above pin (BF16, four safetensors files, about 15 GB). The
  checkpoint is under the Tencent Hunyuan Community License Agreement, not an
  open-source license: it does not apply in the European Union, the United
  Kingdom or South Korea, it requires a separate license from Tencent for a
  licensee with more than 100 million monthly active users, and it includes an
  acceptable use policy. Read the `LICENSE` file of the checkpoint before you
  use it.

Other `HunYuanDenseV1ForCausalLM` checkpoints are untested, among them
`tencent/Hunyuan-7B-Pretrain` (the base model of this checkpoint) and the
other sizes of the family. Check them against the list below.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16;
- cross-layer attention (`use_cla: true`);
- a checkpoint without the QK-norm (`use_qk_norm: false`);
- a bias on the attention or the MLP projections (`attention_bias`,
  `mlp_bias`);
- a RoPE type other than `default` or `dynamic`, or a `dynamic` RoPE without
  an `alpha` value;
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 32 query heads, the 8 KV
heads (or a multiple of them) and the 14336 MLP columns, and it refuses
`inputs_embeds`.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`HUNYUAN_7B_CHECKPOINT_PATH` (a local snapshot of the pinned revision, the
directory itself or its `files/` subdirectory). Without it, it downloads the
pinned revision from the HuggingFace hub (about 15 GB).

```bash
HUNYUAN_7B_CHECKPOINT_PATH=/path/to/Hunyuan-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined in
the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. The reference
tokenizer is loaded with `add_bos_token=True`, so both prompts start with
`<|startoftext|>` (7 and 12 tokens), the token ids that the
`hunyuan_v1_dense` tokenizer mode gives a `/v1/completions` request. The
engine gets these token ids directly, so the test does not run the tokenizer
mode itself; the CPU unit tests do. Each prompt prefills in one step
(`max_num_batched_tokens` 2048, segmented prefill off).

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The model scores 128,167 ids, and the tokenizer has 127,957 base tokens
(128,166 with the added tokens). The test therefore requests the logits of
all 128,167 ids (`_full_vocab_generate_fn`), so that every row has the width
of the HF reference, and it turns detokenization off, because id 128166 has
no token in the tokenizer.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage, on
the host CPU of the `trn2.48xlarge` of the validation report, with
`VLLM_NEURON_CPU_MODE=1` (default `neuron_native` backend) and
`HUNYUAN_7B_CHECKPOINT_PATH` set to a local snapshot of the pinned revision:
50 passed, 0 failed, 0 skipped (114.43 s). Without
`HUNYUAN_7B_CHECKPOINT_PATH`, the two full-checkpoint loading cases of
`test_loading.py` skip.

- `test_factory.py` (no checkpoint): the registration contract (the factory
  that `src/` exports passes vLLM's model-protocol checks, and the
  `pyproject.toml` entry point registers it), the `hunyuan_v1_dense`
  tokenizer mode (the plugin registers it with vLLM's tokenizer and renderer
  registries, and it adds the BOS token only when special tokens are
  requested), the factory checks of the list above, the prefill chunking
  check, the config parse of both RoPE layouts (`rope_scaling` and the
  transformers 5 `rope_parameters`), the NTK-alpha RoPE against the
  HuggingFace rotary embedding (positions to 32767), the vocabulary padding
  and the pad-logit mask, the paged KV write (each head to its slot, padding
  slots of -1 to the null block), the shipped KV-cache and RoPE helpers that
  `src/` imports, and the checkpoint mappings.
- `test_tiny_hunyuan_e2e.py` (no checkpoint): writes a 2-layer random-weight
  checkpoint with an odd vocabulary (257) and runs the full vLLM offline
  pipeline on CPU with the NKI simulator on (`NKI_SIMULATOR=1`): at TP 2 and
  TP 1 with 8 greedy tokens; at TP 2 a 900-token prompt prefilled in two
  512-token steps through segmented attention, and the same prompt in one
  step, each with the logits of the first generated token within 0.05 of the
  HF FP32 model (the largest absolute error divided by the largest absolute
  HF logit); and at TP 2 a text prompt through
  `tokenizer_mode="hunyuan_v1_dense"`, which reaches the engine with the BOS
  token first.
- `test_loading.py`: the transport of the load report from the workers, and
  (with `HUNYUAN_7B_CHECKPOINT_PATH`, skipped otherwise) a load of all 32
  layers of the real checkpoint at TP 1 and TP 8 on CPU, which compares the
  embedding, LM-head, norm, QKV, O and MLP shards of every rank with the
  safetensors files.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_hunyuan_v1_dense_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/hunyuan_test_utils.py` holds the
shared helpers (the pinned revision, checkpoint resolution and the tiny
tokenizer). `test/conftest.py` puts the `test/` directory on `sys.path`,
provides the `dist_cleanup` fixture, and shuts down the plugin's `MPExecutor`
worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the tests and the code in
this folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [tencent/Hunyuan-7B-Instruct](https://huggingface.co/tencent/Hunyuan-7B-Instruct)
at revision `6fd6ecb05e76589bc43b79f49e3619445c6b4593`, the revision that the
tests pin. The CPU unit tests and the integration test read a local snapshot
of that revision through `HUNYUAN_7B_CHECKPOINT_PATH`. The server read the
Hub id with `--revision 6fd6ecb05e76589bc43b79f49e3619445c6b4593`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance, and the
environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server set `"logical_nc_config": 1`, and the plugin logs in both:
`NEURON_LOGICAL_NC_CONFIG is 2, but additional_config.logical_nc_config is 1. The LNC degree is 1. Set only one of the two, or set both to the same value.`
Every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
1.87 GiB of model weights per rank. TP 8 uses 8 of the 128 logical
NeuronCores of the instance. vLLM logs a KV cache of 217,024 tokens. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references on the host CPU, and the second case read them back from the
golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend, `HUNYUAN_7B_CHECKPOINT_PATH` set (so the full-checkpoint loads at TP 1 and TP 8 run too) | 50 passed, 0 failed, 0 skipped (114.43 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 7 and 12 tokens (with the BOS token) × 16 greedy tokens, on-device greedy sampling | PASSED (114.767 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, and one argmax divergence (prompt 2, generated token 3) with a Neuron logit gap of 0.0625, within the 1-ULP bound. The aggregate σ-ratio, 0.9320, is also ≤ 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (122.281 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, and two argmax divergences (prompt 2, generated tokens 3 and 9, in all 4 rows) with Neuron logit gaps of 0.0625 and 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 0.9544, is also ≤ 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/hunyuan_v1_dense` (the entry point `hunyuan_v1_dense_neuron.plugin:register` registers the model and the tokenizer mode) | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,728-token prompt (a synthetic ledger of 55 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,728 prompt tokens, 256 completion tokens, `finish_reason` `length`, 2.9 s |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The prompt and the
completion together fill 1,984 of the 2,048 positions, and the prompt
prefills in one step. The first 60 characters of the completion are
`'\nThe following is the detailed report on the transactions fo'`. The part of
the completion that the run records (its first 400 and last 200 characters)
lists dated entries, for example `- Day 126: Received 955 units of tea (road muddy)`,
under a `Depot in Quito:` heading; the smoke does not check the content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0072 at token 6 | 0.0142 at token 3 | 0.0203 at token 4 | 0.0209 at token 4 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0104 at token 9 | 0.0119 at token 7 | 0.0143 at token 2 | 0.0163 at token 7 | 0.0625 (one divergence, at token 3) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0131 at token 6 | 0.0149 at token 2 | 0.0162 at token 3 | 0.0195 at token 3 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0132 at token 2 | 0.0132 at token 2 | 0.0159 at token 7 | 0.0155 at token 2 | 0.0625 at token 3 and 0.0000 at token 9, in each of the 4 rows |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows, but
they differ from the `[1-2048]` maxima. The two cases run separately compiled
graphs (for 1 and for 4 sequences). The log prints the same errors against
FP32 in both cases for generated token 0, which comes from the prefill, and
different ones for every later token. Before it compares, the validator
removes a constant shift from the logits; the largest shift was 0.021382
(prompt 1) and 0.024398 (prompt 2) in `[1-2048]`, and 0.026716 and 0.024398
in `[4-2048]`. The FP32 reference continues the prompts with
`' blue.ink.ink()_()_()_()_()_()'` and
`' ink, metal type, ink, inkblot, printing press mechanism,'` (token ids
`[6437, 13, 771, 13, 771, 368, 62, 368, 62, 368, 62, 368, 62, 368, 62, 368]`
and `[220, 771, 11, 9501, 955, 11, 27513, 11, 27513, 2067, 354, 11, 18991, 3577, 17383, 11]`;
771 is `ink` and 27513 is ` ink`).

At generated token 3 of prompt 2, in both cases and in every batch row of
`[4-2048]`, the token that Neuron picked greedily is not the argmax of the
CPU BF16 reference. The validator measures the gap between Neuron's logits
for the two tokens: it is 0.0625, and a gap of up to 1 BF16 ULP passes. In
`[1-2048]` the log shows one generate call per prompt, so the validator never
had to prompt again: at token 3 of prompt 2 the Neuron token is the FP32
token, and the CPU BF16 reference is the one that differs from FP32. In
`[4-2048]`, prompt 2 also diverges at token 9, with a gap of 0.0000 (the two
tokens tie in Neuron's BF16 logits), and the log shows two generate calls for
prompt 2: at one position the Neuron greedy token differs from the FP32 token,
and the validator prompts again from there along the FP32 tokens (teacher
forcing). The log prints the gaps but not that position, the two token ids or
their FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 0.9320 in `[1-2048]` and
0.9544 in `[4-2048]`, so the σ-ratio rule passes both cases as well. `agg_bc`
is FAIL in both: the cross-prompt Bhattacharyya coefficient is below 0.99 at
generated tokens 1 to 3 in `[1-2048]` (lowest 0.9384, token 1) and 1 to 5 in
`[4-2048]` (lowest 0.9445, token 1). The test asserts only `result.passed`;
the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the
log prints for information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0156 (token 3) | 0.0131 (token 5) | 0.84x | 0.0108 (token 15) | 0.0093 (token 15) | 0.86x |
| `[1-2048]` | 2/2 | 0.0126 (token 3) | 0.0120 (token 14) | 0.95x | 0.0106 (token 3) | 0.0102 (token 14) | 0.96x |
| `[4-2048]` | 1/2 | 0.0156 (token 3) | 0.0187 (token 2) | 1.20x | 0.0108 (token 15) | 0.0132 (token 2) | 1.22x |
| `[4-2048]` | 2/2 | 0.0126 (token 3) | 0.0131 (token 14) | 1.04x | 0.0106 (token 3) | 0.0099 (token 5) | 0.93x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases; the largest ratio above is 1.22x.

Token by token, in `[1-2048]` the Neuron error stays below 1.5 × the CPU BF16
error at every token of both prompts: the largest ratios are 1.25x in L-inf
(prompt 2, token 4: 0.0115 against 0.0092) and 1.14x in L2 (prompt 2, token
8: 0.0072 against 0.0063), and every per-token check that the log prints for
information is 2/2 (`pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`, `pp_tok_linf_2.0x`,
`pp_tok_l2_2.0x`). In `[4-2048]`, prompt 1 has one token above 1.5x: token 2,
at 4.00x in L-inf (0.0187 against 0.0047) and 3.02x in L2 (0.0132 against
0.0044), where `[1-2048]` has 0.83x and 0.65x. The largest ratios of prompt 2
in `[4-2048]` are 1.42x (L-inf) and 1.26x (L2), both at token 5. So in
`[4-2048]` the per-token checks are 1/2 at both 1.5x and 2.0x, and the
cross-prompt checks
`agg_linf_1.2x`, `agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` are FAIL
(at token 2 the largest Neuron error is 1.78x the largest CPU BF16 error in
L-inf and 1.66x in L2); in `[1-2048]` all four are PASS. The static checks
`pp_static_0.03` and `pp_static_0.05` are 2/2 in both cases. The test does
not assert any of these.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference. Each request returned 32 completion tokens. The server
counted 6, 15 and 5 prompt tokens: the checkpoint's tokenizer splits the
three prompts into 5, 14 and 4 tokens, and the `hunyuan_v1_dense` tokenizer
mode adds the BOS token.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris,ink. The capital of France is Paris,ink. The capital '` |
| `1, 2, 3, 4, 5,` | `' ink>\nOkay, the user provided the numbers 1, 2, 3, 4, 5. I n'` |
| `def fibonacci(n):` | `' \n   ink>\nOkay, I need to write aink the fibonacci function.'` |

One more request sent all 3 prompts at `max_tokens` 16. For each prompt, its
output is a prefix of the full 32-token output of the single request.

The outputs contain the fragment `ink` inside the text (`Paris,ink.`,
`write aink the`), and outputs 2 and 3 contain `ink>` followed by reasoning
text (`Okay, ...`). The model writes its reasoning between `<think>` and
`</think>` (see the model card), and the checkpoint's tokenizer splits
`<think>` into `<th`, `ink` and `>` (ids 14023, 771 and 29); no output
contains `<th`. The CPU FP32 HuggingFace reference of the integration test
(the built-in `HunYuanDenseV1ForCausalLM` of transformers 5.17.0) generates
token 771 as well, for both logit-test prompts (above), so the fragment is not
specific to Neuron. The logit test shows that the Neuron logits follow that
reference; it does not compare the reference with another implementation of
the model. No test checks the chat endpoint, which applies the chat template.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `HunYuanDenseV1ForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Dense decoder, BF16, adapted from the plugin's Qwen3 model |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 7 and 12 tokens (with the BOS token), plus 16 generated tokens; the long-prompt serve smoke runs one 1,728-token prompt with 256 generated tokens and checks only the token counts and the finish reason; the accuracy of longer prompts is untested |
| Prefill | One step per prompt (segmented prefill off) |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Tokenizer | `--tokenizer-mode hunyuan_v1_dense` (adds the BOS token to plain-text prompts) |
| Registration | `pip install -e contrib/models/hunyuan_v1_dense` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--tokenizer-mode hunyuan_v1_dense`, and `logical_nc_config`, `on_device_sampling_config` and `num_batched_tokens_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  sizes on Neuron (TP 1 and TP 2 run only in the CPU unit tests), LNC 2 and
  more than one node are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 12 tokens, each with 16 generated tokens) is untested. The
  long-prompt serve smoke (one 1,728-token prompt, 256 generated tokens)
  checks only the token counts and the finish reason, not the logits or the
  text. Model lengths other than 2048, up to the 32768 positions of the
  config, are untested. The CPU RoPE test checks the tables to position
  32767, but no Neuron run goes past 2048 positions.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Chunked prefill with segmented prefill runs only in the CPU unit tests, not
  on Neuron.
- The tokenizer mode runs in the CPU unit tests and in the serve smoke, where
  the prompt token counts include the BOS token; the integration test feeds
  the token ids that it produces. The chat endpoint and the chat template are
  not exercised by any test.
- No test compares the HuggingFace reference with another implementation of
  the model. The reference and the Neuron outputs both contain the `ink`
  fragment described under Serve smoke.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`), the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and
  `generation_config="vllm"`.
- Not tested: quantization (a non-BF16 checkpoint is refused), the FP8 KV
  cache, prefix caching, LoRA, speculative decoding, pipeline parallelism,
  non-greedy on-device sampling, sampling without on-device sampling,
  asynchronous scheduling, and a dataset accuracy evaluation.
- Other `HunYuanDenseV1ForCausalLM` checkpoints are untested.
