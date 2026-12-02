# Phi-4-multimodal (Text)

[Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
(`Phi4MMForCausalLM`) takes text, image and audio input. Its language model is
a dense Phi-3 style decoder with about 3.8B parameters: 32 layers, hidden size
3072, grouped-query attention with 24 query and 8 KV heads of size 128, a
fused QKV projection, partial rotary embedding on 96 of the 128 head dims with
LongRoPE scaling (short and long factors, 4096 original positions, 131072
positions), a SiLU gated MLP of size 8192 with a fused gate/up projection,
RMSNorm and a 200064-entry vocabulary with an LM head tied to the embedding.
The checkpoint also holds an image encoder, an audio encoder and vision and
speech LoRA adapters on the decoder projections.

This folder serves the **text decoder only, for text input**, with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
It loads the base weights of the decoder and does not load the encoders or
the LoRA adapters. `src/README.md` describes the implementation, the kernels
it uses and the status of each feature.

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
registers `Phi4MMForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. `pip uninstall vllm-neuron-contrib-phi4mm` removes it.

vLLM ships its own `Phi4MMForCausalLM`. While this folder is installed, the
Neuron text decoder replaces vLLM's class for this architecture string. The
two differ: vLLM's class implements vLLM's multimodal and LoRA interfaces
(image and audio input, and the vision and speech adapters); the Neuron class
implements neither. vLLM therefore serves the checkpoint as a text-only
model, and the outputs are those of the base decoder, which is also what the
HF model computes for text input (its text mode unsets the LoRA adapter).

The Neuron implementation accepts BF16 checkpoints only, no quantization, a
BF16 KV cache, full causal attention (a `sliding_window` no smaller than
`max_position_embeddings`), the `longrope` or default RoPE, the tied LM head,
and TP sizes that divide the 24 query heads, divide the 8 KV heads or are a
multiple of them, and divide the 8192 MLP columns and the vocabulary (TP 1, 2,
4 and 8). The factory and the model raise a `ValueError` for any other of
these settings (see Example Checkpoints). The implementation has no code for
pipeline parallelism.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 4096-token model length):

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
- `--trust-remote-code`: `config.json` has `model_type` `phi4mm`, which the
  transformers of vLLM Neuron 0.32.0.1.3.0 does not ship, so it loads the
  config only through `configuration_phi4mm.py` of the checkpoint repository.
  The Neuron class does not use the remote modeling code.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: each rank holds 3
  of the 24 query heads and 1 of the 8 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 8 uses 8 of them (8 physical
  NeuronCores, 12 GiB of HBM per rank). The text decoder has about 7.7 GB of
  BF16 weights, about 1.1 GB per rank at TP 8 (the decoder shard plus a
  vocabulary shard each of the embedding and the tied LM head); in the
  validation run each worker logs 1.04 GiB of model weights. LNC 1 is the
  default of vLLM Neuron 0.32.0.1.3.0; the key sets it explicitly, because a
  Kubernetes Neuron device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 4096` is the model length of the integration test, and
  `original_max_position_embeddings` of the config. Like vLLM's own LongRoPE
  embedding, the implementation picks the LongRoPE factor set once from the
  model length: the short factors up to 4096, the long factors above it. The
  long factors and every model length other than 4096 are untested on Neuron.
  The config has 131072 positions, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is not
  needed up to that length.
- `--max-num-batched-tokens 4096` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [4096]` compiles one prefill graph, so a
  shorter prompt is padded to 4096 tokens, and `num_seqs_buckets: [1, 4]`
  compiles decode graphs for 1 and 4 sequences. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` without
  `kv_segment_size_buckets`, because a later prefill step would then not read
  the earlier ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

The checkpoint declares a 262144-token sliding window and 131072 positions,
so the window never applies, and the command needs no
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

# With this folder installed (pip install -e contrib/models/phi4mm), the
# plugin entry point registers Phi4MMForCausalLM in every vLLM process.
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

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("Phi4MMForCausalLM", Phi4MMForCausalLM)` (option
1 in [contrib/README.md](../../README.md), "How do I register a custom model
with vLLM?"). That registration reaches vLLM's engine-core and worker
processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/Phi-4-multimodal-instruct> at revision
  `93f923e1a7727d1c4f446756212d9d3e8fcc5d81`, the revision that the tests and
  the commands above pin (BF16, three safetensors files, about 11 GB with the
  encoders; MIT license). The tests download the three weight files and the
  configuration and tokenizer files, not the LoRA adapter folders or the
  examples.

Other checkpoints with this architecture string are untested.
`microsoft/Phi-4-mini-instruct` has the same decoder geometry but declares
`Phi3ForCausalLM`, a different architecture string, and stores unwrapped
projection weights, so this folder does not serve it.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- `attention_bias`, `mlp_bias` or `lm_head_bias`;
- a `hidden_act` other than `silu`;
- untied word embeddings;
- a `sliding_window` smaller than `max_position_embeddings`;
- a RoPE type other than `longrope` or the default;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 24 query heads, the 8 KV
heads (or a multiple of them), the 8192 MLP columns and the vocabulary, and a
partial rotary layout with an odd number of rotary or pass-through dims.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `PHI4MM_CHECKPOINT_PATH`
(a local directory). Without it, it downloads the weight files and the
configuration and tokenizer files of the pinned revision from the HuggingFace
hub (about 11 GB).

```bash
PHI4MM_CHECKPOINT_PATH=/path/to/Phi-4-multimodal-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4mm/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 4096-token model length. It has two short prompts, defined in
the test file: `"The color of the sky is"` (6 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens). Each
prompt prefills in one step (`max_num_batched_tokens` 4096, segmented prefill
off), and the engine uses the LongRoPE short factors.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The HF reference is the `Phi3ForCausalLM` that transformers ships, built from
the text fields of `config.json` and loaded with the base weights of the
checkpoint (`load_reference_model` in `test/phi4mm_test_utils.py`). The
remote modeling code of the checkpoint builds its LoRA adapters with `peft`,
which the vLLM Neuron 0.32.0.1.3.0 image does not install. The text path of
that code is the Phi-3 decoder with the base weights, which is what the
reference computes. `test/unit/test_tiny_e2e.py` runs the model against this
loader on a tiny checkpoint with the key layout of the real one, and
`test/unit/test_components.py` compares the rotary tables with the
transformers Phi3 rotary embedding. The golden cache key carries the variant
`transformers-phi3-base-weights-rev-93f923e1a772`.

The model scores 200064 ids, and the tokenizer has 200029 tokens. The test
therefore requests the logits of all 200064 ids (`_full_vocab_generate_fn`),
so that every row has the width of the HF reference.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware. `test_checkpoint_mapping_coverage` reads the pinned
`model.safetensors.index.json` (about 200 KB, from `PHI4MM_CHECKPOINT_PATH`
or downloaded); no other test downloads anything:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4mm/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on
the host CPU of a `trn2.48xlarge` (CPU mode, default `neuron_native`
backend): 66 passed, 0 failed, 0 skipped (`test_loading.py` 46,
`test_components.py` 16, `test_tiny_e2e.py` 4).

- `test_loading.py`: the plugin entry point and vLLM's model protocol checks
  (a text generation model, not a multimodal one), the config parse of the
  pinned `config.json` fields (and of the transformers 5 `rope_parameters`
  and `dtype` layout), the factory checks (dtype, quantization, biases,
  activation, untied embeddings, sliding window, RoPE type, KV cache dtype,
  and chunked prefill without segmented prefill), the LongRoPE factor set
  that the factory selects from the engine's model length, the TP size checks
  (heads, KV heads, MLP columns, vocabulary), the checkpoint mapping coverage
  at TP 8 against the pinned index (every parameter mapped; the only unread
  keys are the LoRA adapters and the encoders), the fused QKV loader (with the
  RoPE head permutation) and gate/up loader at TP 1 to 8, the loaders built
  under `torch.device("meta")`, and a TP 2 load of a tiny random-weight
  checkpoint through `load_weights`.
- `test_components.py`: the RoPE head permutation; the rotary tables and the
  rotated Q against the rotary embedding of the transformers Phi3 model with
  the real config, for the short factors (positions below 4096) and the long
  factors (positions 4096 to 8191); the rotary module built on meta traces to
  a graph that reads no buffer or tensor constant; the float32-output MLP of
  `src/mlp_fp32_out.py` reaches the CTE kernel in its PREFILL mode at decode
  token counts with the tokens padded to the LNC degree (kernel stubbed, LNC
  1 and 2), runs the real nkilib kernel in the NKI simulator at the TP 8 shapes
  of one rank (1, 4 and 256 tokens) and passes the three-way check
  (`assert_close_three_way`, default bounds) against an FP32 computation with
  the torch fallback as the BF16 reference, and keeps the float32 sum in the
  fallback; and `Phi4MMMLP` at TP 2 reduces float32 partial sums and casts to
  BF16 once.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint, with the raw logits of every vocabulary id checked against the
  reference loader of the integration test. Two cases: a 37-token prompt with
  the short factors, and a 70-token prompt past `original_max_position_embeddings`
  64 with the long factors. Each runs once through the NKI kernels in the
  simulator (`NKI_SIMULATOR=1`) and once through the torch fallbacks.

The tiny checkpoint has the key layout of the real one (base weights under
`base_layer`, nonzero vision and speech LoRA tensors, an encoder tensor), 2
layers, hidden size 512, 4 query and 2 KV heads of size 128 (2 query heads and
1 KV head per rank at TP 2, as the real model has 3 and 1 at TP 8), 96 rotary
dims, LongRoPE factors that differ from 1, an MLP size of 1024 and a
512-entry vocabulary with the tied LM head. Its `config.json` has
`model_type` `phi3`, so that it loads without remote code.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_phi4mm_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/phi4mm_test_utils.py` holds the shared helpers
(the pinned config fields, checkpoint resolution, the tokenizer, the HF
reference and the tiny checkpoint). `test/conftest.py` puts the `test/`
directory on `sys.path` and shuts down the plugin's `MPExecutor` worker pool
when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The component checks run in CPU
mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 8 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
at revision `93f923e1a7727d1c4f446756212d9d3e8fcc5d81`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `PHI4MM_CHECKPOINT_PATH`. The server read the Hub id with
`--revision 93f923e1a7727d1c4f446756212d9d3e8fcc5d81`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment and set `"logical_nc_config": 1`. Every worker logs `trn2, LNC 1`,
12.00 GiB of HBM per logical NeuronCore and 1.04 GiB of model weights per
rank. TP 8 uses 8 of the 128 logical NeuronCores of the instance. vLLM logs a
KV cache of 217,024 tokens in both test cases and in the server. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references on the host CPU, and the second case read them back from the
golden cache. The transformers load report of the reference lists the
encoder and LoRA adapter tensors of the checkpoint as unexpected keys and no
missing key.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 66 passed, 0 failed, 0 skipped (45.13 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, BF16, batch 1, model length 4,096 (LongRoPE short factors), each prompt prefilled in one step (one 4,096-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (163.347 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound and the argmax bound; one argmax divergence within 1 ULP (prompt 1, token 11, Δ 0.0000). The aggregate σ-ratio is 1.3738, above 1.0, so the σ-ratio rule does not pass the case; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 1/2 (not asserted) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (238.861 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound and the argmax bound; argmax divergences within 1 ULP at tokens 11 (Δ 0.0000) and 15 (Δ 0.5000) of prompt 1, in each of the 4 rows. The aggregate σ-ratio is 1.4576, above 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 1/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1`, after `pip install --no-deps -e contrib/models/phi4mm` (the entry point `phi4mm_neuron.plugin:register` registers the model, and the workers log the module `phi4mm_neuron.model`) | passed (3/3 prompts): 23, 32 and 32 completion tokens |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 3,769-token prompt (a synthetic ledger of 139 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 3,769 prompt tokens, 256 completion tokens, `finish_reason` `length`, 3.3 s |

The long-prompt smoke checks only the prompt length (at least 3,584 tokens)
and the completion length (256 tokens); the logit test is the accuracy
check. The model length of 4,096 selects the LongRoPE short factors, and the
prompt and the completion (4,025 tokens) stay within it. The first 60
characters of its completion are
`' The ledger above contains records of various transactions a'`.
The completion then lists entries under depot headings, starting with
`**Quito Depot:**`, until the 256-token limit (the request sets
`ignore_eos`); the smoke does not check the content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0134 at token 6 | 0.0139 at token 3 | 0.0139 at token 3 | 0.0139 at token 3 | at token 11, Δ 0.0000 |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0137 at token 10 | 0.0137 at token 10 | 0.0186 at token 10 | 0.0186 at token 10 | none (max 0.0000) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0140 at token 3 | 0.0140 at token 3 | 0.0140 at token 3 | 0.0140 at token 3 | at token 11, Δ 0.0000, and token 15, Δ 0.5000, in each of the 4 rows |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0133 at token 7 | 0.0133 at token 7 | 0.0133 at token 7 | 0.0158 at token 7 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-4096]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-4096]`. In `[4-4096]` the per-row maxima are the same in all 4 rows; they
differ from the `[1-4096]` maxima. Before it compares, the validator removes
a constant shift from the logits; the largest shift was 0.121381 (prompt 1)
and 0.207661 (prompt 2) in `[1-4096]`, and 0.118497 and 0.150496 in
`[4-4096]`. The FP32 reference continues the prompts with
`" blue because of the way Earth's atmosphere scatters sunlight. During the day, sunlight"`
and `' The invention of the printing press by Johannes Gutenberg in the mid-15th century'`.

An argmax divergence is a generated token where the Neuron greedy token
differs from the argmax of the CPU BF16 reference. Δ is the gap between the
Neuron logits of the two tokens, and the bound is 1 BF16 ULP at those logits.
The validator follows the FP32 greedy sequence and prompts again after the
first token where the Neuron greedy token differs from the FP32 token, unless
that is the last token. The log shows one generate call per prompt in both
cases, so the Neuron greedy tokens equal the FP32 greedy tokens at tokens 0
to 14 of both prompts, in every batch row. At token 11 of prompt 1 (the FP32
token `' During'`), in both cases, the Neuron token is therefore the FP32
token, the CPU BF16 argmax is another token, and the two Neuron logits are
equal to 4 decimals (Δ 0.0000): there the CPU BF16 reference, not Neuron,
leaves the FP32 sequence. At token 15 of prompt 1 (the FP32 token
`' sunlight'`), `[4-4096]` flags a divergence with Δ 0.5000 in all 4 rows and
`[1-4096]` does not, so at that token the batch-4 Neuron token differs from
the batch-1 Neuron token, which equals the CPU BF16 argmax. The log does not
print the logits of the candidate tokens, the CPU BF16 token or the ULP
value, and it does not show which of the two tokens at token 15 is the FP32
token.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 1.3738 in `[1-4096]` and
1.4576 in `[4-4096]`. It is above 1.0, so the σ-ratio rule does not pass
either case. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient is below 0.99 at tokens 1 to 14 in `[1-4096]` (lowest 0.8122,
token 7) and at tokens 1 to 7 and 9 to 14 in `[4-4096]` (lowest 0.5143,
token 4); token 0 prints 0.9900 in both. The test asserts only
`result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 2/2 and 1/2 in
both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-4096]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0147 (token 8) | 0.0107 (token 8) | 0.73x | 0.0111 (token 8) | 0.0075 (token 3) | 0.68x |
| `[1-4096]` | 2/2 | 0.0108 (token 0) | 0.0148 (token 10) | 1.37x | 0.0058 (token 15) | 0.0179 (token 10) | 3.09x |
| `[4-4096]` | 1/2 | 0.0147 (token 8) | 0.0117 (tokens 4 and 8) | 0.80x | 0.0111 (token 8) | 0.0122 (token 3) | 1.10x |
| `[4-4096]` | 2/2 | 0.0108 (token 0) | 0.0112 (token 10) | 1.04x | 0.0058 (token 15) | 0.0129 (token 10) | 2.22x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. For
L-inf it holds for both prompts in both cases. For L2 it holds for prompt 1
(0.68x and 1.10x) and not for prompt 2 (3.09x and 2.22x), and
`pp_max_l2_2.0x` is also 1/2.

Token by token, the largest Neuron / CPU BF16 ratios are 1.84x in L-inf
(`[1-4096]`, prompt 2, token 7: 0.0135 against 0.0074) and 4.48x in L2
(`[1-4096]`, prompt 2, token 10: 0.0179 against 0.0040), and 1.88x in L-inf
and 3.69x in L2 in `[4-4096]` (prompt 1, token 4: 0.0117 against 0.0062, and
0.0108 against 0.0029). The per-token checks that the log prints for
information are `pp_tok_linf_1.5x` 1/2, `pp_tok_l2_1.5x` 0/2,
`pp_tok_linf_2.0x` 2/2 and `pp_tok_l2_2.0x` 1/2 in `[1-4096]`, and 0/2, 0/2,
2/2 and 0/2 in `[4-4096]`; the static checks `pp_static_0.03` and
`pp_static_0.05` are 2/2 in both. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The Eiffel Tower is located in Paris. Therefore, the'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return "Input should be a positive'` |

The requests returned 23, 32 and 32 completion tokens. The first output ends
after 23 tokens with `' Therefore, the Eiffel Tower is in the capital of France.'`;
the smoke does not record the finish reason.

One more request sent all 3 prompts at `max_tokens` 16 and `temperature` 0.
For prompts 1 and 2 it returned a prefix of the single-request output. For
prompt 3 it returned `' \n    if n <= 1: \n        return n \n    else:'`,
which leaves the single-request output after `' \n    if n <= '`. The log
does not record the logits of that request, so it does not show how close
the two candidate tokens were.

### Exceptions

Not tested or not supported:

- Image and audio input, and the vision and speech LoRA adapters: not
  supported. The Neuron class serves text input with the base decoder only.
- TP sizes other than 8 on Neuron (TP 2 runs only in the CPU unit tests, and
  TP 1 and TP 4 are only built there), LNC 2, more than one node, Trn3, and
  vLLM Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens). The long-prompt
  serve smoke (one 3,769-token prompt, 256 generated tokens) checks only the
  token counts, not the logits or the text. Model lengths other than 4096
  are untested.
- The LongRoPE long factors (a model length above 4096) on Neuron. They run
  only in the CPU unit tests (the rotary tables, and the tiny checkpoint end
  to end).
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Chunked prefill with segmented prefill (`kv_segment_size_buckets`): the
  model has a segmented-attention prefill path, but no test runs it.
- Quantization (refused), the FP8 KV cache (refused), prefix caching,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference, not
  longer generations.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-4096]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
