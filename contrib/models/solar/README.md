# Solar Pro (solar-pro-preview-instruct)

Serve [solar-pro-preview-instruct](https://huggingface.co/upstage/solar-pro-preview-instruct)
(`SolarForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. Solar Pro is a dense decoder with
about 22.1B parameters: 64 layers, hidden size 5120, grouped-query attention
with 40 query and 10 KV heads of size 128, a SiLU gated MLP of size 17920,
RoPE with theta 10,000, a 2047-token sliding window and an untied
32128-entry LM head. It has the Llama decoder layout plus block skip
connections: before some layers the model stores the residual stream, and
before others it blends a stored state into it (`stored * 0.8 + hidden * 0.2`).
The implementation is in `src/`, and `src/README.md` describes the kernels and
the per-feature status.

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
pip install -e contrib/models/solar
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `SolarForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM 0.32 has its own
`SolarForCausalLM` class; while this folder is installed, the Neuron
implementation replaces it for every checkpoint with this architecture string
(`pip uninstall vllm-neuron-contrib-solar` removes it). Unlike vLLM's class,
the Neuron implementation has no sliding-window attention, so it refuses a
`--max-model-len` above 2047 (the largest length at which the window masks no
key; vLLM's class accepts up to 4096). It covers BF16 checkpoints only and has
no LoRA or pipeline parallelism.

The checkpoint ships its own config code, so every command below passes
`--trust-remote-code` (`trust_remote_code=True`).

### Serve with the OpenAI-compatible server

This is the command of the tested serve run:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve upstage/solar-pro-preview-instruct \
    --revision dd4bcf7006df9b1ce3f87711e702e4063832aae3 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2040 \
    --max-num-batched-tokens 2040 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2040]}}'
```

- The three timeouts (engine start, graph compile, model execution; defaults
  600 s, 600 s and 300 s) leave room for the first compile of the 64-layer
  graphs.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights, the remote config code and the tokenizer to
  the tested revision.
- TP 8 cannot split the 10 KV heads, so the model adds zero KV groups (see
  `src/README.md`, "Head padding"): each rank holds 8 query heads and 2 KV
  heads, about 6.2 GB of BF16 weights in the 12 GiB of HBM of a rank at
  `"logical_nc_config": 1`. LNC 1 is the 0.32.0.1.3.0 default; the key also
  overrides `NEURON_LOGICAL_NC_CONFIG=2` if the environment sets it.
- `--max-model-len 2040` is the largest multiple of the TP degree not above
  the 2047-token sliding window.
- `--max-num-batched-tokens` equals `--max-model-len`, so every prompt
  prefills in one step, and `num_batched_tokens_buckets: [2040]` compiles one
  prefill graph. Without segmented prefill (`kv_segment_size_buckets`) the
  factory refuses a smaller `--max-num-batched-tokens`. vLLM Neuron needs
  segmented prefill for prefix caching, hence `--no-enable-prefix-caching`.
- `all_greedy` makes the server sample greedily for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "upstage/solar-pro-preview-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="upstage/solar-pro-preview-instruct",
    revision="dd4bcf7006df9b1ce3f87711e702e4063832aae3",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2040,
    max_num_batched_tokens=2040,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2040],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("SolarForCausalLM", SolarForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
The registration reaches the engine core and the workers only through the
default `fork` start method.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/upstage/solar-pro-preview-instruct> at revision
  `dd4bcf7006df9b1ce3f87711e702e4063832aae3`, which the tests and the commands
  above pin (BF16, nine safetensors files, about 44.3 GB, with remote config
  and modeling code). The checkpoint is under the MIT license.

Other `SolarForCausalLM` checkpoints are untested. The factory refuses, with
a `ValueError`:

- a non-BF16 checkpoint, a `quantization_config`, or a `neuron_config`
  quantization other than `bf16`;
- a `hidden_act` other than `silu`, `attention_bias`, `mlp_bias` or tied word
  embeddings;
- a RoPE type other than `default`;
- a `hidden_size` that is not a multiple of 128 or of `num_attention_heads`;
- block skip connection lists with a layer index outside the model, a blend
  layer with no earlier store layer, or a `bskcn_tv` without exactly 2 values;
- a `max_model_len` above the `sliding_window` of the config (2047);
- a KV cache dtype other than BF16, or `fp8_packed_kv`;
- `max_num_batched_tokens` below `max_model_len` without segmented prefill;
- `neuron_config` data-parallel sizes above 1, and decode context
  parallelism.

vLLM refuses a TP size that does not divide the 40 query heads, and the model
refuses one that does not divide the 17920 MLP columns.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its logits against a HuggingFace reference. It needs 8
NeuronCores on one `trn2.48xlarge`. It reads the checkpoint from
`SOLAR_CHECKPOINT_PATH` (a local copy of the pinned revision) or downloads
the pinned revision from the HuggingFace hub (about 44 GB):

```bash
SOLAR_CHECKPOINT_PATH=/path/to/solar-pro-preview-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/solar/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

It has two cases, `[1-2040]` and `[4-2040]` (batch 1 and batch 4 at a
2040-token model length, each prompt prefilled in one step) and two prompts.
It validates the raw logits of 16 decoded tokens per prompt with
`multi_prompt_logit_validation` and the template's BF16 tolerance map,
asserts `result.passed` (every prompt within the map, or an aggregate check
passing), and sets the three timeouts under Usage unless they are set.

- **Reference.** The checkpoint's remote modeling code does not run with
  transformers 5.17 (it imports `SlidingWindowCache`, which transformers 5
  removed, and reads `config.rope_scaling["type"]`, while transformers 5
  fills `rope_scaling` with the default RoPE parameters instead of None). The
  reference is the transformers `LlamaForCausalLM` on the checkpoint weights
  with the block skip connections added as forward pre-hooks, under its own
  golden cache key; `test_reference_matches_remote_code` checks it against
  the remote modeling code on a tiny checkpoint.
- **Full vocabulary.** The tokenizer reports 32000 base ids and the model
  scores 32128 (with 128 added tokens), so the test packs the logits with its
  own `_full_vocab_generate_fn`: it requests all 32128 ids, sets `ignore_eos`
  so that vLLM decodes all 16 tokens, and turns off logprob detokenization.

The test does not need the `pip install`: it registers the factory before it
builds the engine, and the forked engine core and workers inherit the
registration, so it fails early when `VLLM_WORKER_MULTIPROC_METHOD` names a
start method other than `fork`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
config, the weight index, the tokenizer and the remote code of the pinned
revision (about 3 MB) from `SOLAR_CHECKPOINT_PATH` or the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/solar/test/unit/ -v --timeout=1800
```

- `test_solar_cpu.py` (66 tests): plugin registration and the entry point,
  the config parse, each factory refusal and the accepted configurations,
  the padded head counts at TP 1, 2, 4, 5, 8, 10, 16, 20 and 32, the QKV and
  o_proj shards with zero KV groups against the HF GQA layout, the per-rank
  attention shapes, the block skip connections against the checkpoint's
  layer loop, the padded-vocabulary logit and sampler masks, and the prefill
  KV write of a padding slot.
- `test_loading.py` (6 tests): the pinned config and weight index, the
  checkpoint mapping coverage and per-rank shapes at TP 8, a TP 2 and TP 4
  load of a tiny random-weight checkpoint put back together, and
  `load_weights` at TP 1.
- `test_reference.py` (3 tests): the remote modeling code against the
  integration test's reference on the tiny checkpoint, a check that the block
  skip connections change those logits, and the reference config.
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 on the
  tiny checkpoint, once through the NKI kernels in the simulator and once
  through the torch fallbacks. The raw logits pass when the L-inf error
  against FP32 is at most 5x that of the BF16 HF model (with a floor of 1% of
  the largest FP32 logit).

At TP 2 the tiny checkpoint (12 query and 3 KV heads, padded to 16 and 4) has
the per-rank head counts of solar-pro-preview-instruct at TP 8, including a
zero KV group. There is no `test/module/` directory; the component checks run
in CPU mode in `test/unit/`.

All tests load `src/` by file location through `test/_local_src.py` (module
name `contrib_solar_src`), and `test/conftest.py` puts `test/` on `sys.path`
and shuts down the plugin's `MPExecutor` worker pool at the end of the
session. Collect one contrib model folder per pytest invocation, or pass
`--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `upstage/solar-pro-preview-instruct` at the pinned revision
`dd4bcf7006df9b1ce3f87711e702e4063832aae3`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, host CPU of the instance | 77 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2040]` | TP 8, LNC 1, BF16, batch 1, model length 2,040, one 2,040-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED, two-way validation 2/2 prompts |
| `test_model_accuracy[4-2040]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, two-way validation 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,459-token prompt (a synthetic ledger of 40 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,459 prompt tokens, 512 completion tokens (1,971 of the 2,040 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2040]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 5 | 0.0063 at token 5 | 0.0083 at token 8 | 0.0094 at token 7 | none (max 0.0000) |
| `[1-2040]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0054 at token 10 | 0.0078 at token 15 | 0.0078 at token 12 | 0.0085 at token 13 | none (max 0.0000) |
| `[4-2040]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 5 | 0.0063 at token 5 | 0.0083 at token 8 | 0.0094 at token 7 | none in any of the 4 rows (max 0.0000) |
| `[4-2040]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0054 at token 10 | 0.0078 at token 15 | 0.0078 at token 12 | 0.0085 at token 13 | none in any of the 4 rows (max 0.0000) |

Both cases passed on the per-prompt two-way check (2/2 prompts within every
bound), not on the aggregate `agg_sigma_ratio` (1.1041 in both, above 1.0);
`agg_bc` failed in both, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2
in both. Errors are against the CPU BF16 reference (FP32 baseline) over 16
generated tokens per prompt and batch row (token 0 is the first); all 4 rows
of `[4-2040]` have the `[1-2040]` maxima.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n- The capital of Germany is Berlin.\n- The capital of'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

The long-prompt smoke checks the token counts and the finish reason only; its
completion starts `'\n\nThe ledger records trade activities from various depots ac'`.

### Exceptions

- **Not tested on device:** TP other than 8 (CPU unit tests only), LNC 2,
  multiple nodes, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context and batches:** logits are checked on two short prompts at length
  2,040, with the same prompt in every row of batch 1 and 4. Other lengths,
  batch sizes and mixed batches are untested; lengths above 2047 are refused.
- **Not tested:** prefix caching, chunked or segmented prefill, speculative
  decoding, non-greedy sampling, async scheduling and chat-template prompts.
- **Not supported:** quantized checkpoints and the FP8 KV cache (both
  refused), LoRA, prompt embeddings and pipeline parallelism.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not checked against a reference.
- **The offline `LLM(...)` example was not run as written**; the `[4-2040]` case
  uses the same parallelism, length, batch, LNC and prefill bucket arguments.
