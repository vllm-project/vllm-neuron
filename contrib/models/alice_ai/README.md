# AliceAI (AliceAI-Foundation-80B-A3B-Base)

Serve [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base)
(`AliceAIForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. AliceAI is a hybrid MoE decoder with
80B parameters, about 3B of them active for each token: 36 of its 48 layers
have a Kimi Delta Attention (KDA) mixer with a recurrent state, and the other
12 have gated full attention. Every layer has a top-10 mixture of 512 experts
with a gated shared expert, and a block attention residual mixes the outputs
of earlier layer blocks into each sublayer input. The implementation is in
`src/`, and [src/README.md](src/README.md) describes the architecture, the
recurrent state, the parallelism and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/alice_ai
```

The install adds a `vllm.general_plugins` entry point that registers
`AliceAIForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM 0.32.0 has no class for this architecture.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 at LNC 2 on one `trn2.48xlarge` (16 of
its 64 logical NeuronCores), a 256-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
vllm serve yandex/AliceAI-Foundation-80B-A3B-Base \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 6feae06f7971c4e3c739c9630f3d22a058030643 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 256 \
    --max-num-batched-tokens 256 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [256], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("yandex/AliceAI-Foundation-80B-A3B-Base", revision="6feae06f7971c4e3c739c9630f3d22a058030643")`
  returns as the model. The BF16 weights are about 163 GB.
- `--trust-remote-code` is required: the checkpoint config is remote code
  (`configuration_alice_ai.py`).
- `--dtype bfloat16` is required: the checkpoint config gives no dtype, and
  the factory refuses a serving dtype other than BF16.
- `--tensor-parallel-size 16`: vLLM needs a TP size that divides the 16 query
  heads. TP 16 gives each rank 1 query head, a copy of its KV head, 2 of the 32
  KDA heads and 32 of the 512 experts, about 10.1 GB of weights.
- `"logical_nc_config": 2` sets LNC 2, so each rank has 24 GiB of HBM. vLLM
  Neuron 0.32 defaults to LNC 1 (12 GiB per rank).
- No `--block-size`: Model Runner V2 sizes the attention block so that one
  attention page holds one KDA state page, 160 tokens at TP 16.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step; the factory refuses a smaller value.
- The two bucket lists compile one prefill graph (256 tokens; shorter prompts
  are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "yandex/AliceAI-Foundation-80B-A3B-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/alice_ai), the
# plugin entry point registers AliceAIForCausalLM in every vLLM process.
llm = LLM(
    model="yandex/AliceAI-Foundation-80B-A3B-Base",
    revision="6feae06f7971c4e3c739c9630f3d22a058030643",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=256,
    max_num_batched_tokens=256,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [256],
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
`ModelRegistry.register_model("AliceAIForCausalLM", AliceAIForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start method;
with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 16, LNC 2) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base> at revision
  `6feae06f7971c4e3c739c9630f3d22a058030643`, the revision the tests pin. The
  checkpoint is licensed Apache-2.0. Its multi-token prediction head
  (`mtp.*`) is not loaded.

No other `AliceAIForCausalLM` checkpoint was run. The factory refuses a
checkpoint dtype other than BF16 (a config without a dtype, as the pinned one,
is accepted), a `quantization_config`, a `neuron_config` quantization other
than `bf16`, tied embeddings, `layer_types` other than `linear_attention` and
`full_attention` (or a model without both), different KDA key and value head
counts, a router score function other than sigmoid, an activation other than
SiLU and an odd rotary dimension. It also refuses a serving dtype other than
BF16, a KV cache dtype other than BF16, prefix caching, speculative decoding,
segmented prefill, a `--max-num-batched-tokens` below `--max-model-len`, and a
TP size that does not divide the query heads, the KDA heads, the experts, the
shared expert and the vocabulary: TP 1, 2, 4, 8 and 16 build the pinned
checkpoint.

## Testing

### Integration test

The integration test reads the checkpoint from `ALICE_AI_80B_CHECKPOINT` (a
local directory with the pinned revision), or downloads the pinned revision
from the HuggingFace Hub (about 163 GB). It serves the model through vLLM on
Neuron at TP 16 and LNC 2 on one `trn2.48xlarge`, batch 1 and batch 4 at a
256-token model length, and validates the raw logits of 16 decoded tokens for
each of two short prompts against a HuggingFace reference on the host CPU
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. Batch 4 runs four copies of each prompt. Each
prompt is prefilled in one step, so the model length is also the token count
of the one prefill graph. The cases use 256 tokens instead of the template's
2048 to bound the compile time: the KDA chunk loop of the prefill graph
unrolls one step per 64 tokens in each of the 36 KDA layers, and at 256 tokens
the prefill graph and the batch-4 decode graph take about 13 minutes to
compile at TP 16. The limit comes from the compile, not the checkpoint, whose
config allows 262,144 positions. The test asserts `result.passed`: every
prompt passes the two-way check, or the aggregate three-way score passes.
Longer prompts, up to the 256-token model length, are untested for
accuracy. The FP32 reference holds the 80B model in host memory (about
320 GB).

```bash
ALICE_AI_80B_CHECKPOINT=/data/AliceAI-Foundation-80B-A3B-Base \
VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    pytest contrib/models/alice_ai/test/integration/test_model.py \
    -v -s --timeout=21600
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/alice_ai/test/unit -v
```

- `test_loading.py`: the entry point and the hybrid model protocol; the config
  parse of the pinned `config.json`, directly and through the HF config class
  of the tiny checkpoint; the factory refusals of the checkpoint config and of
  the engine settings; the TP sizes that build the pinned model and the ones
  refused; the heads and experts of each rank at TP 16; the K/V cache and
  recurrent state declaration at TP 16, the state page of the class hook and
  the binding; the key layout and tensor shapes of the pinned checkpoint and
  the TP 16 shape of every loader; the TP 2 shards of every loader; a TP 2
  CPU `load_weights` of a tiny random-weight checkpoint in two worker
  processes; and the pinned revision.
- `test_components.py`: in FP32 against `test/alice_ai_reference.py` (a
  transcription of the HF model): the causal conv against `conv1d`, the
  chunked KDA prefill against the token recurrence, the gated full attention
  and the KDA mixer at TP 1 and TP 2 through the paged KV cache and the
  recurrent state pages (a one-step prefill, a prefill split over two steps,
  and decode steps of two requests next to a pad row), the MoE block at TP 1
  and TP 2, and the full tiny model at TP 1 over a prefill split over two
  steps and three decode steps.
- `test_tiny_e2e.py`: a tiny random-weight checkpoint through `LLM(...)` at
  TP 2 on Model Runner V2: one prompt, and two prompts in one decode batch.
  The raw logits of every vocabulary id are checked against the FP32 and BF16
  references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_alice_ai_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/alice_ai_test_utils.py` holds the shared helpers and the pinned config,
`test/alice_ai_reference.py` the torch reference of the CPU tests, and
`test/configuration_alice_ai.py` the HF config class of the tiny checkpoint.
`test/conftest.py` puts `test/` on `sys.path`, registers the `integration`
marker, and shuts down the plugin's `MPExecutor` worker pool when the session
ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 16 | 0.32.0 | 0.32.0.1.3.0 | pending | pending | pending |

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | Pending |
| `test_model_accuracy[1-256]` | TP 16, LNC 2, BF16, batch 1, model length 256, one 256-token prefill bucket, 2 short prompts × 16 greedy tokens | Pending |
| `test_model_accuracy[4-256]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | Pending |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Pending |
| `vllm serve` long-prompt smoke | The same server, one prompt of up to 128 tokens, `max_tokens` 64, `temperature` 0, `ignore_eos` | Pending |

#### Logit validation

Pending.

#### Serve smoke

Pending: `The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`.

### Exceptions

- **Device:** TP 16, LNC 2, one `trn2.48xlarge` only. TP 1 and TP 2 (CPU unit
  tests with a tiny model only), TP 4 and TP 8, LNC 1, multi-node, Trn3 and
  other plugin versions are untested.
- **Context:** logits checked on two short prompts × 16 tokens at model length
  256. Longer prompts and other model lengths are untested for accuracy; the
  long-prompt serve smoke checks only the token counts, and the checkpoint
  config allows 262,144 positions.
- **Not supported:** prefix caching, speculative decoding (the multi-token
  prediction head is not loaded), chunked and segmented prefill, quantization
  and the FP8 KV cache (all refused), LoRA and data parallelism.
- **Untested:** prompt embeddings, non-greedy sampling, checkpoints other than
  `yandex/AliceAI-Foundation-80B-A3B-Base` at the pinned revision, and the
  offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
