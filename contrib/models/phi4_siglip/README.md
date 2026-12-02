# Contrib Model: Phi-4-reasoning-vision-15B (Text)

[Phi-4-reasoning-vision-15B](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B)
(`Phi4ForCausalLMV`, `model_type` `phi4-siglip`) is a SigLIP2 vision tower and
an MLP projector in front of a Phi-3 dense decoder. The decoder has 40
layers, hidden size 5120, grouped-query attention with 40 query and 10 KV
heads of size 128, a fused QKV projection, a SwiGLU MLP of size 17920 with a
fused gate/up projection, RMSNorm, default RoPE (theta 500000, 32768
positions) and a 100352-entry vocabulary with an untied LM head.

This folder serves the **text decoder** of the checkpoint with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
It does not build the vision tower or the projector and does not read their
weights, so it takes text prompts only. `src/README.md` describes the
implementation and the status of each feature.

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
pip install -e contrib/models/phi4_siglip
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find the model with no other setup.
It does two things:

- It registers a native HF config class for the `phi4-siglip` model type
  (`src/hf_config.py`). The checkpoint's `config.json` points `AutoConfig` at
  its remote code, which does not import on transformers 5.17. With the native
  class, vLLM reads the config without running any checkpoint code, so the
  commands below do not pass `--trust-remote-code`. The native class keeps the
  text and projector fields and drops `vision_config`.
- It registers the factory for `Phi4ForCausalLMV`. vLLM ships its own
  `Phi4ForCausalLMV` class, which takes text and images. While this folder is
  installed, its Neuron text decoder replaces that entry for every checkpoint
  with this architecture. The factory does not declare vLLM's multimodal
  interface, so vLLM serves the architecture as a text-only model.
  `pip uninstall vllm-neuron-contrib-phi4_siglip` removes both registrations.

The implementation accepts BF16 checkpoints only, no quantization, a BF16 KV
cache, an untied LM head, full attention and default RoPE. The TP size must
divide the 40 query heads, the 10 KV heads, the 17920 MLP columns and the
100352 vocabulary entries, which leaves TP 1 and TP 2. The factory and the
model raise a `ValueError` for any other of these settings (see Example
Checkpoints). The implementation has no code for LoRA or pipeline
parallelism.

The text weights are about 29 GB in BF16, about 15 GB per rank at TP 2. That
does not fit in the 12 GiB of HBM of one logical NeuronCore at LNC 1, the
default of vLLM Neuron 0.32.0.1.3.0, so the commands below run at LNC 2 (24 GiB
per logical NeuronCore). Set the degree for the Neuron runtime too:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
```

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill bucket and the LNC of
the integration test:

```bash
vllm serve microsoft/Phi-4-reasoning-vision-15B \
    --revision c3e4fac79ddace21976ced56fbf1564b8bd8c89f \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 2` with `"logical_nc_config": 2`: each rank holds 20
  of the 40 query heads and 5 of the 10 KV heads. At LNC 2 a `trn2.48xlarge`
  has 64 logical NeuronCores, and TP 2 uses 2 of them (4 physical
  NeuronCores, 24 GiB of HBM per rank).
- `--max-model-len 4096` with `--max-num-batched-tokens 4096`: every prompt
  prefills in one step. The factory refuses a model length above
  `--max-num-batched-tokens` without segmented prefill
  (`kv_segment_size_buckets`), because a later prefill step would then not
  read the earlier steps. Model lengths other than 4096 are untested, and so
  is segmented prefill.
- `num_batched_tokens_buckets: [4096]` and `num_seqs_buckets: [4]` compile one
  prefill graph and one decode batch size, so a short prompt is padded to 4096
  tokens.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  no test of this folder covers prefix-cache hits.
- `--no-async-scheduling`: synchronous scheduling, as in the integration test.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-4-reasoning-vision-15B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/phi4_siglip), the
# plugin entry point registers the HF config and Phi4ForCausalLMV in every
# vLLM process. Run with NEURON_LOGICAL_NC_CONFIG=2 in the environment.
llm = LLM(
    model="microsoft/Phi-4-reasoning-vision-15B",
    revision="c3e4fac79ddace21976ced56fbf1564b8bd8c89f",
    tensor_parallel_size=2,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package, call
`register_hf_config()` of `src/hf_config.py`, and register the factory before
you construct `LLM(...)`:
`ModelRegistry.register_model("Phi4ForCausalLMV", Phi4ForCausalLMV)` (option 1
in [contrib/README.md](../../README.md), "How do I register a custom model
with vLLM?"). Those registrations reach vLLM's engine-core and worker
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
| Trn2 | Device results pending (TP 2, LNC 2, text only) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. The Trn2 cell is
the configuration of the integration test on one `trn2.48xlarge`; its device
results are pending (see the validation report). Everything outside the tested
cell is untested, not known to be broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B> at revision
  `c3e4fac79ddace21976ced56fbf1564b8bd8c89f`, the revision that the tests and
  the commands above pin (BF16, seven safetensors files, about 30 GB with the
  vision tower, MIT license).

Other `Phi4ForCausalLMV` checkpoints are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`, `attention_bias`, a tied LM head
  (`tie_word_embeddings`) or a sliding window;
- an `encoder_neuron_config` in `--additional-config` (this folder has no
  vision encoder);
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The config (`src/config.py`) and the model refuse a RoPE type other than
`default`, `rope_scaling`, a `partial_rotary_factor` other than 1, and a TP
size that does not divide the 40 query heads, the 10 KV heads, the 17920 MLP
columns or the 100352 vocabulary entries.

## Testing

The integration test serves the text decoder through vLLM on Neuron at TP 2
and LNC 2 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`PHI4_SIGLIP_CHECKPOINT_PATH` (a local snapshot of the pinned revision).
Without it, it downloads the pinned revision from the HuggingFace hub (about
30 GB).

```bash
PHI4_SIGLIP_CHECKPOINT_PATH=/path/to/Phi-4-reasoning-vision-15B \
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4_siglip/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 4096-token model length. It has two short text prompts,
`"The color of the sky is"` (6 tokens) and `"A short summary of the history of
the printing press:"` (11 tokens). Each prompt prefills in one step. The
decoder has full attention and default RoPE, with no position-dependent
attention feature that a short prompt cannot reach, so the test has no
long-prompt case. Longer contexts are untested by this test.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts `result.passed`.

The HuggingFace reference is the transformers `Phi3ForCausalLM`, with a
`Phi3Config` built from the text fields of the checkpoint config and the text
tensors of the checkpoint (`test/phi4_siglip_test_utils.py`). It uses neither
this folder's model code nor the checkpoint's remote code. It runs on the host
CPU in FP32 and in BF16, and each case compiles a 4096-token prefill graph and
the decode graph, so the timeout is long.

The test does not need the `pip install`: it registers the HF config class and
the factory itself, from the test process, before it builds the engine. vLLM's
engine-core and worker processes inherit those registrations through the
default `fork` start method, so the test stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4_siglip/test/unit/ -v --timeout=1800
```

The folder has 20 unit tests: 4 in `test_registration.py`, 10 in
`test_config.py`, 4 in `test_weight_loaders.py` and 2 in `test_tiny_e2e.py`.
In CPU mode, in the 0.32.0.1.3.0 Deep Learning Container on a host without
Neuron devices, they ran as 20 passed, 0 failed, 0 skipped in 61.64 s.

- `test_registration.py`: the plugin entry point, the lazy and repeatable
  registration of the architecture and of the HF config class, vLLM's model
  protocol checks (a text generation model, not multimodal), and a read of the
  pinned `config.json` through `AutoConfig` into the native config class, from
  a directory without the remote code files.
- `test_config.py`: the text config of the pinned `config.json`, the factory
  checks (tied LM head, attention bias, sliding window, activation, dtype,
  quantized checkpoint, `neuron_config` quantization, encoder config, a RoPE
  type other than default), the refusal of chunked prefill without segmented
  prefill, and the refusal of an FP8 KV cache.
- `test_weight_loaders.py`: the per-rank shards of the fused QKV and gate/up
  weights at the 15B head and MLP geometry and TP 2 put back together give the
  checkpoint tensors; the loaders refuse a TP size that does not divide; the
  parameter-to-key map covers every text key of the checkpoint layout and no
  vision key.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on a tiny
  random-weight checkpoint with the key layout and `config.json` of the real
  one (a 37-token prompt, single-step prefill, 4 decode steps), with the raw
  logits of every vocabulary id checked against the HuggingFace reference of
  the integration test (FP32 and BF16, teacher-forced). It runs once through
  the NKI kernels in the simulator (`NKI_SIMULATOR=1`) and once through the
  torch fallbacks. The CPU run builds the engine with `enforce_eager=True`,
  which selects the V1 model runner.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 4 KV heads of
size 128 (4 query and 2 KV heads per rank at TP 2, so decode reads the cache
through the per-head block table, as the 15B model does with 5 KV heads per
rank), MLP size 4096, a 1024-entry vocabulary, an untied LM head, and two
vision tensors that the model must skip.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_phi4_siglip_src`, so no test needs the repository root on `sys.path`
or the folder installed. `test/phi4_siglip_test_utils.py` holds the shared
helpers (the pinned config, checkpoint resolution, the HuggingFace reference
and the tiny checkpoint). `test/conftest.py` shuts down the plugin's
`MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The tiny end-to-end test in
`test/unit/` compares the whole decoder with HuggingFace in CPU mode.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The integration test, the serve command under Usage
and its smoke requests have not run on Neuron yet; this section gets their
results from one run of this folder at this revision on one `trn2.48xlarge`,
at TP 2 and LNC 2.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | pending |

Checkpoint: [microsoft/Phi-4-reasoning-vision-15B](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B)
at revision `c3e4fac79ddace21976ced56fbf1564b8bd8c89f`, the revision that the
tests pin.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, 0.32.0.1.3.0 container without Neuron devices | 20 passed, 0 failed, 0 skipped (61.64 s) |
| `test_model_accuracy[1-4096]` | TP 2, LNC 2, BF16, batch 1, model length 4,096, single-step prefill, 2 short prompts × 16 greedy tokens, on-device greedy sampling | device results pending |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | device results pending |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/phi4_siglip` | device results pending |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a prompt of up to 3,008 tokens, `max_tokens` 1024, `temperature` 0, `ignore_eos` | device results pending |

#### Logit validation

Device results pending: one row per case and prompt, with the overall status,
the largest K5, K50, K1000 and All errors with the generated token where each
peaks, the argmax divergence, and the criterion that passed the test.

#### Serve smoke

Device results pending: `/v1/completions`, `temperature` 0, `max_tokens` 32,
the prompts `The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):`, with the first 60 characters of each output.

### Exceptions

Not tested or not supported:

- Image input: the vision tower and the projector of the checkpoint are not
  part of this folder, and vLLM serves the architecture as a text-only model
  while this folder is installed.
- TP 1 (it does not fit in the HBM of one logical NeuronCore), TP 2 at LNC 1,
  Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0. TP 2 at LNC 2 is the
  configuration of the integration test.
- Model lengths other than 4096, prompts longer than the two short prompts in
  the logit test (the long-prompt serve smoke checks lengths only), and batch
  sizes other than 1 and 4 in the logit test. The checkpoint allows 32768
  positions; contexts past 4096 tokens are untested.
- Chunked prefill with segmented prefill (`kv_segment_size_buckets`): the code
  path is present, and no test covers it.
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture.
