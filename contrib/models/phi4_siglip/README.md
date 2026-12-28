# Phi-4-reasoning-vision-15B (Text)

Serve the text decoder of
[Phi-4-reasoning-vision-15B](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B)
(`Phi4ForCausalLMV`, `model_type` `phi4-siglip`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16 with tensor parallelism. The
checkpoint is a SigLIP2 vision tower and an MLP projector in front of a Phi-3
dense decoder: 40 layers, hidden size 5120, grouped-query attention with 40
query and 10 KV heads of size 128, a fused QKV projection, a SwiGLU MLP of size
17920 with a fused gate/up projection, RMSNorm, default RoPE (theta 500000,
32768 positions) and a 100352-entry vocabulary with an untied LM head.

This folder does not build the vision tower or the projector and does not read
their weights, so it takes text prompts only. `src/README.md` describes the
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
It registers two things:

- A native HF config class for the `phi4-siglip` model type
  (`src/hf_config.py`). The checkpoint's `config.json` points `AutoConfig` at
  its remote code, which does not import on transformers 5.17. With the native
  class, vLLM reads the config without running any checkpoint code, so the
  commands below do not pass `--trust-remote-code`. The class keeps the text
  and projector fields and drops `vision_config`.
- The factory for `Phi4ForCausalLMV`. vLLM ships its own `Phi4ForCausalLMV`
  (text and images); while this folder is installed, the Neuron text decoder
  replaces it for every checkpoint with this architecture, as a text-only
  model. `pip uninstall vllm-neuron-contrib-phi4_siglip` removes both
  registrations.

The TP size must divide the 40 query heads, the 10 KV heads, the 17920 MLP
columns and the 100352 vocabulary entries, which leaves TP 1 and TP 2. The
text weights are about 29 GB in BF16, about 15 GB per rank at TP 2. That does
not fit in the 12 GiB of HBM of one logical NeuronCore at LNC 1, the default of
vLLM Neuron 0.32.0.1.3.0, so the commands below run at LNC 2 (24 GiB per
logical NeuronCore). Set the degree for the Neuron runtime too:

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
  of the 40 query heads and 5 of the 10 KV heads, on 2 of the 64 logical
  NeuronCores of a `trn2.48xlarge` (4 physical NeuronCores, 24 GiB per rank).
- `--max-model-len 4096` with `--max-num-batched-tokens 4096`: every prompt
  prefills in one step. Without segmented prefill (`kv_segment_size_buckets`)
  a later prefill step would not read the earlier ones, so the factory refuses
  a model length above `--max-num-batched-tokens`.
- `num_batched_tokens_buckets: [4096]` and `num_seqs_buckets: [4]` compile one
  prefill graph and one decode batch size, so a short prompt is padded to 4096
  tokens.
- `--no-enable-prefix-caching` and `--no-async-scheduling`: no test of this
  folder covers prefix-cache hits, and the integration test uses synchronous
  scheduling.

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

# Needs the folder installed and NEURON_LOGICAL_NC_CONFIG=2 in the environment.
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

Without the install, copy `src/` into your application as a package, and
before you construct `LLM(...)` call `register_hf_config()` of
`src/hf_config.py` and
`ModelRegistry.register_model("Phi4ForCausalLMV", Phi4ForCausalLMV)` (option 1
in [contrib/README.md](../../README.md)). Those registrations reach vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 2, LNC 2, text only) | Not tested |

## Example Checkpoints

- <https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B> at revision
  `c3e4fac79ddace21976ced56fbf1564b8bd8c89f`, the revision that the tests and
  the commands above pin (BF16, seven safetensors files, about 30 GB with the
  vision tower, MIT license).

Other `Phi4ForCausalLMV` checkpoints are untested. The factory
(`src/factory.py`), the config (`src/config.py`) and the model refuse, with a
`ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`, `attention_bias`, a tied LM head
  (`tie_word_embeddings`), a sliding window, `rope_scaling`, a RoPE type other
  than `default`, or a `partial_rotary_factor` other than 1;
- an `encoder_neuron_config` in `--additional-config` (this folder has no
  vision encoder), or a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`;
- a TP size that does not divide the head counts, the MLP columns or the
  vocabulary.

## Testing

The integration test serves the text decoder through vLLM on Neuron at TP 2
and LNC 2 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`PHI4_SIGLIP_CHECKPOINT_PATH` (a local snapshot of the pinned revision), or
downloads the pinned revision from the HuggingFace hub (about 30 GB).

```bash
PHI4_SIGLIP_CHECKPOINT_PATH=/path/to/Phi-4-reasoning-vision-15B \
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4_siglip/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 4096-token model length, with the prompts `"The human genome
contains approximately three billion base pairs of DNA, encoding the genetic
instructions for building and maintaining a human organism."` (24 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens). The
template prompt `"The color of the sky is"` is not used: the model ends it
with its end-of-turn token after two tokens, and two of the tokens that follow
have an FP32 top-1 margin (0.104 and 0.009) below two BF16 steps of their
logits. Each prompt prefills in one step; the test has no long-prompt case.
It validates the raw logits of 16 decoded tokens per prompt with
`multi_prompt_logit_validation` (three-way: FP32 HF, BF16 HF and Neuron)
and the template's BF16 tolerance map: top-K bounds 0.03 (K=5), 0.05 (K=50),
0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5. It asserts
`result.passed`.

The reference is the transformers `Phi3ForCausalLM`, built from the text
fields and the text tensors of the checkpoint (`test/phi4_siglip_test_utils.py`),
so it uses neither this folder's model code nor the checkpoint's remote code.
It runs on the host CPU in FP32 and in BF16, and each case compiles a
4096-token prefill graph and the decode graph, so the timeout is long.

The test does not need the `pip install`: it registers the HF config class and
the factory itself before it builds the engine. vLLM's engine-core and worker
processes inherit those registrations through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method. Every contrib folder has a `test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi4_siglip/test/unit/ -v --timeout=1800
```

- `test_registration.py` (4 tests): the plugin entry point, the lazy and
  repeatable registration of the architecture and of the HF config class,
  vLLM's model protocol checks (a text generation model, not multimodal), and
  a read of the pinned `config.json` through `AutoConfig` into the native
  config class, from a directory without the remote code files.
- `test_config.py` (10 tests): the text config of the pinned `config.json`,
  the factory checks (tied LM head, attention bias, sliding window,
  activation, dtype, quantized checkpoint, `neuron_config` quantization,
  encoder config, a RoPE type other than default), the refusal of chunked
  prefill without segmented prefill, and the refusal of an FP8 KV cache.
- `test_weight_loaders.py` (4 tests): the per-rank shards of the fused QKV and
  gate/up weights at the 15B geometry and TP 2 put back together give the
  checkpoint tensors; the loaders refuse a TP size that does not divide; the
  parameter-to-key map covers every text key of the checkpoint and no vision
  key.
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 with
  `enforce_eager=True` (a 37-token prompt, single-step prefill, 4 decode
  steps), with the raw logits of every vocabulary id checked against the
  HuggingFace reference of the integration test (FP32 and BF16,
  teacher-forced), once through the NKI kernels in the simulator
  (`NKI_SIMULATOR=1`) and once through the torch fallbacks. The 2-layer
  random-weight checkpoint has the key layout and `config.json` of the real
  one, head size 128, 2 KV heads per rank (so decode reads the cache through
  the per-head block table, as the 15B model does), an untied LM head, and two
  vision tensors that the model must skip.

The tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the module name `contrib_phi4_siglip_src`, so no
test needs the repository root on `sys.path` or the folder installed.
`test/phi4_siglip_test_utils.py` holds the shared helpers (the pinned config,
checkpoint resolution, the HuggingFace reference and the tiny checkpoint), and
`test/conftest.py` shuts down the plugin's `MPExecutor` worker pool when the
session ends. The folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | pending |

Checkpoint: [microsoft/Phi-4-reasoning-vision-15B](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B)
at revision `c3e4fac79ddace21976ced56fbf1564b8bd8c89f`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, 0.32.0.1.3.0 container without Neuron devices | 20 passed, 0 failed, 0 skipped (61.64 s) |
| `test_model_accuracy[1-4096]` | TP 2, LNC 2, BF16, batch 1, model length 4,096, single-step prefill, 2 short prompts × 16 greedy tokens, on-device greedy sampling | device results pending |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | device results pending |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/phi4_siglip` | device results pending |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a prompt of up to 3,008 tokens, `max_tokens` 1024, `temperature` 0, `ignore_eos` | device results pending |

### Exceptions

- **Image input is not supported.** The vision tower and the projector of the
  checkpoint are not part of this folder, and vLLM serves the architecture as
  a text-only model while this folder is installed.
- **Not tested:** TP 1 (it does not fit in the HBM of one logical
  NeuronCore), TP 2 at LNC 1, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- **Context:** model lengths other than 4096, prompts longer than the two
  short prompts in the logit test (the long-prompt serve smoke checks lengths
  only), and batch sizes other than 1 and 4 in the logit test are untested.
  The checkpoint allows 32768 positions.
- **Not supported or not tested:** quantization (refused), the FP8 KV cache
  (refused), chunked prefill with segmented prefill (the code path is present,
  and no test covers it), prefix caching, LoRA, speculative decoding, pipeline
  parallelism, non-greedy on-device sampling and asynchronous scheduling.
- **No dataset evaluation** (for example GSM8K or MMLU) and no other
  checkpoint of the architecture.
