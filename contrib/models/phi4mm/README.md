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
  vocabulary shard each of the embedding and the tied LM head). LNC 1 is the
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
| Trn2 | Device results pending (TP 8, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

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

On vLLM Neuron 0.32.0.1.3.0 (host CPU, CPU mode): 66 passed, 0 failed, 0
skipped (`test_loading.py` 46, `test_components.py` 16, `test_tiny_e2e.py` 4).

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

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will report, from one `trn2.48xlarge`
with the 0.32.0.1.3.0 Deep Learning Container at TP 8 and LNC 1: the
environment (image, instance, LNC, TP and the versions of vLLM, vllm-neuron,
torch, transformers and neuronx-cc), the unit test counts, both cases of the
integration test with the per-prompt logit validation table and the criterion
that passed, and a `vllm serve` smoke run of the command above
(`/v1/completions`, `temperature` 0, `max_tokens` 32, the prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`), plus
one serve request with a prompt of 3584 to 3776 tokens and 256 generated
tokens, which checks only that the request completes with 256 tokens.

### Exceptions

Not tested or not supported:

- Image and audio input, and the vision and speech LoRA adapters: not
  supported. The Neuron class serves text input with the base decoder only.
- TP sizes other than 8 on Neuron (TP 2 runs only in the CPU unit tests, and
  TP 1 and TP 4 are only built there), LNC 2, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- Long prompts. The logit validation covers only the two short prompts at a
  4096-token model length, and the serve check sends one prompt of at most
  3776 tokens without a logit check. Longer prompts, and model lengths other
  than 4096, are untested.
- The LongRoPE long factors (a model length above 4096) on Neuron. They run
  only in the CPU unit tests (the rotary tables, and the tiny checkpoint end
  to end).
- Batch sizes other than 1 and 4.
- Chunked prefill with segmented prefill (`kv_segment_size_buckets`): the
  model has a segmented-attention prefill path, but no test runs it.
- Quantization (refused), the FP8 KV cache (refused), prefix caching,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference, not
  longer generations.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture.
