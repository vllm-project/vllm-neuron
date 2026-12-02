# TeleChat3 (TeleChat3-36B-Thinking, Text)

[TeleChat3-36B-Thinking](https://huggingface.co/Tele-AI/TeleChat3-36B-Thinking)
is a 36B parameter dense decoder-only reasoning model: 64 layers, hidden size
6144, grouped-query attention with 48 query heads and 8 KV heads (head_dim
128) and no biases, YaRN RoPE (theta 1000000, factor 4 over 8192 original
positions, 32768 positions in total) with the TeleChat3 attention factor
`0.07 * ln(factor) + 1`, RMSNorm, a SwiGLU MLP of size 24576, and a
131072-id vocabulary with an untied LM head. This folder serves it
(architecture `TeleChat3ForCausalLM`, `model_type: telechat3`) with vLLM on
AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor
parallelism. TeleChat3 has the Llama decoder layout and the Llama weight
names, so the implementation in `src/` is adapted from the BF16 path of the
plugin's Llama3 model with the classes renamed and a YaRN rotary embedding;
[src/README.md](src/README.md) describes it and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/telechat3
```

The install adds a `vllm.general_plugins` entry point (`telechat3_neuron`)
that registers `TeleChat3ForCausalLM` in every vLLM process (the API server,
the engine core and each tensor-parallel worker), so `vllm serve` and
`LLM(...)` with tensor parallelism find it with no other setup. vLLM itself
maps `TeleChat3ForCausalLM` to its Llama class
(`vllm.model_executor.models.llama`); while this package is installed, its
entry point replaces that mapping with the Neuron class in `src/`.
`pip uninstall vllm-neuron-contrib-telechat3` removes the registration. The
Neuron class does not implement LoRA, quantized checkpoints, Eagle3
hidden-state capture or split sampling for structured outputs (see
[src/README.md](src/README.md)).

The checkpoint ships its own config and tokenizer code (`auto_map`):
transformers 5.17 does not know `model_type: telechat3`, and the tokenizer is
the checkpoint's `Telechat3Tokenizer` (SentencePiece). Pass
`--trust-remote-code` (`trust_remote_code=True` offline) so vLLM can load
both. With the architecture registered, vLLM builds the Neuron class from
`src/` and does not import the checkpoint's modeling code.

The model card of the checkpoint on the HuggingFace hub sets no license. It
has a usage statement from the publisher; read it before you use the model.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration
test: one trn2.48xlarge node, TP 8 at LNC 2, a 2048-token model length with
2048-token prefill steps, and up to 4 sequences. The first start compiles the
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

The setup runs TP 8 at LNC 2 (`"logical_nc_config": 2`). vLLM Neuron
0.32.0.1.3.0 defaults to LNC 1, where a rank has 12 GiB of HBM; the BF16
weights are about 73 GB, about 9.1 GB per rank at TP 8, which leaves little
room for the KV cache. At LNC 2 each rank has 24 GiB. TP 8 uses 8 of the 64
logical NeuronCores of a trn2.48xlarge at LNC 2 (16 physical NeuronCores).
48 query heads and 8 KV heads give each rank 6 query heads and 1 KV head.
`--max-num-batched-tokens` equals `--max-model-len`, so every prompt
prefills in one step; the factory refuses a smaller
`--max-num-batched-tokens` unless segmented prefill is on
(`kv_segment_size_buckets`). `"all_greedy": true` makes on-device sampling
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

TeleChat3-36B-Thinking is a reasoning model; the generation prompt of its
chat template is `<_bot><think>`. The tests use plain completions, not the
chat template.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the environment variables above for the first, compiling run):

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

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/telechat3/src/, under whatever name you gave it.
from your_package.factory import TeleChat3ForCausalLM

ModelRegistry.register_model("TeleChat3ForCausalLM", TeleChat3ForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and does not see the registration; use the package
install in that case. The `vllm` command line sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn` when it is not already set, so
`vllm serve` needs the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Device results pending (TP 8, LNC 2, one node, 2048-token model length) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.
Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Tele-AI/TeleChat3-36B-Thinking>, the checkpoint
  the tests run. They pin revision
  `390dc4199efb24736b72204e32b831f7d1c23d38`.

Other `TeleChat3ForCausalLM` checkpoints are untested. TeleChat3-105B-A4.7B
is a mixture-of-experts model with MLA attention, a different layout that
this folder does not implement. The config check in `src/config.py` rejects
a checkpoint with an option the implementation does not have: attention or
MLP biases, a RoPE type other than YaRN, a partial rotary factor, a YaRN
factor other than `max_position_embeddings / original_max_position_embeddings`,
an activation other than SiLU, `pretraining_tp` other than 1, a quantized
checkpoint and a dtype other than bfloat16. The factory also rejects a TP
size that does not split the heads, and `max_num_batched_tokens` below
`max_model_len` unless segmented prefill is on (`kv_segment_size_buckets`).

## Testing

The tests read the checkpoint from `TELECHAT3_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the
pinned revision (about 73 GB) from the HuggingFace hub, and the unit tests
download only the metadata files (`config.json`, the weight index and the
tokenizer files, about 2.5 MB). The unit tests do not run the checkpoint's
remote code.

### HuggingFace reference

The checkpoint's remote modeling code does not import with transformers
5.17, the version in the vLLM Neuron 0.32.0.1.3.0 image: it imports
`LossKwargs` from `transformers.utils`, which transformers 5 no longer has.
The tests therefore use the transformers `LlamaForCausalLM` on the
checkpoint weights as the reference (`model_loader` and `golden_variant` of
`get_cached_reference_goldens`), with the TeleChat3 rule written as
transformers `yarn` rope parameters with an explicit attention factor
(`0.07 * ln(4) + 1`). `test_rope_matches_remote_rule_and_hf` checks on CPU
that these reference tables, and the tables of `src/`, equal a transcription
of the checkpoint's `telechat3-yarn` rule.

### Integration test

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 2 on one node, with the offline `LLM(...)` API, in the configuration of
the serve example above (with `max_num_seqs` equal to the batch size): a
2048-token model length, one 2048-token prefill step per prompt, BF16 and
on-device greedy sampling. It validates the two short prompts defined in the
test file, `"The color of the sky is"` and `"A short summary of the history
of the printing press:"` (6 and 11 tokens with the checkpoint's
SentencePiece model). TeleChat3 has no sliding window, ALiBi or chunked
attention, so the test has no long-prompt case; the YaRN RoPE changes the
frequencies at every position, so the short prompts run it. The test
validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (FP32 baseline and BF16 teacher-forced pass), at
batch 1 and batch 4 (four copies of each prompt), cases `[1-2048]` and
`[4-2048]`. The tolerance map is the bf16 dense-golden map of the template
(argmax bound 1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). The
test asserts `result.passed`: every prompt passes the two-way check against
the tolerance map, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes.

```bash
TELECHAT3_CHECKPOINT_PATH=/path/to/TeleChat3-36B-Thinking \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/telechat3/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the HuggingFace references on the host CPU: the FP32
model (about 145 GB of host memory) and then the BF16 model (about 73 GB),
one at a time, with SDPA attention. The run then compiles the TP 8 graphs for
each case. The test sets `VLLM_ENGINE_READY_TIMEOUT_S=5400`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` unless they are already set, and it
sets `logical_nc_config` 2 in `additional_config`.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/telechat3/test/unit/ -v -s --timeout=3600
```

The folder has 45 unit tests. On vLLM Neuron 0.32.0.1.3.0 in CPU mode, without
`TELECHAT3_CHECKPOINT_PATH`: 41 passed, 0 failed, 4 skipped (the 4 tests
that read the weights).

- `test_telechat3_cpu.py` (32 tests): the registration contract
  (architecture string, vLLM's model protocol, the plugin entry point in
  `pyproject.toml`, and the replacement of vLLM's own Llama mapping of the
  architecture), the config parse from the raw dictionary, the `config.json`
  path, a transformers `PretrainedConfig` and the YaRN form that vLLM passes
  to the model, the rejected options, the TeleChat3 attention factor, the
  RoPE tables against the checkpoint's `telechat3-yarn` rule and the
  transformers YaRN RoPE (positions up to 32767, a table check only), a tiny
  random-weight decoder layer at TP 2 (6 query heads and 1 KV head per rank,
  as the real model has at TP 8; prefill, then 64 decode steps through the KV
  cache) compared three-way with the HF `LlamaDecoderLayer`, once with the
  PyTorch functionals and once with the NKI kernels in the CPU simulator, the
  pad-slot (-1) KV write, the factory's TP and prefill checks, and the
  integration test's constants and prompt lengths.
- `test_telechat3_weight_loading.py` (9 tests): the weight mapping of
  the 64-layer model against every tensor in the checkpoint index, the TP 8
  parameter shapes, and the TP 8 fused QKV, O, gate, up, down, embedding and
  LM head shards of ranks 0, 3 and 7 against independent slices of random
  tensors of the checkpoint shapes. With `TELECHAT3_CHECKPOINT_PATH` set,
  also the same shards against the real layer-0, embedding and LM head
  tensors, and the TP 8 rank-7 load of every parameter (about 9 GB of host
  memory).
- `test_tiny_telechat3_e2e.py` (4 tests): the whole vLLM pipeline
  (model resolution, load, prefill, decode, greedy sampling, full-vocabulary
  raw logits) on a random-weight 2-layer checkpoint with the TeleChat3 YaRN
  RoPE, against HF, at TP 2 (6 query heads and 1 KV head per rank) and TP 1.
  It runs single-step prefill, and segmented (chunked) prefill of a
  600-token prompt in two chunks of at most 512 tokens. The TP 2 engine needs
  at least 256 MiB free in `/dev/shm` (vLLM's worker queues); in a container
  started with the docker default of 64 MiB the TP 2 cases skip, so start the
  container with `--shm-size` or `--ipc=host`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_telechat3_src`, so the folder keeps working when it is copied into
an application. `test/telechat3_test_utils.py` holds the shared checkpoint
and reference helpers, and `test/conftest.py` puts the `test/` directory on
`sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end of
the session.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against
HuggingFace (the RoPE tables and one decoder layer) run in CPU mode in
`test/unit/test_telechat3_cpu.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 8.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a 1,472-token prompt, `max_tokens` 512) that
checks the prompt and completion lengths only.

### Exceptions

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 1 and
  TP 2 run in the CPU tests only (tiny models); TP 4 and TP 16 are untested.
- **LNC 1, more than one node, Trn3, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens** is untested, including every position past
  the 8,192 original positions of the YaRN scaling (the checkpoint has 32,768
  positions).
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs in the CPU tests only. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Batch sizes** other than 1 and 4 are untested.
- **Logits** are validated for the first 16 generated tokens of each prompt
  only.
- **The chat template and reasoning output** are untested; the tests use
  plain completions.
- **Quantization, the FP8 KV cache, prefix caching, data and context
  parallelism, speculative decoding, non-greedy on-device sampling and
  dataset evaluation** are untested. LoRA is not implemented.
