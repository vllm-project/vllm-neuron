# MiniMax-M3 (Text)

Serve the text model of MiniMax-M3 (`MiniMaxAI/MiniMax-M3`, architecture
`MiniMaxM3SparseForConditionalGeneration`) with vLLM on AWS Trainium through
the `vllm-neuron` plugin. The implementation is in `src/`, and
`src/README.md` describes the architecture, the parallel layout and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minimax_m3
```

The install makes `src/` importable as the `minimax_m3_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`MiniMaxM3SparseForConditionalGeneration` in every vLLM process (the API
server, the engine core and each tensor-parallel worker). `vllm serve` and
`LLM(...)` then find the architecture with no other setup.
`pip uninstall vllm-neuron-contrib-minimax-m3` removes the registration.

vLLM 0.32.0 ships its own `MiniMaxM3SparseForConditionalGeneration`, a
multimodal model. The install replaces that entry of vLLM's model registry
with the Neuron class in this folder, which differs from vLLM's class in
these ways:

- It is a text model. It does not implement the vision tower or the
  projector, so vLLM accepts text prompts only; image and video inputs are not
  supported.
- It runs dense causal attention, which equals the checkpoint's sparse
  attention for a context of 2,048 tokens or less (the sparse attention keeps
  the top 16 key blocks of 128 tokens for each query). It refuses a
  `--max-model-len` above 2,048.
- It implements tensor parallelism with one zero Q head on each rank at
  TP 64, and the experts split over the same ranks. There is no LoRA, no
  speculative decoding and no pipeline or decode context parallelism.
- It rejects an FP8 KV cache and a config that it cannot run (see Example
  Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which takes longer than the vLLM default of 600 s
for the engine start, so the tested setup raises the time limits. It also sets
the LNC degree in the environment, with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve MiniMaxAI/MiniMax-M3 \
    --host 127.0.0.1 \
    --revision 8f11016727d9e05be3ca12d45ce8ad88ccb2bafe \
    --tensor-parallel-size 64 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniMaxAI/MiniMax-M3",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). MiniMax-M3 has 64 Q heads and
  4 KV heads, so each rank has 1 Q head (the model adds 1 zero head) and 1 KV
  head, and each KV head is on 16 ranks. Each rank holds 2 of the 128 routed
  experts of each MoE layer.
- `"logical_nc_config": 2` runs the server at LNC 2, so that each rank has
  24 GiB of HBM. The BF16 text weights take about 852 GB, about 14 GB per
  rank, which does not fit the 12 GiB of a rank at LNC 1, the default of
  vLLM Neuron 0.32.0.1.3.0.
- `--dtype bfloat16`: the model computes in BF16. The router weights and the
  score correction biases stay in FP32, as the checkpoint stores them. The TP
  collectives add the partial outputs of the ranks in FP32 and round the sum
  one time to BF16.
- `--max-model-len 2048` is the largest model length that the model accepts.
  `--max-num-batched-tokens 2048` equals it, so each prompt prefills in one
  step. The logits are validated for two short prompts only (see Testing).
  Logit accuracy at longer prompts, up to the 2,048-token model length, is
  untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt pads
  to the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.
- No `--trust-remote-code`: vLLM reads the checkpoint config with its own
  `minimax_m3_vl` config class.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="MiniMaxAI/MiniMax-M3",
    revision="8f11016727d9e05be3ca12d45ce8ad88ccb2bafe",
    tensor_parallel_size=64,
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
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 64, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/MiniMaxAI/MiniMax-M3>, revision
  `8f11016727d9e05be3ca12d45ce8ad88ccb2bafe`. The tests pin this revision (set
  `MINIMAX_M3_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  The checkpoint has 427B parameters in BF16 (the router weights and the
  correction biases in FP32), about 869 GB, including a vision tower that
  this folder does not use.
- License: the checkpoint is under the MiniMax Community License (the Hub
  lists it as `other`, `minimax-community`). It permits non-commercial use;
  commercial use has extra conditions (attribution, and a notice to or an
  authorization from MiniMax). Read the `LICENSE` file of the checkpoint
  before you use it.

Other checkpoints with the `MiniMaxM3SparseForConditionalGeneration`
architecture were not run. The factory rejects a quantized checkpoint
(`quantization_config`), a `quantization` other than `"bf16"` in
`neuron_config`, a dtype other than BF16, and a config with tied embeddings,
a RoPE type other than `default`, a router other than sigmoid or without the
correction bias, more than one shared expert, a QK norm other than the
per-head one, the attention output gate, SwiGLU constants other than alpha
1.702 and beta 1.0, or a rotary dimension that is odd or larger than the head
dimension. It also rejects a model length above the 2,048-token sparse
attention window, an FP8 KV cache, speculative decoding, pipeline and decode
context parallelism, and a tensor-parallel degree that does not shard the
heads, the experts and the vocabulary (it accepts 1, 2, 4, 8, 16, 32 and 64).

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2). The HuggingFace reference (the transformers
`MiniMaxM3SparseForConditionalGeneration`, eager attention and eager
experts) runs on the host CPU: it loads the checkpoint one time in FP32,
which needs about 1.71 TB of host memory (a `trn2.48xlarge` has 2 TiB), and
casts that copy to BF16 for the second pass. The router weights and the
correction biases, which the checkpoint stores in FP32, stay in FP32 in both
passes. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits
between runs, and `MINIMAX_M3_CHECKPOINT_DIR` to a local snapshot of the
pinned revision. The test sets `logical_nc_config` to 2 itself; the tested
run also sets `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve
command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/minimax_m3/test/integration/test_model.py \
    -v -s --timeout=36000
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test skips with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for the two short prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. It then asserts `PER_PROMPT_CHECKS`
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for every prompt: the largest L∞
and L2 error of the Neuron logits against FP32 is at most 1.5 times that of
the CPU BF16 reference. The sparse attention of MiniMax-M3 equals dense
attention up to 2,048 tokens, and the model refuses a longer context, so no
prompt can cross a position-dependent boundary and the test has no
long-prompt case. Logit accuracy at longer prompts, up to 2,048 tokens, is
untested.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no MiniMax-M3 weights. The tests
read the `config.json`, the weight index and the tokenizer of the pinned
revision (from `MINIMAX_M3_CHECKPOINT_DIR`, or from the Hugging Face Hub),
and write a seeded tiny checkpoint in the key layout of the published one.
There are 62 tests; on vLLM Neuron 0.32.0.1.3.0 the run gives 62 passed,
0 failed, 0 skipped:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minimax_m3/test/unit/ -v
```

- `test_registration.py` (5 tests): the plugin entry point, the lazy and
  repeatable registration over vLLM's own class, the architecture of the
  published `config.json`, vLLM's view of the factory as a text generation
  model, and the revision pins of the tests and both READMEs.
- `test_config.py` (29 tests): the config mapping of the published
  `config.json` as a dict, as the vLLM config and as the transformers config;
  the supported TP sizes; the factory rejections of unsupported configs and
  engine settings (TP, model length, chunked prefill without segmented
  prefill, KV cache dtype, dtype, speculative decoding, pipeline and decode
  context parallelism); and the runner's `text_neuron_config` and
  `encoder_neuron_config` arguments.
- `test_loading.py` (3 tests): the parameter-to-checkpoint map at TP 64
  against the weight index of the published checkpoint (every text tensor
  except the sparse attention indexer, no vision tensor, each expert on one
  rank), and the TP 8 weight shards of the tiny checkpoint against its
  tensors (the permuted QKV with the zero head, the padded o_proj, the QK norm
  gammas, the expert layout, the exact FP32 router split).
- `test_components.py` (24 tests): the RMSNorm, the permuted partial RoPE, the
  router and the clamped SwiGLU MLP against the transformers modules; the
  attention (SP prefill, then a decode step from the paged cache) at TP 2 and
  TP 8; the dense MLP and the MoE block in prefill and decode at TP 2 and
  TP 8; the padding tokens of a prefill; the KV write of a padding slot (-1);
  the refusal of a context past the sparse window; and the FP32 TP sums: the
  sum of BF16 or FP32 partials rounds one time to BF16, every TP sum of the
  attention, the dense MLP and the MoE block in BF16 at TP 8 gets FP32
  partials, and the BF16 dense MLP output at TP 8 matches TP 1 to within
  1 BF16 ulp. The ranks run on threads, in FP32 (in BF16 for the TP sum
  tests).
- `test_tiny_e2e.py` (1 test): the tiny checkpoint, with the full
  200,064-id vocabulary and the tokenizer of the pinned revision, through
  vLLM's `LLM(...)` at TP 8 and batch 2 (model build, `load_weights`, prefill,
  decode, greedy on-device sampling, raw logits), checked against the
  transformers model in FP32 and BF16 with `assert_close_three_way`.

CPU mode runs the PyTorch fallbacks of the kernels, so the unit tests check
the model code, the checkpoint layout and the TP collectives, not the NKI
kernels.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_minimax_m3_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`minimax_m3_test_utils`), registers the `integration` marker, and shuts down
the plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` checks the
attention, MLP and MoE blocks against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 64.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 62 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, batch 1, model length 2,048 | Device results pending |
| `test_model_accuracy[4-2048]` | TP 64, LNC 2, batch 4, model length 2,048 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The smoke serves the model with the command in
Usage and sends the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` to `/v1/completions` with
`temperature` 0 and `max_tokens` 32, then one prompt of about 1,470 tokens
with `max_tokens` 512.

### Model configuration

The architecture class is `MiniMaxM3SparseForConditionalGeneration`
(`src/factory.py` validates the configs and selects `src/model.py`). The text
model runs with tensor parallelism at TP 64: 1 Q head and 1 zero head, and
1 KV head, on each rank. The routed experts run with expert parallelism over
the same 64 ranks (2 experts each), and the router runs on every rank, with
the FP32 router weight held as three exact BF16 parts. The dense MLP and the
shared expert use the clamped SwiGLU MLP kernel of `src/kernels/`. The vision
tower, the projector and the sparse attention indexer of the checkpoint are
not loaded.

### Exceptions

- **Image and video input:** not supported; the vision tower is not
  implemented.
- **Other parallel layouts:** TP 1 to 32, LNC 1 and more than one node are
  untested on a device. TP 2 and TP 8 run in the CPU unit tests only, for a
  tiny checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** quantized checkpoints and the FP8 KV cache are not
  supported; the factory rejects them.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The segmented prefill path is in the code but
  untested. The factory rejects a smaller token budget when segmented prefill
  is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 2,048 tokens, is untested. Model lengths above 2,048 (the checkpoint
  config allows 1,048,576) are not supported, because the model does not
  implement the sparse attention selection; the factory rejects them.
- **Speculative decoding and the multi-token prediction modules:** not
  supported; the factory rejects speculative decoding, and the checkpoint has
  no multi-token prediction tensors.
- **LoRA, sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
