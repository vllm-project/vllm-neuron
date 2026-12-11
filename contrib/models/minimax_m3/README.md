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

vLLM 0.32.0 ships its own multimodal `MiniMaxM3SparseForConditionalGeneration`.
The install replaces that registry entry with the Neuron class in this
folder, which differs from vLLM's class in these ways:

- It is a text model, with no vision tower or projector, so vLLM accepts text
  prompts only.
- It runs dense causal attention, which equals the checkpoint's sparse
  attention (the top 16 key blocks of 128 tokens for each query) for a
  context of 2,048 tokens or less. It refuses a `--max-model-len` above 2,048.
- It has no LoRA, no speculative decoding, no pipeline or decode context
  parallelism and no FP8 KV cache, and it rejects a config that it cannot run
  (see Example Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start compiles the
Neuron graphs, which takes longer than vLLM's default engine-start limit of
600 s, so the environment raises the time limits. It also sets the LNC degree
to the value of `logical_nc_config`:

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
  `trn2.48xlarge` (128 physical NeuronCores). With 64 Q heads and 4 KV heads,
  each rank has 1 Q head (plus 1 zero head) and 1 KV head, and each KV head is
  on 16 ranks. Each rank holds 2 of the 128 routed experts of each MoE layer.
- `"logical_nc_config": 2` gives each rank 24 GiB of HBM. The BF16 text
  weights take about 852 GB, about 14 GB per rank, which does not fit the
  12 GiB of a rank at LNC 1, the default of vLLM Neuron 0.32.0.1.3.0.
- `--dtype bfloat16`: the model computes in BF16. The router weights and the
  score correction biases stay in FP32, as the checkpoint stores them, and the
  TP collectives add the partial outputs of the ranks in FP32 and round the
  sum one time to BF16.
- `--max-model-len 2048` is the largest model length that the model accepts,
  and `--max-num-batched-tokens 2048` equals it, so each prompt prefills in
  one step. `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets`
  `[1, 4]` limit the compile to one prefill graph and two decode graphs; a
  shorter prompt pads to the 2,048-token prefill graph.
- `--no-async-scheduling`, `--no-enable-prefix-caching` and
  `on_device_sampling_config` with `all_greedy` are the tested settings.
  `all_greedy` makes every request greedy, whatever its `temperature`.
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

Other checkpoints with this architecture were not run. The factory rejects a
config that the model cannot run: quantization, a dtype other than BF16, tied
embeddings, a non-default RoPE, a router other than sigmoid with the
correction bias, more than one shared expert, a QK norm other than per-head,
the attention output gate, SwiGLU constants other than alpha 1.702 and beta
1.0, or an odd or oversized rotary dimension. It accepts tensor-parallel
degrees 1, 2, 4, 8, 16, 32 and 64.

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2; the test sets `logical_nc_config` itself):

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/minimax_m3/test/integration/test_model.py \
    -v -s --timeout=36000
```

The HuggingFace reference (the transformers
`MiniMaxM3SparseForConditionalGeneration`, eager attention and eager experts)
runs on the host CPU. It loads the checkpoint one time in FP32, which needs
about 1.71 TB of host memory (a `trn2.48xlarge` has 2 TiB), and casts that
copy to BF16 for the second pass; the FP32 router weights and correction
biases stay in FP32 in both passes. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep
the reference logits between runs, and `MINIMAX_M3_CHECKPOINT_DIR` to a local
snapshot of the pinned revision.

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test skips when `VLLM_WORKER_MULTIPROC_METHOD` is set to
another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for the prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"` with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed` (every prompt passes its two-way check, or the
aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya check
passes), then `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the
largest L∞ and L2 error of the Neuron logits against FP32 is at most 1.5 times
that of the CPU BF16 reference. Dense and sparse attention agree up to the
2,048-token limit that the model enforces, so no prompt can cross a
position-dependent boundary and the test has no long-prompt case.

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

- `test_registration.py` (5 tests): the entry point, the registration over
  vLLM's own class, and the revision pins of the tests and both READMEs.
- `test_config.py` (29 tests): the config mapping, the supported TP sizes and
  the factory rejections of unsupported configs and engine settings.
- `test_loading.py` (3 tests): the TP 64 checkpoint map against the published
  weight index, and the TP 8 weight shards of the tiny checkpoint.
- `test_components.py` (24 tests): the norm, RoPE, router, MLP, attention and
  MoE blocks against the transformers modules at TP 2 and TP 8, in prefill
  and decode, and the FP32 TP sums.
- `test_tiny_e2e.py` (1 test): the tiny checkpoint through vLLM's `LLM(...)`
  at TP 8 and batch 2, against the transformers model in FP32 and BF16.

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

This folder has no `test/module/` tests; `test_components.py` checks the
attention, MLP and MoE blocks against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

The vLLM Neuron 0.32.0.1.3.0 DLC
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
(`src/factory.py` validates the configs and selects `src/model.py`). The
attention runs with tensor parallelism at TP 64 and the routed experts with
expert parallelism over the same ranks; the dense MLP and the shared expert
use the clamped SwiGLU MLP kernel of `src/kernels/`. The vision tower, the
projector and the sparse attention indexer are not loaded.

### Exceptions

- **Image and video input:** not supported; the vision tower is not
  implemented.
- **Context:** the logits are validated at a 2,048-token model length for two
  short prompts only. Logit accuracy at longer prompts, up to 2,048 tokens, is
  untested. Model lengths above 2,048 (the checkpoint config allows
  1,048,576) are not supported, because the model does not implement the
  sparse attention selection; the factory rejects them.
- **Other parallel layouts:** TP 1 to 32, LNC 1 and more than one node are
  untested on a device. TP 2 and TP 8 run in the CPU unit tests only, for a
  tiny checkpoint.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`. The segmented prefill
  path is in the code but untested, and the factory rejects a smaller token
  budget when segmented prefill is off.
- **Quantization:** quantized checkpoints and the FP8 KV cache are not
  supported; the factory rejects them.
- **Speculative decoding and the multi-token prediction modules:** not
  supported; the factory rejects speculative decoding, and the checkpoint has
  no multi-token prediction tensors.
- **LoRA, sampled (non-greedy) on-device sampling:** untested.
- **Trn3 and other plugin versions:** untested.
- **No dataset evaluation and no performance figures.**
