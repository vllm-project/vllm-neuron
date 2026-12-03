# DeepSeek-V4 (DeepSeek-V4-Flash)

Serve the DeepSeek-V4 text model `deepseek-ai/DeepSeek-V4-Flash` with vLLM on
AWS Trainium through the `vllm-neuron` plugin. The implementation is in `src/`,
and `src/README.md` describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/deepseek_v4_flash
```

The install makes `src/` importable as the `deepseek_v4_flash_neuron` package
and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`DeepseekV4ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `DeepseekV4ForCausalLM` (for GPUs). The install replaces
that entry of vLLM's model registry with the Neuron class in this folder. The
Neuron class differs from vLLM's class in these ways:

- It dequantizes the FP8 and FP4 weights of the checkpoint to BF16 when it
  loads them and computes in BF16. It does not use vLLM's quantized layers.
- It does not run the CSA indexer. Up to 2,048 tokens the indexer selects
  every compressed entry, so the factory accepts a model length of 2,048
  tokens at most (see Example Checkpoints).
- It does not build the multi-token prediction layer of the checkpoint, so it
  has no MTP speculative decoding.
- It supports tensor parallelism only: no pipeline, data or decode context
  parallelism, and no LoRA.
- Each prompt must prefill in one step: the factory rejects prefix caching and
  a token budget below the model length.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
dequantizes about 568 GB of BF16 weights and compiles the Neuron graphs, which
takes much longer than the vLLM default of 600 s for the engine start, so the
tested setup raises the time limits. It also sets the LNC degree in the
environment, with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve deepseek-ai/DeepSeek-V4-Flash \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 60d8d70770c6776ff598c94bb586a859a38244f1 \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --num-gpu-blocks-override 257 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": null}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--hf-overrides '{"quantization_config": null}'` is required. The checkpoint
  declares FP8 quantization, which vLLM resolves to its `deepseek_v4_fp8`
  method, and vLLM Neuron 0.32.0.1.3.0 does not list that method. Without the
  override, the engine stops at startup with `ValueError: deepseek_v4_fp8
  quantization is currently not supported in neuron.` The model reads the FP8
  and FP4 tensors and their scales itself, so the override changes nothing in
  the computation. A unit test checks both outcomes.
- `"logical_nc_config": 2` runs the server at LNC 2. The BF16 weights are
  about 568 GB, about 10.6 GB for each of the 64 ranks, and the KV cache of
  257 blocks adds about 2.2 GB on each rank. At LNC 2 each rank has 24 GiB of
  HBM. At the 0.32.0.1.3.0 default, LNC 1, each logical NeuronCore has 12 GiB,
  which does not hold the weights, the cache and the compiled graphs, and
  TP 128 does not divide the 64 query heads. LNC 1 is untested.
- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). DeepSeek-V4-Flash has 64 query
  heads and one shared K=V head, so each rank has 1 query head and a copy of
  the K=V head. Each rank also holds 4 of the 256 routed experts of each layer
  (expert parallelism over the TP group, built into the model, so the command
  has no `--enable-expert-parallel`) and 1/64 of the shared expert.
- `--max-model-len 2048` is the largest model length that the factory accepts
  (4 x `index_topk` of the checkpoint). The logits are validated for two short
  prompts and one prompt of 1,792 to 1,856 tokens (see Testing). The
  checkpoint's `max_position_embeddings` is 1,048,576; any model length above
  2,048 is rejected.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The factory requires it.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit the
  compile to one prefill graph and one decode graph. A shorter prompt pads to
  the 2,048-token prefill graph. The factory accepts prefill buckets of 256,
  512, 1,024 and 2,048 tokens above 128 tokens; the tested run uses 2,048 only.
- `--block-size 32` and `--num-gpu-blocks-override 257` size the KV cache for
  4 sequences of 2,048 tokens (64 blocks each) and the null block. The decode
  attention reads every block of the cache, so a larger cache only costs time.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: the factory rejects prefix caching.
- `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200` raises the NEFF cache lock
  timeout of torch-neuronx from its default of 1,200 s, so that a worker waits
  for a long compile of another worker.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="deepseek-ai/DeepSeek-V4-Flash",
    revision="60d8d70770c6776ff598c94bb586a859a38244f1",
    dtype="bfloat16",
    tensor_parallel_size=64,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
    num_gpu_blocks_override=257,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": None},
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 64, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash>, revision
  `60d8d70770c6776ff598c94bb586a859a38244f1`. The integration test pins this
  revision (set `DEEPSEEK_V4_FLASH_CHECKPOINT_PATH` to a local snapshot of it
  to skip the download). The Hugging Face model page lists the license as
  MIT.

Other checkpoints with the `DeepseekV4ForCausalLM` architecture were not run.
The model reads the storage format of this checkpoint: FP8 e4m3 weights with
one e8m0 scale for each 128 x 128 block, FP4 e2m1 routed experts with one e8m0
scale for each 1 x 32 block, and BF16 or FP32 for the other tensors. A
checkpoint without these scale tensors does not load. The factory rejects a
compute dtype other than BF16, a layer compression ratio other than 0, 4 and
128, a compressed rotary embedding other than YaRN with an `attention_factor`
of 1, and a tensor-parallel degree that does not divide the 64 query heads,
the 256 routed experts, the shared-expert size or the vocabulary. With the
engine settings, it also rejects a model length above 4 x `index_topk`, prefix
caching, a KV cache dtype other than the model dtype, a token budget below the
model length, a prefill bucket above 128 tokens other than 256, 512, 1,024 and
2,048, pipeline, data or decode context parallelism, and speculative decoding.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2). The HuggingFace reference is the transformers
`DeepseekV4ForCausalLM` on the host CPU, with the checkpoint dequantized by the
transformers FP8 and FP4 routine. It runs in FP32 and in BF16, one after the
other: the FP32 model needs about 1.2 TB of host memory. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs. The
test sets `logical_nc_config` to 2 itself; the tested run also set
`NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/deepseek_v4_flash/test/integration/test_model.py \
    -v -s --timeout=36000
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for three prompts with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5): the two
short prompts `"The human genome contains approximately three billion base
pairs of DNA, encoding the genetic instructions for building and maintaining
a human organism."` (24 tokens) and `"A short summary of the history of the
printing press:"` (11 tokens), and a ledger of numbered trade records of
1,792 to 1,856 tokens. The long prompt crosses the 128-token sliding window
of every layer and gives 14 compressed entries in each HCA layer and up to 467
in each CSA layer. It ends with a question that asks for its first line, which
is outside the sliding window when the model answers, so only the compressed
entries carry that line. The test asserts `result.passed`: every prompt passes
its two-way check against the tolerance map, or the aggregate sigma ratio is
at most 1.0, or the aggregate Bhattacharyya check passes.

The test does not use the prompt `"The color of the sky is"` of the olmo2
and phi3 tests: with this checkpoint its FP32 greedy tokens repeat the
prompt, and its BF16 reference is off FP32 by an L-inf above 0.04 at 4 of the
16 decoded tokens. The comment above `PROMPTS` in the test gives the
numbers, and the docstring of `_long_prompt` gives the reason for its
question.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no DeepSeek-V4-Flash weights. The
tests that need weights write a random-weight tiny checkpoint in the storage
format of the real checkpoint (`test/dsv4f_test_utils.py`), with a sliding
layer, two CSA layers, one HCA layer, hash routing and biased top-k routing.

- `test_config_and_factory.py`: the entry point and the registration
  contract, the config mapping of the checkpoint's `config.json` (raw and as
  the transformers config), the factory checks for the tested setup and for
  each rejected setting, and the `--hf-overrides` setting against vLLM's model
  config.
- `test_components.py`: the FP8 and FP4 dequantization against the
  transformers routine, the rank layout at TP 64, the weight loaders at TP 4
  against the tiny checkpoint, the sink attention NKI kernel (head size 512,
  prefill and decode) and the clamped shared-expert MLP kernel in the NKI
  simulator against their torch paths, and the KV write with padding slots
  (-1).
- `test_tiny_e2e.py`: the tiny checkpoint served through vLLM in CPU mode at
  TP 2 (one and two sequences) and TP 1 (model build, `load_weights`, prefill,
  decode, greedy sampling), with 200-token prompts that cross the 32-token
  sliding window of the tiny model and fill its HCA and CSA layers. The
  full-vocabulary logits of 8 decoded tokens are checked against the
  transformers model in FP32 and BF16 with `assert_close_three_way`. The
  engine runs at LNC 1 (`logical_nc_config` 1), whatever
  `NEURON_LOGICAL_NC_CONFIG` the host exports: at LNC 2 the blockwise prefill
  MoE kernel reads the hidden states in tiles of 512 columns, more than the
  256 of the tiny model.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_v4_flash/test/unit/ -v --timeout=1800
```

On CPU with vLLM Neuron 0.32.0.1.3.0, the unit tests give 33 passed, 0
failed, 0 skipped, both with `NEURON_LOGICAL_NC_CONFIG` unset and with it set
to 2.

### Optional: module tests

This folder has no `test/module/` tests. The unit tests check the components
on CPU, and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

The architecture class is `DeepseekV4ForCausalLM` (`src/factory.py` validates
the config and the engine settings and builds `src/model.py`). The model has
43 decoder layers: 2 sliding-window layers, 21 CSA layers (compression ratio
4) and 20 HCA layers (compression ratio 128). Every layer keeps the 128-token
sliding window; a CSA or HCA layer also attends to its compressed entries.
The residual stream is a 4-way manifold-constrained hyper-connection. Each
layer has a MoE block with 256 routed experts (top 6, hash routing in the
first 3 layers) and one shared expert, with the SwiGLU clamp of 10. The
checkpoint's multi-token prediction layer and the CSA indexer weights are not
loaded.

### Exceptions

- **Other parallel layouts:** TP degrees other than 64, LNC 1, pipeline, data
  or decode context parallelism and more than one node are untested on
  device. TP 1 and TP 2 run only in the CPU unit tests.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** the weights run in BF16 after the
  load-time dequantization; on-device FP8 or FP4 weights are not supported.
  The factory rejects an FP8 KV cache.
- **Prefix caching, chunked and segmented prefill:** not supported. The
  factory rejects prefix caching and a token budget below the model length.
- **Context:** the runs use a 2,048-token model length, with prompts of up to
  1,856 tokens. Longer model lengths, up to the 1,048,576 tokens of
  `max_position_embeddings`, need the CSA indexer, which the model does not
  run, so the factory rejects them.
- **Multi-token prediction:** the checkpoint's MTP layer is not built, so MTP
  speculative decoding is not supported.
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling:**
  untested.
- **No dataset evaluation and no performance figures.**
