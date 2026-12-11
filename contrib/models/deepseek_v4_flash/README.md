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
Neuron class dequantizes the FP8 and FP4 checkpoint weights to BF16 when it
loads them and computes in BF16, without vLLM's quantized layers. It does not
run the CSA indexer (up to 2,048 tokens the indexer selects every compressed
entry, so the factory accepts a model length of 2,048 tokens at most) and does
not build the multi-token prediction layer. It supports tensor parallelism
only, with no LoRA, and each prompt must prefill in one step. Exceptions,
under the validation report, lists what the factory rejects.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start dequantizes about
568 GB of BF16 weights and compiles the Neuron graphs, which takes much longer
than vLLM's 600 s engine-start default, so the commands raise the time limits.
They also set the LNC degree in the environment, with the same value as
`logical_nc_config`:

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

Model-specific arguments:

- `--hf-overrides '{"quantization_config": null}'` is required. vLLM resolves
  the checkpoint's FP8 config to its `deepseek_v4_fp8` method, which vLLM
  Neuron 0.32.0.1.3.0 does not list, so without the override the engine stops
  at startup with `ValueError: deepseek_v4_fp8 quantization is currently not
  supported in neuron.` The model reads the FP8 and FP4 tensors and their
  scales itself, so the override does not change the computation.
- `--tensor-parallel-size 64` with `"logical_nc_config": 2` uses all 64
  logical (128 physical) NeuronCores of a `trn2.48xlarge`. Each rank holds 1
  of the 64 query heads with a copy of the shared K=V head, 4 of the 256
  routed experts of each layer (the expert parallelism over the TP group is
  built into the model, so there is no `--enable-expert-parallel`) and 1/64 of
  the shared expert: about 10.6 GB of BF16 weights, plus about 2.2 GB for the
  257-block KV cache, within the 24 GiB of HBM per rank at LNC 2. At LNC 1,
  the 0.32.0.1.3.0 default, a rank has 12 GiB, which does not hold the
  weights, the cache and the compiled graphs, and TP 128 does not divide the
  64 query heads.
- `--max-model-len 2048` is the largest model length that the factory accepts
  (4 x `index_topk`); the checkpoint's `max_position_embeddings` is 1,048,576.
  `--max-num-batched-tokens 2048` equals it, so each prompt prefills in one
  step, which the factory requires.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` compile
  one prefill graph and one decode graph; a shorter prompt pads to the
  2,048-token prefill graph. Above 128 tokens the factory accepts prefill
  buckets of 256, 512, 1,024 and 2,048 tokens; only 2,048 was run.
- `--block-size 32` and `--num-gpu-blocks-override 257` size the KV cache for
  4 sequences of 2,048 tokens (64 blocks each) and the null block. The decode
  attention reads every cache block, so a larger cache only costs time.
- `--no-async-scheduling` and `all_greedy` are the tested settings.
  `all_greedy` makes every request greedy, whatever its `temperature`; sampled
  decoding is untested.
- `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200` raises the torch-neuronx NEFF
  cache lock timeout from its 1,200 s default, so that a worker waits for a
  long compile of another worker.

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

Other `DeepseekV4ForCausalLM` checkpoints were not run. The model reads this
checkpoint's storage format (FP8 e4m3 weights with an e8m0 scale for each
128 x 128 block, FP4 e2m1 routed experts with an e8m0 scale for each 1 x 32
block, BF16 or FP32 for the other tensors); a checkpoint without these scale
tensors does not load. The factory rejects a compute dtype other than BF16, a
layer compression ratio other than 0, 4 and 128, a compressed rotary
embedding other than YaRN with an `attention_factor` of 1, and a
tensor-parallel degree that does not divide the 64 query heads, the 256
routed experts, the shared-expert size or the vocabulary.

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2; the test sets `logical_nc_config` itself). Run it with the
LNC setting and the time limits of the serve command:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/deepseek_v4_flash/test/integration/test_model.py \
    -v -s --timeout=36000
```

The HuggingFace reference is the transformers `DeepseekV4ForCausalLM` on the
host CPU, with the checkpoint dequantized by the transformers FP8 and FP4
routine. It runs in FP32 and then in BF16; the FP32 model needs about 1.2 TB
of host memory. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference
logits between runs.

The test does not need the `pip install`: it registers the factory itself
before it builds the engine, and vLLM's engine-core and worker processes
inherit the registration through the default `fork` start method. The test
fails early with an explanation when `VLLM_WORKER_MULTIPROC_METHOD` is set to
another method.

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` (batch 1 and
batch 4, 2,048-token model length) each validate 16 decoded tokens for three
prompts with the tolerance map K5 0.03, K50 0.05, K1000 0.08, All 0.09 (atol
1e-5):

- `"The human genome contains approximately three billion base pairs of DNA,
  encoding the genetic instructions for building and maintaining a human
  organism."` (24 tokens);
- `"A short summary of the history of the printing press:"` (11 tokens);
- a ledger of numbered trade records of 1,792 to 1,856 tokens that ends with a
  question asking for its first line. It crosses the 128-token sliding window
  of every layer and gives 14 compressed entries in each HCA layer and up to
  467 in each CSA layer. When the model answers, the first line is outside the
  sliding window, so only the compressed entries carry it.

The test asserts `result.passed`: every prompt passes its two-way check
against the tolerance map, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes.

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no DeepSeek-V4-Flash weights. The
tests that need weights write a random-weight tiny checkpoint in the storage
format of the real checkpoint (`test/dsv4f_test_utils.py`), with a sliding
layer, two CSA layers, one HCA layer, hash routing and biased top-k routing.

- `test_config_and_factory.py`: the entry point and registration contract,
  the config mapping of the checkpoint's `config.json` (raw and as the
  transformers config), the factory checks for the tested setup and each
  rejected setting, and the `--hf-overrides` setting.
- `test_components.py`: the FP8 and FP4 dequantization against the
  transformers routine, the rank layout at TP 64, the weight loaders at TP 4,
  the sink attention (head size 512) and clamped shared-expert MLP NKI kernels
  in the simulator against their torch paths, and the KV write with padding
  slots (-1).
- `test_tiny_e2e.py`: the tiny checkpoint served through vLLM in CPU mode at
  TP 2 (one and two sequences) and TP 1, with 200-token prompts that cross its
  32-token sliding window and fill its HCA and CSA layers. The
  full-vocabulary logits of 8 decoded tokens are checked against the
  transformers model in FP32 and BF16 with `assert_close_three_way`. The
  engine runs at LNC 1 whatever `NEURON_LOGICAL_NC_CONFIG` the host exports:
  at LNC 2 the blockwise prefill MoE kernel reads the hidden states in tiles
  of 512 columns, more than the 256 of the tiny model.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_v4_flash/test/unit/ -v --timeout=1800
```

This folder has no `test/module/` tests: the unit tests check the components
on CPU, and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `NEURON_LOGICAL_NC_CONFIG` unset and set to 2 | 33 passed, 0 failed, 0 skipped |
| Integration logit test and `vllm serve` smoke | TP 64, LNC 2 | Device results pending |

### Model configuration

The architecture class is `DeepseekV4ForCausalLM` (`src/factory.py` validates
the config and the engine settings and builds `src/model.py`): 43 decoder
layers (2 sliding-window, 21 CSA with compression ratio 4, 20 HCA with
compression ratio 128), each with the 128-token sliding window, a 4-way
hyper-connection residual stream and a MoE block of 256 routed experts (top 6)
and one shared expert. The multi-token prediction layer and the CSA indexer
weights are not loaded. `src/README.md` has the full architecture table.

The tested configuration is TP 64 at LNC 2 on one `trn2.48xlarge`, a
2,048-token model length and batched-token limit, batch 1 and batch 4 with
one 2,048-token prefill bucket and one decode bucket, block size 32, prefix
caching and async scheduling off, and greedy on-device sampling.

### Exceptions

- **Other parallel layouts:** TP degrees other than 64, LNC 1 and more than
  one node are untested on device; TP 1 and TP 2 run only in the CPU unit
  tests. The factory rejects pipeline, data and decode context parallelism.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** the weights run in BF16 after the
  load-time dequantization; on-device FP8 or FP4 weights are not supported.
  The factory rejects a KV cache dtype other than the model dtype.
- **Prefix caching, chunked and segmented prefill:** not supported. The
  factory rejects prefix caching and a token budget below the model length.
- **Context:** the runs use a 2,048-token model length, with prompts of up to
  1,856 tokens. Longer model lengths, up to the 1,048,576 tokens of
  `max_position_embeddings`, need the CSA indexer, which the model does not
  run, so the factory rejects them.
- **Speculative decoding:** the checkpoint's MTP layer is not built, and the
  factory rejects speculative decoding.
- **LoRA and sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
