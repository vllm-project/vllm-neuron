# ERNIE 4.5 MoE (Text)

Serve an ERNIE 4.5 MoE text model (`baidu/ERNIE-4.5-21B-A3B-PT`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin. The implementation is in
`src/`, and `src/README.md` describes the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ernie4_5_moe
```

The install makes `src/` importable as the `ernie4_5_moe_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Ernie4_5_MoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `Ernie4_5_MoeForCausalLM` (for GPUs). The install replaces
that entry of vLLM's model registry with the Neuron class in this folder. The
Neuron class differs from vLLM's class in these ways:

- It runs BF16 checkpoints only, with default RoPE only.
- It supports tensor parallelism only: no expert parallelism, no pipeline
  parallelism and no LoRA.
- It rejects `use_bias=True`, a `hidden_act` other than `silu` and quantized
  checkpoints (see Example Checkpoints).
- It does not load the multi-token prediction weights (`mtp_*`) of the
  checkpoint.
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which can take longer than the vLLM default of
600 s for the engine start, so the tested setup raises both time limits. It
also sets the LNC degree in the environment, with the same value as
`logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
vllm serve baidu/ERNIE-4.5-21B-A3B-PT \
    --host 127.0.0.1 \
    --revision 87db95487941cb39592ee0abca3b9155a6d19c5c \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/ERNIE-4.5-21B-A3B-PT",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2, 24 GiB of HBM per rank.
  The BF16 weights are about 11 GB per rank at TP 4, which does not fit in the
  12 GiB of HBM per rank at the 0.32.0.1.3.0 default, LNC 1. LNC 1 is
  untested.
- `--tensor-parallel-size 4` at LNC 2 uses 4 of the 64 logical NeuronCores of
  a `trn2.48xlarge` (8 physical NeuronCores). ERNIE-4.5-21B-A3B has 20 Q heads
  and 4 KV heads, so each rank has 5 Q heads and 1 KV head, and the 1536-wide
  expert MLPs split into 384 columns per rank. Each rank holds all 64 experts.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts only
  (see Testing). Accuracy at longer prompts, up to the 4,096-token model
  length, is untested.
- `num_batched_tokens_buckets` `[4096]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt
  pads to the 4,096-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/ERNIE-4.5-21B-A3B-PT",
    revision="87db95487941cb39592ee0abca3b9155a6d19c5c",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 2) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only. Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT>, revision
  `87db95487941cb39592ee0abca3b9155a6d19c5c`. The integration test pins this
  revision (set `ERNIE45_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip
  the download). The checkpoint license is Apache 2.0.

Other checkpoints with the `Ernie4_5_MoeForCausalLM` architecture were not
run. The factory rejects a checkpoint that is not BF16, a quantized
checkpoint, and a config with `use_bias=True`, a RoPE type other than
`default`, or a `hidden_act` other than `silu`. The model rejects a
tensor-parallel degree that does not divide the Q heads, the dense and shared
MLP intermediate sizes or the expert intermediate size.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 4 at LNC 2). The HuggingFace reference runs on the host CPU in FP32 and in
BF16. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between
runs. The test sets `logical_nc_config` to 2 itself; the tested run also set
`NEURON_LOGICAL_NC_CONFIG=2` and the two time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/ernie4_5_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, 4,096-token model length).
Each case validates 16 decoded tokens for two short prompts,
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map except K5: K5 0.04, K50 0.05, K1000 0.08, All 0.09, and atol
1e-5 on every key. The test asserts `result.passed`: every prompt passes its
two-way check against the tolerance map, or the aggregate sigma ratio is at
most 1.0, or the aggregate Bhattacharyya check passes. ERNIE 4.5 MoE has full
causal attention with RoPE and no sliding window, ALiBi or chunked attention,
so the test has no long-prompt case. Logit accuracy at longer prompts is
untested.

K5 is 0.04, not the template's 0.03, because of one numerically sensitive
token. On trn2 at TP 4 and LNC 2, generated token 1 of the second prompt has a
K5 error of 0.0332 at batch 1 and 0.0388 at batch 4 against the CPU BF16
reference. At that token the CPU BF16 reference is itself 0.0391 (L-inf) from
FP32, while the Neuron logits are 0.0079 (batch 1) and 0.0083 (batch 4) from
FP32. Every other token of the second prompt is within K5 0.03, and the worst
K5 of the first prompt is 0.0107 (batch 1) and 0.0104 (batch 4). No token
diverges in argmax, and K50, K1000 and All are within the template bounds, so
they keep the template values.

The tokenizer has 100,295 base ids and the model scores 103,424, so the test
requests the logprobs of every model id and builds each row with the model's
width (`_full_vocab_generate_fn`).

### Optional: unit tests

`test/unit/` needs no Neuron hardware, no ERNIE weights and no network access:

- `test_registration_config.py`: the entry point and the registration
  contract, vLLM's `ModelRegistry` resolution, the config of the pinned
  revision (`config.json` is in `test/_ernie_moe_utils.py`), the MoE layer
  rule against the HF decoder, the factory rejections, the prefill chunking
  check, and the revision pin of the integration test.
- `test_weight_loading.py`: the weight mapping against the tensors of a tiny
  checkpoint in the hub layout and at the real geometry, the expert, router
  and Q/K weight transforms, and one MoE layer loaded at TP 4 on CPU ranks.
- `test_reference_math.py`: RMSNorm, the interleaved RoPE, the router and the
  sparse MoE block across 4 TP shards against the HF ERNIE 4.5 MoE modules,
  and the prefill KV write with padding slots (-1).
- `test_tiny_e2e.py`: a random-weight 3-layer checkpoint served through vLLM
  in CPU mode at TP 1 and TP 4 and LNC 2, with single-step and segmented
  prefill, and with the NKI CPU simulator at TP 1, with the logits checked
  against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/ernie4_5_moe/test/unit/ -v
```

On vLLM Neuron 0.32.0.1.3.0 (host CPU): 29 passed, 0 failed.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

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

The architecture class is `Ernie4_5_MoeForCausalLM` (`src/factory.py`
validates the config and selects `src/model.py`). The experts run with tensor
parallelism: every rank holds all 64 experts with 1/4 of the expert
intermediate size. There is no expert parallelism. The router weight, the
router logits and the softmax are FP32 in prefill and in decode, and the
router runs the NKI kernel in `src/kernels/ernie45_router_topk.py`.

### Exceptions

- **Other parallel layouts:** TP degrees other than 4, LNC 1, expert
  parallelism and more than one node are untested on device.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** not supported.
- **Prefix caching, chunked and segmented prefill:** untested on device. Every
  run sets `--max-num-batched-tokens` equal to `--max-model-len`, so each
  prompt prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use a 4,096-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 4,096 tokens, is untested. A longer `--max-model-len`, up to the 131,072
  tokens of the checkpoint, is untested.
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling:**
  untested.
- **No dataset evaluation and no performance figures.**
