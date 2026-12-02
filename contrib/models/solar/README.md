# Solar Pro (solar-pro-preview-instruct)

[solar-pro-preview-instruct](https://huggingface.co/upstage/solar-pro-preview-instruct)
(`SolarForCausalLM`) is a dense decoder-only chat model with about 22.1B
parameters: 64 layers, hidden size 5120, grouped-query attention with 40 query
and 10 KV heads of size 128, a SiLU gated MLP of size 17920 without a bias,
RMSNorm, RoPE with theta 10,000 over 4096 positions, a 2047-token sliding
window, and a 32128-entry vocabulary with an untied LM head. It has the Llama
decoder layout plus block skip connections: before some decoder layers the
model stores the residual stream, and before others it blends a stored state
into it (`stored * 0.8 + hidden * 0.2`).

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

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
pip install -e contrib/models/solar
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `SolarForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM 0.32 maps `SolarForCausalLM` to its own class
(`vllm/model_executor/models/solar.py`). While this folder is installed, its
Neuron implementation replaces that class for every checkpoint with this
architecture string. `pip uninstall vllm-neuron-contrib-solar` removes it.

The Neuron implementation accepts less than vLLM's class:

- vLLM's class applies the 2047-token sliding window of the config and
  accepts model lengths up to the 4096 positions of the config. This
  implementation has no sliding-window attention. It refuses a
  `--max-model-len` above 2047, the largest length at which the sliding
  window masks no key, so its full causal attention gives the same result as
  the checkpoint's attention.
- vLLM's class also handles quantized checkpoints, LoRA and pipeline
  parallelism. This implementation covers BF16 checkpoints only, a BF16 KV
  cache, the `default` RoPE type, no projection biases and an untied LM head,
  and TP sizes that divide the 40 query heads and the 17920 MLP columns. The
  factory and the model raise a `ValueError` for any other of these settings
  (see Example Checkpoints). The implementation has no code for LoRA, prompt
  embeddings or pipeline parallelism.

The checkpoint ships its own config code, so every command below passes
`--trust-remote-code` (`trust_remote_code=True`). The config code runs with
the transformers 5.17 of the 0.32.0.1.3.0 container.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2040-token model length):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve upstage/solar-pro-preview-instruct \
    --revision dd4bcf7006df9b1ce3f87711e702e4063832aae3 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2040 \
    --max-num-batched-tokens 2040 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2040]}}'
```

- The three timeouts (engine start, graph compile, model execution) give the
  first start time to compile the 64-layer graphs. Their defaults are 600 s,
  600 s and 300 s.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights, the remote config code and the tokenizer
  files to the revision that the tests use (vLLM uses the model revision for
  the tokenizer when `--tokenizer-revision` is not set).
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: TP 8 cannot split
  the 10 KV heads, so the model adds zero KV groups (see `src/README.md`) up
  to 64 query heads and 16 KV heads. Each rank holds 8 query heads and 2 KV
  heads; ranks 0 to 4 hold the 40 real query heads and ranks 5 to 7 hold only
  zero heads. At LNC 1 a `trn2.48xlarge` has 128 logical NeuronCores, and TP 8
  uses 8 of them (8 physical NeuronCores, 12 GiB of HBM per rank). The 44.3 GB
  of BF16 weights, with the zero heads, are about 6.2 GB per rank. LNC 1 is
  the default of vLLM Neuron 0.32.0.1.3.0; the key sets it explicitly, because
  a Kubernetes Neuron device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2040` is the model length of the integration test: the
  largest multiple of the TP degree that is not above the 2047-token sliding
  window (prefill splits its tokens over the TP ranks). The factory refuses a
  model length above 2047. Model lengths other than 2040 are untested.
- `--max-num-batched-tokens 2040` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2040]` compiles one prefill graph, so a
  shorter prompt is padded to 2040 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` when segmented prefill
  is off (no `kv_segment_size_buckets`), because a later prefill step would
  then not read the earlier ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it, which this configuration leaves
  off.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "upstage/solar-pro-preview-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/solar), the
# plugin entry point registers SolarForCausalLM in every vLLM process.
llm = LLM(
    model="upstage/solar-pro-preview-instruct",
    revision="dd4bcf7006df9b1ce3f87711e702e4063832aae3",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2040,
    max_num_batched_tokens=2040,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2040],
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
`ModelRegistry.register_model("SolarForCausalLM", SolarForCausalLM)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a
custom model with vLLM?"). That registration reaches vLLM's engine-core and
worker processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Pending (TP 8, LNC 1) | Not tested |

The integration test and the serve command target TP 8 at LNC 1 on one
`trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0; the device results are pending
(see the validation report). Everything outside that cell is untested, not
known to be broken.

## Example Checkpoints

- <https://huggingface.co/upstage/solar-pro-preview-instruct> at revision
  `dd4bcf7006df9b1ce3f87711e702e4063832aae3`, the revision that the tests and
  the commands above pin (BF16, nine safetensors files, about 44.3 GB, with
  remote config and modeling code). The checkpoint is under the MIT license.

Other `SolarForCausalLM` checkpoints are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- `attention_bias: true` or `mlp_bias: true`;
- tied word embeddings;
- RoPE scaling (a RoPE type other than `default`);
- a `hidden_size` that is not a multiple of 128, or not a multiple of
  `num_attention_heads`;
- block skip connection lists with a layer index outside the model, a blend
  layer with no earlier store layer, or a `bskcn_tv` without exactly 2 values;
- a `max_model_len` above the `sliding_window` of the config (2047);
- a KV cache dtype other than BF16 (`--kv-cache-dtype`), or
  `fp8_packed_kv`;
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill
  off (no `kv_segment_size_buckets`);
- the `neuron_config` data-parallel sizes (`attention_dp_size`,
  `mlp_dp_size`, `embedding_dp_size`, `lm_head_dp_size`) above 1, and decode
  context parallelism.

vLLM refuses a TP size that does not divide the 40 query heads, and the model
refuses one that does not divide the 17920 MLP columns.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `SOLAR_CHECKPOINT_PATH`
(a local directory with the pinned revision). Without it, it downloads the
pinned revision from the HuggingFace hub (about 44 GB).

```bash
SOLAR_CHECKPOINT_PATH=/path/to/solar-pro-preview-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/solar/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2040]` and
`test_model_accuracy[4-2040]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2040-token model length. It has two short prompts, defined
in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens
with the checkpoint tokenizer, which adds a BOS token). Each prompt prefills
in one step (`max_num_batched_tokens` 2040, segmented prefill off). The
sliding window of the checkpoint (2047) is longer than the model length, so
no prompt can cross it, and the test has no long-prompt case. The test sets
the vLLM engine-start, compile and model-execution timeouts to 5400 s, 2400 s
and 3600 s unless they are already set.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The HF reference is the transformers `LlamaForCausalLM` on the checkpoint
weights with the Solar block skip connections added as forward pre-hooks on
the decoder layers, because the remote modeling code of the checkpoint does
not run with transformers 5.17: it imports `SlidingWindowCache` from
`transformers.cache_utils`, which transformers 5 no longer has, and it reads
`config.rope_scaling["type"]`, while transformers 5 gives `rope_scaling` the
default RoPE parameters in place of None. The golden cache key has its own
variant for this reference. The unit test `test_reference_matches_remote_code`
runs the remote modeling code with stand-ins for those two transformers 4
behaviours and checks that it gives the logits of the reference on a
random-weight tiny checkpoint.

The tokenizer reports a base vocabulary of 32000 ids, and the model scores
32128 ids (the base vocabulary and 128 added tokens). The plugin's
`create_offline_vllm_generate_fn` would request only the 32000 base ids, so
the test packs the logits with `_full_vocab_generate_fn`: it requests all
32128 ids, sets `ignore_eos` (vLLM must decode all 16 tokens, as the HF
reference does) and turns off the detokenization of the logprobs.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no weight download. The tests read the metadata of
the pinned revision (the config, the weight index, the tokenizer and the
remote code, about 3 MB): from `SOLAR_CHECKPOINT_PATH` when it is set,
otherwise from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/solar/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
CPU host (CPU mode, `neuron_native` route): 77 passed, 0 failed, 0 skipped.

- `test_solar_cpu.py` (66 tests, no checkpoint): the plugin registration and
  the `pyproject.toml` entry point; the config parse of the pinned config and
  of a transformers 5 `rope_parameters` layout; the factory checks (dtype,
  quantization, activation, projection biases, tied embeddings, RoPE type,
  hidden size, the block skip connection lists, `neuron_config` quantization,
  data-parallel sizes and `fp8_packed_kv`, the model length against the
  sliding window, chunked prefill without segmented prefill, KV cache dtype
  and decode context parallelism) and the accepted configurations; the
  padded head counts at TP 1, 2, 4, 5, 8, 10, 16, 20 and 32; the QKV shards with zero KV groups at TP
  2, 4, 8 and 20 against the HF GQA head layout, the three zero ranks at TP 8,
  and the o_proj shards at TP 4 and 8; the per-rank attention shapes at TP 2,
  8 and 20; the block skip connections against the layer loop of the
  checkpoint's model; the padded-vocabulary logit mask and sampler mask; and
  the prefill KV write of a padding slot (-1) to the null block.
- `test_loading.py` (6 tests): the pinned `config.json` and weight index, the
  remote config class against `config.json`, the checkpoint mapping coverage
  and the per-rank shapes and KV spec at TP 8 against the pinned weight
  index, the shards that a tiny random-weight checkpoint loads at TP 2 and TP
  4 put back together (with zeros in the padded KV groups), and
  `load_weights` at TP 1.
- `test_reference.py` (3 tests): the remote modeling code against the HF
  reference of the integration test on the tiny checkpoint (FP32 logits of 40
  tokens), a check that the block skip connections change those logits, and
  the reference config of the pinned config.
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 on the
  tiny checkpoint with its remote config code (two prompts of 37 and 21
  tokens in one batch, single-step prefill, 4 decode steps at batch 2), with
  the raw logits of every vocabulary id checked against the HF reference: the
  L-inf error against FP32 is at most 5x that of the BF16 HF model (with a
  floor of 1% of the largest FP32 logit). It runs once through the NKI kernels
  in the simulator (`NKI_SIMULATOR=1`) and once through the torch fallbacks.

The tiny checkpoint has 5 layers, hidden size 1536, 12 query and 3 KV heads
of size 128, an MLP size of 512 and a 512-entry vocabulary, with block skip
connections that store, re-store and blend, the default RoPE and an untied LM
head. At TP 2 its heads pad to 16 and 4, so each rank holds 8 query heads and
2 KV heads, as solar-pro-preview-instruct has at TP 8, and rank 1 holds one
zero KV group.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_solar_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/solar_test_utils.py` holds the shared helpers
(the pinned config, checkpoint resolution, the HF reference and the tiny
checkpoint). `test/conftest.py` puts the `test/` directory on `sys.path`,
provides the `dist_cleanup` fixture, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The component checks run in
CPU mode in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-2040]` and `test_model_accuracy[4-2040]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of up to 1,464
tokens with 512 generated tokens, which prefills in one step. The
long-prompt smoke checks that the request completes; its output is not
compared with a reference.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 2 runs in the CPU unit tests, TP 4 is
  loaded there, and TP 8 and TP 20 are only built there), LNC 2, more than one
  node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 12 tokens, each with 16 generated tokens). Model lengths other
  than 2040 are untested, and model lengths above 2047 are refused.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row.
- Chunked prefill with segmented prefill.
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  prompt embeddings, speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling.
- Chat-template prompts. The tests send plain-text prompts.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
