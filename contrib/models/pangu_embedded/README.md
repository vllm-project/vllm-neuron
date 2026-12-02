# openPangu-Embedded (openPangu-Embedded-7B-V1.1)

[openPangu-Embedded-7B-V1.1](https://huggingface.co/FreedomIntelligence/openPangu-Embedded-7B-V1.1)
(`PanguEmbeddedForCausalLM`) is a dense decoder-only chat model with about
8.0B parameters (7B without the vocabulary embedding): 34 layers, hidden size
4096, grouped-query attention with 32 query and 8 KV heads of size 128, a bias
on the Q, K, V and O projections, a SiLU gated MLP of size 12800 without a
bias, RMSNorm, RoPE with theta 16,000,000 over 32768 positions, and a
153376-entry vocabulary with an untied LM head. It has the Llama decoder
layout.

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
pip install -e contrib/models/pangu_embedded
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `PanguEmbeddedForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` find it
with no other setup. vLLM 0.32 maps `PanguEmbeddedForCausalLM` to its own
class (`vllm/model_executor/models/openpangu.py`). While this folder is
installed, its Neuron implementation replaces that class for every checkpoint
with this architecture string. `pip uninstall vllm-neuron-contrib-pangu-embedded`
removes it.

The Neuron implementation accepts less than vLLM's class. vLLM's class also
handles the other openPangu attention variants (MLA, attention sinks,
sliding windows, bidirectional attention), routed experts and quantized
checkpoints; this implementation covers the dense openPangu-Embedded decoder:
BF16 checkpoints only, a BF16 KV cache, no MLP bias, an untied LM head, the
`default` RoPE type, and TP sizes that divide the 32 query heads, the 12800
MLP columns and the vocabulary. It uses the same bias rule as vLLM's class
(`attention_bias or bias` for the Q/K/V and O bias, and `qkv_bias`, when the
config has it, for the Q/K/V bias alone). The factory and the model raise a
`ValueError` for any other of these settings (see Example Checkpoints). The
implementation has no code for LoRA, prompt embeddings or pipeline
parallelism.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`). Both run with
the transformers 5.17 of the 0.32.0.1.3.0 container.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve FreedomIntelligence/openPangu-Embedded-7B-V1.1 \
    --revision 67013c4c5cd7467546e72cbc254ceac03f333cf7 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- The three timeouts (engine start, graph compile, model execution) give the
  first start time to compile the 34-layer graphs. Their defaults are 600 s,
  600 s and 300 s.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights, the remote config and tokenizer code, and
  the tokenizer files to the revision that the tests use (vLLM uses the model
  revision for the tokenizer when `--tokenizer-revision` is not set).
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: each rank holds 4
  of the 32 query heads and 1 of the 8 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 8 uses 8 of them (8 physical
  NeuronCores, 12 GiB of HBM per rank). The 16.1 GB of BF16 weights are about
  2.0 GB per rank. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key
  sets it explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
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
        "model": "FreedomIntelligence/openPangu-Embedded-7B-V1.1",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/pangu_embedded),
# the plugin entry point registers PanguEmbeddedForCausalLM in every vLLM
# process.
llm = LLM(
    model="FreedomIntelligence/openPangu-Embedded-7B-V1.1",
    revision="67013c4c5cd7467546e72cbc254ceac03f333cf7",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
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
`ModelRegistry.register_model("PanguEmbeddedForCausalLM", PanguEmbeddedForCausalLM)`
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

- <https://huggingface.co/FreedomIntelligence/openPangu-Embedded-7B-V1.1> at
  revision `67013c4c5cd7467546e72cbc254ceac03f333cf7`, the revision that the
  tests and the commands above pin (BF16, four safetensors files, about 16.1
  GB, with remote config, tokenizer and modeling code).

The checkpoint is under the OPENPANGU MODEL LICENSE AGREEMENT VERSION 1.0
(the `LICENSE` file of the checkpoint repository), not an open-source
software license. Among its terms, the license does not permit any use of the
model within the European Union, and a product or service based on the model
that is made available to third parties must show the acknowledgement
"Powered by openPangu" and the trademark notice that the license gives. Read
the license before you download or serve the checkpoint.

Other `PanguEmbeddedForCausalLM` checkpoints are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- `mlp_bias: true`;
- tied word embeddings;
- RoPE scaling (a RoPE type other than `default`);
- MLA attention (`qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim` and
  `kv_lora_rank`), routed experts (`n_routed_experts`), attention sinks
  (`param_sink_number` above 0), a sliding window (`sliding_window` or
  `interleaved_sliding_window`) and `is_causal: false`;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`), or
  `fp8_packed_kv`;
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill
  off (no `kv_segment_size_buckets`);
- the `neuron_config` data-parallel sizes (`attention_dp_size`,
  `mlp_dp_size`, `embedding_dp_size`, `lm_head_dp_size`) above 1, and decode
  context parallelism.

The model refuses a TP size that does not divide the 32 query heads, the
12800 MLP columns or the vocabulary, or that is neither a divisor nor a
multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`PANGU_EMBEDDED_CHECKPOINT_PATH` (a local directory with the pinned
revision). Without it, it downloads the pinned revision from the HuggingFace
hub (about 16 GB).

```bash
PANGU_EMBEDDED_CHECKPOINT_PATH=/path/to/openPangu-Embedded-7B-V1.1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/pangu_embedded/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined
in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens
with the checkpoint tokenizer, which adds a BOS token). Each prompt prefills
in one step (`max_num_batched_tokens` 2048, segmented prefill off). The test
sets the vLLM engine-start, compile and model-execution timeouts to 5400 s,
2400 s and 3600 s unless they are already set.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The HF reference is the transformers `LlamaForCausalLM` with
`attention_bias=True` on the checkpoint weights, because the remote modeling
code of the checkpoint does not import on a CPU host (it imports `torch_npu`,
and `LossKwargs` from `transformers.utils`, which transformers 5 no longer
has). The golden cache key has its own variant for this reference. The unit
test `test_llama_reference_matches_remote_code` imports the remote modeling
code with stand-ins for those two imports and checks that its decoder layer
and RMSNorm give the outputs of the Llama ones.

The tokenizer decodes all 153376 ids of the model, so each logit row has the
width of the HF reference. The test packs the logits with
`_greedy_generate_fn`, the plugin's `create_offline_vllm_generate_fn` with
`ignore_eos` (the end-of-sequence id of the checkpoint is the end-of-turn mark
of its chat format, and vLLM must decode all 16 tokens, as the HF reference
does) and without detokenization of the logprobs.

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
remote code, about 3 MB): from `PANGU_EMBEDDED_CHECKPOINT_PATH` when it is
set, otherwise from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/pangu_embedded/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
CPU host (CPU mode, `neuron_native` route): 76 passed, 0 failed, 0 skipped.

- `test_loading.py` (63 tests): the plugin entry point and vLLM's model
  protocol checks; the pinned `config.json` and weight index; the remote
  tokenizer; the config parse of the pinned config (raw JSON, a dict, the
  remote config class, and a transformers 5 `rope_parameters` and `dtype`
  layout) and the bias flags; the factory checks (dtype, quantization,
  activation, MLP bias, tied embeddings, RoPE type, the features of the other
  openPangu variants, `neuron_config` data-parallel sizes and `fp8_packed_kv`,
  KV cache dtype, decode context parallelism, and chunked prefill without
  segmented prefill); the TP head split and the weight and bias shapes at TP
  2, 4, 8 and 16; a config without bias; the refused TP sizes; the fused
  Q/K/V bias shards at TP 1, 2, 4, 8 and 16; the checkpoint mapping coverage
  against the pinned weight index; the Llama reference config; and a TP 2 and
  a TP 4 load of a tiny random-weight checkpoint through `load_weights`,
  checked against slices read from the safetensors file.
- `test_components.py` (11 tests): the remote modeling code against the
  Llama reference (two decoder layers in FP32 and the RMSNorm in BF16, with
  random weights and biases); the RoPE tables against the transformers Llama
  rotary embedding at positions 0 to 32767, and the refusal of RoPE scaling;
  the prefill KV write of padding slots (-1) to the null block; a check that
  the biases of the tiny checkpoint are large against the accuracy bound;
  and, against the HF Llama attention with bias of layer 0 of the tiny
  checkpoint, the attention at TP 2 and TP 4 (a 256-token single-step prefill
  and 4 decode steps on the same paged KV cache) and a segmented prefill at
  TP 2 (1224 tokens in chunks of 512, the last chunk padded with padding
  slots, each chunk reading the earlier chunks from the KV cache, then 2
  decode steps). Each attention case runs once through the NKI kernels in the
  simulator (`NKI_SIMULATOR=1`) and once through the torch fallbacks. The
  rule: the L-inf error against FP32 is at most 5x that of the BF16 HF
  attention (with a floor of 1% of the largest FP32 value).
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 4 on the
  tiny checkpoint with its remote config code (two prompts of 37 and 21
  tokens in one batch, single-step prefill, 4 decode steps at batch 2), with
  the raw logits of every vocabulary id checked against the HF Llama
  reference by the same 5x rule. It runs once through the NKI kernels in the
  simulator and once through the torch fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 4 KV heads of
size 128, an MLP size of 6400 and a 512-entry vocabulary, and keeps the Q, K,
V and O biases, the default RoPE with theta 16,000,000 and the untied LM
head. At TP 4 each rank holds 1 KV head and 1600 MLP columns, as
openPangu-Embedded-7B-V1.1 has at TP 8.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_pangu_embedded_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/pangu_embedded_test_utils.py` holds
the shared helpers (the pinned config, checkpoint resolution, the HF
reference, the tiny checkpoint and the attention harness). `test/conftest.py`
puts the `test/` directory on `sys.path`, provides the `dist_cleanup`
fixture, and shuts down the plugin's `MPExecutor` worker pool when the
session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against HF run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of up to 1,472
tokens with 512 generated tokens, which prefills in one step. The
long-prompt smoke checks that the request completes; its output is not
compared with a reference.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 2 and TP 4 run in the CPU unit tests,
  and TP 8 and TP 16 are only built there), LNC 2, more than one node, Trn3,
  and vLLM Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 12 tokens, each with 16 generated tokens). Model lengths other
  than 2048, up to 32768, are untested.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  prompt embeddings, speculative decoding and pipeline parallelism.
- The other openPangu variants that vLLM's own class handles (refused).
- Non-greedy on-device sampling and asynchronous scheduling.
- Chat-template prompts. The tests send plain-text prompts, and the
  checkpoint's reasoning modes (fast and slow thinking) are not exercised.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
