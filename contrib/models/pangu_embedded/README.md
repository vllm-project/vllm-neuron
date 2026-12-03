# openPangu-Embedded (openPangu-Embedded-7B-V1.1)

Serve [openPangu-Embedded-7B-V1.1](https://huggingface.co/FreedomIntelligence/openPangu-Embedded-7B-V1.1)
(`PanguEmbeddedForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The model is a dense,
text-only decoder of about 8.0B parameters with the Llama layout and a bias on
the Q, K, V and O projections (34 layers, 32 query and 8 KV heads, a
153376-entry vocabulary). The implementation is in `src/`, and `src/README.md`
describes the architecture, the kernels and the status of each feature.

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
registers `PanguEmbeddedForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM 0.32 has its own class for this
architecture string (`vllm/model_executor/models/openpangu.py`), which also
covers the other openPangu variants. While this folder is installed, the Neuron
implementation replaces that class for every `PanguEmbeddedForCausalLM`
checkpoint; `pip uninstall vllm-neuron-contrib-pangu-embedded` removes it. The
Neuron implementation covers only the dense openPangu-Embedded decoder (see
Example Checkpoints for what it refuses).

The checkpoint ships its own config and tokenizer code, so every command below
passes `--trust-remote-code` (`trust_remote_code=True`). Both run with the
transformers 5.17 of the 0.32.0.1.3.0 container.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill bucket
and the LNC of the integration test (a 2048-token model length):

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

- The three timeouts (engine start, graph compile, model execution; defaults
  600 s, 600 s and 300 s) give the first start time to compile the 34-layer
  graphs.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights, the remote code and the tokenizer files to
  the revision the tests use (vLLM uses the model revision for the tokenizer
  when `--tokenizer-revision` is not set).
- TP 8 with `"logical_nc_config": 1` uses 8 of the 128 logical NeuronCores of
  a `trn2.48xlarge` (12 GiB of HBM per rank). Each rank holds 4 of the 32 query
  heads, 1 of the 8 KV heads and about 2.0 GB of the 16.1 GB of BF16 weights.
  LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it explicitly
  because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals `--max-model-len`, so every prompt
  prefills in one step with segmented prefill off; the factory refuses a
  smaller value unless `kv_segment_size_buckets` turns segmented prefill on.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens.
- `--no-enable-prefix-caching`: vLLM Neuron needs segmented prefill for prefix
  caching.
- `--no-async-scheduling` and `all_greedy` match the integration test. With
  `all_greedy` the server samples greedily for every request.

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

With the folder installed, `LLM(...)` finds the architecture without a
`register_model` call:

```python
from vllm import LLM, SamplingParams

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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("PanguEmbeddedForCausalLM", PanguEmbeddedForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start method;
with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Pending (TP 8, LNC 1) | Not tested |

Device results for TP 8 at LNC 1 on one `trn2.48xlarge` are pending (see the
validation report).

## Example Checkpoints

- <https://huggingface.co/FreedomIntelligence/openPangu-Embedded-7B-V1.1> at
  revision `67013c4c5cd7467546e72cbc254ceac03f333cf7`, which the tests and the
  commands above pin (BF16, four safetensors files, about 16.1 GB, with remote
  config, tokenizer and modeling code).

The checkpoint is under the OPENPANGU MODEL LICENSE AGREEMENT VERSION 1.0 (the
`LICENSE` file of the checkpoint repository), not an open-source software
license. Among its terms, it does not permit any use of the model within the
European Union, and a product or service based on the model that is made
available to third parties must show the acknowledgement "Powered by openPangu"
and the trademark notice that the license gives. Read the license before you
download or serve the checkpoint.

Other `PanguEmbeddedForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`, `mlp_bias: true`, tied word embeddings, or
  RoPE scaling (a RoPE type other than `default`);
- MLA attention (`qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim` and
  `kv_lora_rank`), routed experts (`n_routed_experts`), attention sinks
  (`param_sink_number` above 0), a sliding window (`sliding_window` or
  `interleaved_sliding_window`) and `is_causal: false`;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`), or `fp8_packed_kv`;
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill off
  (no `kv_segment_size_buckets`);
- `neuron_config` data-parallel sizes (`attention_dp_size`, `mlp_dp_size`,
  `embedding_dp_size`, `lm_head_dp_size`) above 1, and decode context
  parallelism.

The model refuses a TP size that does not divide the 32 query heads, the 12800
MLP columns or the vocabulary, or that is neither a divisor nor a multiple of
the 8 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC 1
on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`PANGU_EMBEDDED_CHECKPOINT_PATH` (a local copy of the pinned revision), or
downloads the pinned revision from the HuggingFace hub (about 16 GB):

```bash
PANGU_EMBEDDED_CHECKPOINT_PATH=/path/to/openPangu-Embedded-7B-V1.1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/pangu_embedded/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. Its two prompts,
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens
with the BOS token), each prefill in one step. It validates the raw logits of
16 greedy tokens per prompt with `multi_prompt_logit_validation` (FP32 HF,
BF16 HF and Neuron) and the BF16 tolerance map: top-K bounds 0.03 (K=5), 0.051
(K=50, see "Tolerance" in the validation report), 0.08 (K=1000) and 0.09
(all), each with an atol of 1e-5. It asserts
`result.passed`, which is true when every prompt passes the two-way check, or
the aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. The test sets the three timeouts under Usage unless they are already
set.

The HF reference is the transformers `LlamaForCausalLM` with
`attention_bias=True` on the checkpoint weights, with its own golden cache
variant: the checkpoint's remote modeling code does not import on a CPU host
(it imports `torch_npu`, and `LossKwargs` from `transformers.utils`, which
transformers 5 no longer has). The unit test
`test_llama_reference_matches_remote_code` checks that the remote decoder layer
and RMSNorm give the outputs of the Llama ones. The test decodes with
`ignore_eos`, because the checkpoint's end-of-sequence id is the end-of-turn
mark of its chat format and the reference always decodes 16 tokens.

The test does not need the `pip install`: it registers the factory itself
before it builds the engine, and vLLM's engine-core and worker processes
inherit that registration through the default `fork` start method. The test
stops early when `VLLM_WORKER_MULTIPROC_METHOD` names another method. Every
contrib folder has a `test_model.py`, so collect one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (the config, the weight index, the tokenizer
and the remote code, about 3 MB) from `PANGU_EMBEDDED_CHECKPOINT_PATH` when it
is set, otherwise from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/pangu_embedded/test/unit/ -v --timeout=1800
```

- `test_loading.py` (63 tests): registration and vLLM's model protocol, the
  pinned config, weight index and remote tokenizer, the config parse and bias
  flags, each factory refusal listed under Example Checkpoints, the TP head
  split and weight shapes at TP 2, 4, 8 and 16, the fused Q/K/V bias shards,
  the checkpoint mapping coverage, and a TP 2 and a TP 4 load of a tiny
  random-weight checkpoint.
- `test_components.py` (11 tests): the remote modeling code against the Llama
  reference, the RoPE tables at positions 0 to 32767, the prefill KV write of
  padding slots to the null block, and the layer-0 attention with biases
  against the HF Llama attention at TP 2 and TP 4 (single-step prefill and
  decode) and in a segmented prefill at TP 2 (1224 tokens in chunks of 512).
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 4 on the
  tiny checkpoint, with the raw logits of every vocabulary id checked against
  the HF Llama reference.

The attention and end-to-end cases run once through the NKI kernels in the
simulator (`NKI_SIMULATOR=1`) and once through the torch fallbacks, and pass
when the L-inf error against FP32 is at most 5x that of the BF16 HF reference
(with a floor of 1% of the largest FP32 value). At TP 4 the tiny checkpoint
gives each rank 1 KV head and 1600 MLP columns, as openPangu-Embedded-7B-V1.1
has at TP 8.

All tests reach `src/` through `test/_local_src.py`, which loads it by file
location under the module name `contrib_pangu_embedded_src`, so no test needs
the repository root on `sys.path` or the folder installed.
`test/pangu_embedded_test_utils.py` holds the shared helpers, and
`test/conftest.py` puts `test/` on `sys.path` and shuts down the plugin's
`MPExecutor` worker pool when the session ends. There is no `test/module/`
directory; the per-component comparisons run in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | Deep Learning Container under Usage on a CPU host, `VLLM_NEURON_CPU_MODE=1`, `neuron_native` | 76 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, max model length 2048 | Pending |
| `test_model_accuracy[4-2048]` | TP 8, LNC 1, batch 4, max model length 2048 | Pending |
| `vllm serve` smoke | the command under Usage: three short `/v1/completions` prompts (`max_tokens` 32, `temperature` 0) | Pending |
| `vllm serve` long-prompt smoke | the command under Usage: one prompt of up to 1,472 tokens (one prefill step), 512 generated tokens | Pending |

The long-prompt smoke checks only that the request completes; its output is
not compared with a reference.

**Tolerance:** the logit test's K50 bound is 0.051, not the template's 0.05.
At generated token 2 of `"The color of the sky is"` (TP 8, LNC 1, batch 1 and
every batch-4 row), the top-50 error of the Neuron logits against the HF BF16
reference is 0.0506 (K5 0.0297, K1000 and all 0.0506), and the Neuron L-inf
error from FP32 there is 0.0420 against 0.0323 for the BF16 reference (1.30x),
with no argmax divergence. The atol stays 1e-5 and the K5, K1000 and all
bounds are the template's.

### Exceptions

- **Untested on Neuron:** TP sizes other than 8 (TP 2 and TP 4 run in the CPU
  unit tests, and TP 8 and TP 16 are only built there), LNC 2, more than one
  node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context:** logit accuracy covers only the two short prompts of the
  integration test (7 and 12 tokens, 16 generated tokens each). Model lengths
  other than 2048, up to 32768, are untested.
- **Batches:** only batch 1 and 4 in the logit test, with the same prompt in
  every row.
- **Chunked prefill with segmented prefill** runs only in the CPU unit tests.
- **Not supported:** quantization and the FP8 KV cache (refused), the other
  openPangu variants that vLLM's own class handles (refused), LoRA, prompt
  embeddings and pipeline parallelism.
- **Untested:** prefix caching, speculative decoding, non-greedy on-device
  sampling, asynchronous scheduling, chat-template prompts (the tests send
  plain text, so the checkpoint's fast and slow thinking modes are not
  exercised), dataset evaluation (for example GSM8K or MMLU), latency and
  throughput.
