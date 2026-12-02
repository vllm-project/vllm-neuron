# GLM-4-0414 (Text)

[GLM-4-32B-0414](https://huggingface.co/zai-org/GLM-4-32B-0414) is a 32B
parameter dense decoder-only language model: 61 layers, hidden size 6144,
grouped-query attention with 48 query heads and 2 KV heads (head_dim 128) and
no attention bias, partial interleaved RoPE over half of each head, four
RMSNorms per decoder layer ("sandwich" norms), a SwiGLU MLP of size 23040 and
a 151552-id vocabulary with an untied LM head. This folder serves it
(architecture `Glm4ForCausalLM`, `model_type: glm4`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
The implementation is in `src/`, and [src/README.md](src/README.md) describes
the architecture, the load-time RoPE permutation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4
```

The install adds a `vllm.general_plugins` entry point (`glm4_neuron`) that
registers `Glm4ForCausalLM` in every vLLM process (the API server, the engine
core and each tensor-parallel worker), so `vllm serve` and `LLM(...)` with
tensor parallelism find it with no other setup.
`pip uninstall vllm-neuron-contrib-glm4` removes the registration.

vLLM ships its own GPU `Glm4ForCausalLM`. While this package is installed, its
registration replaces vLLM's class for the architecture string. It computes
the same GLM-4-0414 forward pass as the transformers model, with these
differences from vLLM's class:

- BF16 only. The factory rejects a quantized or non-BF16 checkpoint, an
  attention bias, a RoPE type other than the default, and a
  `partial_rotary_factor` that does not give an even rotary dimension.
- Text input as token ids only: `inputs_embeds` is not supported, and there is
  no LoRA.
- A prompt longer than `--max-num-batched-tokens` needs segmented prefill (see
  below). The factory rejects a configuration in which a later prefill chunk
  would not attend to the earlier chunks of the prompt.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration test:
one trn2.48xlarge node, TP 8 at LNC 2, a 9216-token model length (prompt plus
generated tokens), 1024-token prefill chunks and up to 4 sequences. At LNC 2
a trn2.48xlarge has 64 logical NeuronCores, and TP 8 uses 8 of them (16
physical NeuronCores).

vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where a rank has 12 GiB of HBM.
The BF16 weights are about 65 GB, about 8 GB per rank at TP 8, which leaves
little room for the KV cache, so this configuration sets LNC 2 (24 GiB of HBM
per rank) with the top-level `"logical_nc_config": 2` key of
`--additional-config`. Setting `NEURON_LOGICAL_NC_CONFIG=2` in the environment
has the same effect.

The first start compiles the 61-layer graphs. The integration test and this
example set three timeouts high as a margin for that compile (vLLM's defaults
for the engine start and for one model execution are 600 s and 300 s):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve zai-org/GLM-4-32B-0414 \
    --revision 077b5c2f5c43bd3239fd605a0600229e8facbd4a \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 9216 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [4]}}'
```

`--max-num-batched-tokens 1024` below `--max-model-len 9216` makes prefill run
as segmented (chunked) prefill with one 1024-token graph and a 1024-token KV
segment: a prompt takes one prefill step per 1024 tokens, and each chunk after
the first attends to the K/V of the earlier chunks in the paged KV cache. vLLM
Neuron 0.32.0.1.3.0 turns segmented prefill on by default only when
`--max-num-batched-tokens` is a supported KV segment size (512, 1024, 2048,
4096 or 8192) below `--max-model-len`. With another value below
`--max-model-len`, segmented prefill stays off, and the factory stops the
engine start with an error, because the full-prefill path of `src/model.py`
attends only to the tokens of its own step. With `--max-num-batched-tokens`
at least `--max-model-len`, every prompt prefills in one step, and that path
is used.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-4-32B-0414",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4-32B-0414",
    revision="077b5c2f5c43bd3239fd605a0600229e8facbd4a",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=9216,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md), "How do
I register a custom model with vLLM?"), as `test/integration/test_model.py`
does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/glm4/src/, under whatever name you gave it.
from your_package.factory import Glm4ForCausalLM

ModelRegistry.register_model("Glm4ForCausalLM", Glm4ForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `Glm4ForCausalLM` instead; use
the package install in that case. `vllm serve` needs the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Device results pending (TP 8, LNC 2, one node, 9216-token model length) | Not tested |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4-32B-0414> (MIT license), the checkpoint
  the tests run. They pin revision `077b5c2f5c43bd3239fd605a0600229e8facbd4a`.

Other `Glm4ForCausalLM` (`model_type: glm4`) checkpoints are not tested. The
factory rejects a non-BF16 or quantized checkpoint, an attention bias, a RoPE
type other than the default, and a `partial_rotary_factor` that does not give
an even rotary dimension. The model also needs a TP size that divides the
attention heads, the intermediate size and the vocabulary, and that is a
multiple of the KV head count.

## Testing

The tests read the checkpoint from `GLM4_0414_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 65 GB) from the HuggingFace hub, and the unit tests download
only the metadata files of the pinned revision (`config.json`, the weight
index and the tokenizer files).

The integration test serves the model through vLLM on Neuron at TP 8 and LNC 2
on one node, with the offline `LLM(...)` API, in the configuration of the
serve example above (with `max_num_seqs` equal to the batch size): a
9216-token model length, segmented prefill in 1024-token chunks (one
1024-token prefill graph, KV segment 1024), BF16 and on-device greedy
sampling. It validates two short prompts defined in the test file, 29 and 24
tokens with the checkpoint's tokenizer, as the template does; each one
prefills in one chunk. GLM-4-0414 has no sliding window, ALiBi or chunked
attention, so the test has no long-prompt case. The test validates the raw
logits of 16 decoded tokens per prompt against a HuggingFace reference (FP32
baseline and BF16 teacher-forced pass), at batch 1 and batch 4 (four copies
of each prompt), cases `[1-9216]` and `[4-9216]`. The tolerance map is the
bf16 dense-golden map of the template (argmax bound 1e-5; top-5 0.03, top-50
0.05, top-1000 0.08, all 0.09). The test asserts `result.passed`: every
prompt passes the two-way check against the tolerance map, or the aggregate
sigma ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

```bash
GLM4_0414_CHECKPOINT_PATH=/path/to/GLM-4-32B-0414 \
    pytest contrib/models/glm4/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the HuggingFace references on the host CPU: the FP32
model (about 130 GB of host memory) and then the BF16 model, one at a time.
The run then compiles the TP 8 graphs for each case. The test sets
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` unless they are already set, and
it sets `logical_nc_config` 2 in `additional_config`.

The test packs the vLLM logits with its own `_full_vocab_generate_fn` instead
of the plugin's `create_offline_vllm_generate_fn`, because the model scores
151552 ids and the tokenizer has 151329 base tokens (see the function's
docstring). It also sets `ignore_eos`, because the HF reference always decodes
16 tokens. The comparison and the tolerance map are the plugin's.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4/test/unit/ -v -s --timeout=3600
```

The folder has 22 unit tests. 3 of them read the weights and skip unless
`GLM4_0414_CHECKPOINT_PATH` is set.

- `test_glm4_cpu.py` (15 tests): the registration contract (architecture
  string, vLLM's model protocol, the plugin entry point), the config parse,
  the factory checks (dtype, quantization, attention bias, rotary dimension,
  RoPE type), the prefill chunking check, the prefill KV write of a -1
  padding slot (it goes to the null block, not to the last block), the RoPE
  permutation and frequencies against the HF GLM-4 RoPE at positions up to
  9215 (also under a meta-device context), and a tiny random-weight decoder
  layer at TP 2 (prefill, then 64 decode steps through the KV cache) compared
  three-way with the HF `Glm4DecoderLayer`.
- `test_glm4_weight_loading.py` (4 tests): the weight mapping of the 61-layer
  model against every tensor in the checkpoint index. With
  `GLM4_0414_CHECKPOINT_PATH` set, also the TP 8 rank-7 load of every
  parameter, a meta-device build of the QKV loader, and the QKV (with the RoPE
  permutation), O, gate, up, down, embedding and LM head shards against
  independent slices of the checkpoint tensors (about 10 GB of host memory).
- `test_tiny_glm4_e2e.py` (3 tests): the whole vLLM pipeline (load, prefill,
  decode, greedy sampling) at TP 4 on a random-weight 2-layer GLM-4 with one
  KV head per rank (each replicated on 2 ranks), as the real model has at
  TP 8, against HF. It runs full prefill in one step, and segmented prefill of
  a 600-token prompt in two chunks of at most 512 tokens. The third test
  checks that the engine does not start with `max_num_batched_tokens` 384
  below a 1024-token model length, where segmented prefill is off. The TP 4
  engine needs at least 256 MiB free in `/dev/shm` (vLLM's worker queues); in
  a container started with the docker default of 64 MiB those tests skip, so
  start the container with `--shm-size` or `--ipc=host`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_glm4_src`, so the folder keeps working when it is copied into an
application. `test/glm4_test_utils.py` holds the shared checkpoint helpers, and
`test/conftest.py` puts the `test/` directory on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against
HuggingFace (the RoPE layout and one decoder layer) run in CPU mode in
`test/unit/test_glm4_cpu.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

### Exceptions

- Tensor parallel sizes other than 8, LNC 1, more than one node, and Trn3 are
  not tested on device. CPU mode covers TP 2 (one decoder layer) and TP 4 (a
  tiny model).
- Logit accuracy is validated on the two short prompts (29 and 24 tokens)
  only. Longer prompts, including a prompt that spans several prefill chunks,
  are untested for accuracy. Prompts up to 8,128 tokens with 1,024 generated
  tokens run on device only in the serve long-prompt smoke of the validation
  report, which checks that the request completes and compares no logits.
- Prompts longer than 8,128 tokens and context beyond 9216 tokens (the
  checkpoint has 32768 positions) are untested. Batch sizes other than 1 and
  4 are not tested.
- Full prefill in one step is not tested on device: the device configuration
  uses segmented prefill. CPU mode covers it with a tiny model.
- Logits are validated for the first 16 generated tokens of each prompt only.
- Quantization, the FP8 KV cache, prefix caching, LoRA, speculative decoding,
  disaggregated prefill and decode, non-greedy on-device sampling and dataset
  evaluation are not tested.
- Other plugin versions are not tested.
