# InternLM2 (internlm2-7b)

Serve [internlm2-7b](https://huggingface.co/internlm/internlm2-7b)
(`InternLM2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense base model with about
7.7B parameters and the Llama layout: 32 layers, hidden size 4096,
grouped-query attention with 32 query and 8 KV heads of size 128, a SiLU gated
MLP of size 14336, RoPE with theta 1,000,000 and no scaling, a 32768-position
context in the config, and a 92544-entry vocabulary with an untied output
head. The checkpoint stores PyTorch `.bin` shards with Q, K and V of each
layer in one grouped `wqkv` tensor, which `src/checkpoint.py` reads and
splits. `src/README.md` describes the implementation, the kernels and the
status of each feature.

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
pip install -e contrib/models/internlm2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternLM2ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM maps `InternLM2ForCausalLM` to
its own InternLM2 class; while this folder is installed, the Neuron
implementation replaces that class for every checkpoint with this
architecture string. `pip uninstall vllm-neuron-contrib-internlm2` removes it.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`).

### Serve with the OpenAI-compatible server

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve internlm/internlm2-7b \
    --revision 8fbef1b948aa2f021030c942308f123e9ffe58bf \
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

- The three timeouts (defaults 600 s, 600 s and 300 s) give the first start
  time to compile the 32-layer graphs.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 8 at LNC 1 uses 8 of the 128 logical NeuronCores of a `trn2.48xlarge`
  and puts 4 query heads and 1 KV head on each rank. LNC 1 is the
  0.32.0.1.3.0 default; it is set explicitly because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals the model length, so every prompt
  prefills in one step into the single 2048-token prefill bucket. Without
  segmented prefill (`kv_segment_size_buckets`) the factory refuses a smaller
  value.
- With `all_greedy` the server samples greedily for every request.
- On the first start each rank reads the `.bin` shards of the pinned revision
  (about 15.5 GB, downloaded to `--download-dir` or the HuggingFace cache).
  No converted copy is written.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "internlm/internlm2-7b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

vLLM 0.32 loads the tokenizer of the `internlm2` model type as a generic fast
tokenizer. It gives the same token ids as the SentencePiece tokenizer of the
checkpoint, but it does not put the `<s>` (BOS, id 1) token first, as the
checkpoint tokenizer does. Text prompts through vLLM therefore start without
BOS. To send BOS, pass token ids (`"prompt": [1, ...]`); the integration test
does that.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="internlm/internlm2-7b",
    revision="8fbef1b948aa2f021030c942308f123e9ffe58bf",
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
`ModelRegistry.register_model("InternLM2ForCausalLM", InternLM2ForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 8, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

## Example Checkpoints

- <https://huggingface.co/internlm/internlm2-7b> at revision
  `8fbef1b948aa2f021030c942308f123e9ffe58bf`, the revision that the tests and
  the commands above pin (BF16, about 15.5 GB in two `pytorch_model-*.bin`
  shards). The Hub lists the license as `other`: the model card puts the code
  under Apache-2.0 and opens the weights for academic research, with free
  commercial use after an application to the model authors.

Other `InternLM2ForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) raises a `ValueError` for a non-BF16 or quantized
checkpoint, a `hidden_act` other than `silu`, `bias` set, tied word
embeddings, RoPE scaling (for example `dynamic`), a KV cache dtype other than
BF16, `max_num_batched_tokens` below `max_model_len` without segmented
prefill, `neuron_config` data-parallel sizes above 1, and decode context
parallelism. The weight load refuses a checkpoint tensor that the model does
not read, for example a bias. The model refuses a TP size that does not
divide the 32 query heads, the 14336 MLP columns or the vocabulary, or that
is neither a divisor nor a multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its per-token logits against a CPU reference. It needs 8
NeuronCores. It reads the checkpoint from `INTERNLM2_CHECKPOINT_PATH` (a
local copy of the pinned revision), or downloads the pinned revision from the
HuggingFace hub (about 15.5 GB).

```bash
INTERNLM2_CHECKPOINT_PATH=/path/to/internlm2-7b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm2/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 2048-token model length, with
two short prompts and 16 decoded tokens per prompt, and compare the raw
logits with FP32 and BF16 references using the template's BF16 tolerance map.
The test asserts `result.passed` (every prompt within the tolerance map, or
the aggregate σ-ratio at most 1.0, or the aggregate Bhattacharyya check) and,
for every prompt, the per-prompt checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`: the largest L∞ and L2 errors of the Neuron logits against
FP32 are below 1.5x those of the CPU BF16 reference. It raises the three
timeouts under Usage unless they are already set.

The remote modeling code does not build with transformers 5.17 (its RoPE
setup reads `rope_scaling["type"]`, and transformers 5 makes `rope_scaling`
an alias of `rope_parameters`, which has no `"type"` key). The reference is
therefore `test/internlm2_reference.py`, a pure-torch transcription of the
remote forward pass on the original weights;
`test_reference_matches_remote_code` checks on CPU that both give the same
logits on random weights (equal in BF16, within 1e-4 in FP32). On
transformers 5.17, `AutoTokenizer` builds a fast tokenizer for this
checkpoint that splits words in the wrong places, so the test takes the
prompt ids from the remote SentencePiece tokenizer class, with BOS first.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (about 1.6 MB: the config, the weight index,
the tokenizer and the remote code) from `INTERNLM2_CHECKPOINT_PATH`, or from
the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm2/test/unit/ -v --timeout=3600
```

- `test_loading.py`: the plugin entry point, the pinned config and weight
  index, the tokenizers, the config parse, every factory check, the TP head
  split at TP 1 to 16, the checkpoint mapping coverage, and loads of tiny
  random-weight checkpoints through `load_weights` at TP 2 (`.bin` and
  `.safetensors`) and TP 8 (the internlm2-7b head layout), checked against
  shards cut from the original tensors.
- `test_checkpoint.py`: the `wqkv` split against the index rule of the remote
  code, the `.bin` and `.safetensors` reader, and the Hub download at the
  engine's revision.
- `test_reference.py`: the reference against the remote modeling code, the
  split weights against the reference, the reference KV cache, and the
  golden passes on the reference.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on a tiny
  `.bin` checkpoint, with a single-step prefill of two prompts and a
  700-token prompt in two segmented-prefill steps, with the raw logits
  checked against the reference.

The end-to-end cases run through both the NKI kernels in the simulator
(`NKI_SIMULATOR=1`) and the torch fallbacks, and require the L-inf error
against FP32 to be at most 5x that of the BF16 reference. This folder has no
`test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_internlm2_src`), so they do not need the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` for that loader,
`test/internlm2_test_utils.py` and `test/internlm2_reference.py`, and shuts
down the plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will report, from one `trn2.48xlarge`
with the 0.32.0.1.3.0 Deep Learning Container at TP 8 and LNC 1: the
environment (image, instance, LNC, TP and the versions of vLLM, vllm-neuron,
torch, transformers and neuronx-cc), the unit test counts, both cases of the
integration test with the per-prompt logit validation table, the criterion
that passed and the per-prompt checks, and a `vllm serve` smoke run of the
command above (`/v1/completions`, `temperature` 0, `max_tokens` 32, the
prompts `The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):`), plus one serve request with a prompt of 1280 to 1472
tokens and 512 generated tokens, which checks only that the request completes
with 512 tokens.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (in the CPU unit tests the tiny model runs
  at TP 2, and the weight load runs at TP 2 and TP 8), LNC 2, Trn3, and vLLM
  Neuron versions other than 0.32.0.1.3.0.
- Long prompts. The logit validation covers only the two short prompts at a
  2048-token model length, and the serve check sends one prompt of at most
  1472 tokens without a logit check. Longer prompts, and model lengths other
  than 2048 up to 32768, are untested.
- Batch sizes other than 1 and 4.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), RoPE scaling (refused),
  prefix caching, LoRA, prompt embeddings, speculative decoding and pipeline
  parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the reference, not
  longer generations.
- Text prompts with BOS through vLLM's tokenizer (see Usage), and
  chat-template prompts. The tests send plain-text prompts.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture.
