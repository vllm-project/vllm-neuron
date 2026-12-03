# OPT (facebook/opt-125m, Text)

Serve [facebook/opt-125m](https://huggingface.co/facebook/opt-125m)
(architecture `OPTForCausalLM`, the 125M-parameter member of the OPT family of
decoder-only language models) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The checkpoint stores float16 weights in a PyTorch
`pytorch_model.bin` file (no safetensors); the implementation reads that file,
casts the weights to BF16 at load and computes in BF16. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
implementation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/opt
```

The install adds a `vllm.general_plugins` entry point (`opt_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` find the model with no
other setup. `pip uninstall vllm-neuron-contrib-opt` removes the
registration.

vLLM 0.32.0 ships its own `OPTForCausalLM`; the install replaces that entry
with this Neuron implementation. Unlike vLLM's class, it accepts only a BF16
model dtype and the checkpoint variants listed under "Example Checkpoints",
rejects an FP8 KV cache, a `max_model_len` above the 2,048 positions and a
`max_num_batched_tokens` below `max_model_len` (unless segmented prefill is
on), and supports neither pipeline parallelism nor prompt embeddings.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve facebook/opt-125m \
    --revision 27dcfa74d334bc871f3234de431e71c6eeba5dd6 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

`"logical_nc_config": 1` keeps LNC 1 (the default of vLLM Neuron
0.32.0.1.3.0) where the environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for
example under the Kubernetes Neuron device plugin; TP 1 then uses 1 of the
128 logical NeuronCores of a trn2.48xlarge. `--dtype bfloat16` is required
(the checkpoint config says float16, and the factory accepts only bfloat16).
`--max-model-len` is the model's 2,048 positions, the largest length the
factory accepts, and `--max-num-batched-tokens` equals it so every prompt
prefills in one step. The buckets are the shapes of the two integration test
cases. The engine compiles its graphs before it reports ready, so the command
raises `VLLM_ENGINE_READY_TIMEOUT_S` (600 seconds by default).

Then send a request. OPT-125m is a base model with no chat template, so use
the completions endpoint:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "facebook/opt-125m",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="facebook/opt-125m",
    revision="27dcfa74d334bc871f3234de431e71c6eeba5dd6",
    tensor_parallel_size=1,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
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

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("OPTForCausalLM", OPTForCausalLM)` with the
factory from `src/factory.py` before you build the engine (Option 1 in
`contrib/README.md`). The engine-core and worker processes inherit that
registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

The model reads only `pytorch_model.bin` (about 250 MB) of the weight formats
in the Hub repository. With a Hub id, `--revision` pins the config and the
tokenizer, but the weight loader reads the weights from the default branch.
To pin the weights as well, download the revision and pass the local
directory (`./opt-125m`) as the model:

```bash
hf download facebook/opt-125m \
    --revision 27dcfa74d334bc871f3234de431e71c6eeba5dd6 \
    --include "*.json" "*.txt" "pytorch_model*.bin" \
    --local-dir ./opt-125m
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | TP 1, LNC 1: device results pending | Not tested   |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/facebook/opt-125m> at revision
  `27dcfa74d334bc871f3234de431e71c6eeba5dd6`, which the tests pin. The
  checkpoint is released under the OPT-175B License Agreement (`LICENSE.md`
  in the repository), which grants use for non-commercial research purposes
  only. It stores float16 weights (one 250 MB `pytorch_model.bin`).

Other `OPTForCausalLM` checkpoints have the same architecture, but none was
run. The implementation rejects `do_layer_norm_before: false` (for example
`facebook/opt-350m`), a `word_embed_proj_dim` different from `hidden_size`
(the `project_in` and `project_out` layers), an activation other than ReLU,
`enable_bias: false`, `layer_norm_elementwise_affine: false`,
`tie_word_embeddings: false`, a model dtype other than BF16, a
`max_model_len` above `max_position_embeddings`, and a TP size that does not
divide the heads, the MLP size and the vocabulary or that gives an odd head
count per rank (the 12 heads and the 50,272-id vocabulary of
`facebook/opt-125m` allow TP 1 and 2).

## Testing

Run each command from the repository root, one model folder per pytest
invocation (every contrib folder has a `test_model.py`), or pass
`--import-mode=importlib`. The tests read the files of the pinned revision;
set `OPT_CHECKPOINT_PATH` to a local copy (see above) to run offline, or let
them download about 250 MB.

The integration test serves the model through vLLM on Neuron at TP 1 and
LNC 1 on one trn2.48xlarge and validates its raw logits against a HuggingFace
reference: two prompts (25 and 12 tokens), 16 generated tokens each, at batch
1 and batch 4, with a 2,048-token `max_model_len`. The longest validated
sequence is 41 tokens; logit accuracy at longer contexts is untested.

```bash
pytest contrib/models/opt/test/integration/test_model.py \
    -v -s --timeout=3600
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes. The
model scores 50,272 ids and the tokenizer has 50,265, so the test requests
the logits of every id with `detokenize=False` instead of using the plugin's
`create_offline_vllm_generate_fn`, which sizes each row from the tokenizer.

### Unit tests (CPU mode)

The 34 unit tests run in CPU mode with no Neuron hardware, in about three
minutes:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/opt/test/unit/ -v --timeout=1800
```

- `test_loading.py` (24 tests): the registration contract (the architecture
  string, the exported factory, vLLM's text-generation model protocol and the
  plugin entry point), the factory checks of the OPT variants and of the
  engine settings, the config parse and the legal TP sizes, the prefill KV
  write of a padding slot, the `.bin` reader and the ReLU MLP path (each also
  asserts the plugin gap it fills), the TP 2 weight shards against the raw
  `torch.load` tensors, the TP 1 and TP 2 full-model logits (a 64-token
  prefill and 16 decode steps) against HF `OPTForCausalLM` in FP32 and BF16,
  the pinned revision in both READMEs, and the integration test constants.
- `test_components.py` (6 tests): layer-0 attention (a 1,024-token prefill,
  then 32 decode steps) and the MLP (a 2,048-token prefill and 64
  single-token decode calls) at TP 1 and TP 2, against reference math from
  the raw checkpoint tensors in FP32 and BF16.
- `test_e2e_cpu.py` (4 tests): full `LLM(...)` runs at TP 1 compared with HF
  `OPTForCausalLM` (teacher forced, FP32 and BF16): a random-weight tiny OPT
  through the NKI kernels in the simulator and through the torch fallbacks,
  one random-weight layer at the OPT-125m shapes through the NKI kernels with
  every torch fallback turned into an error, and the pinned checkpoint with
  the two integration prompts in one batch of 2 through the torch fallbacks.
  There are no module tests.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_opt_src`, so
the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`opt_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 1 | 0.32.0 | 0.32.0.1.3.0 | pending | pending | pending |

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `neuron_native` backend | pending |
| `test_model_accuracy[1-2048]` | TP 1, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, one decode bucket of 1, 2 prompts of 25 and 12 tokens × 16 greedy tokens | pending |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | pending |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | pending |
| `vllm serve` long-prompt smoke | The same server; one prompt of up to 1,728 tokens, `max_tokens` 256, `temperature` 0, `ignore_eos` | pending |

#### Logit validation

Pending.

#### Serve smoke

Pending: `The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`
at `temperature` 0 and `max_tokens` 32, first 60 characters of each output.

### Exceptions

- **Not tested on device:** TP 2 (it passes the factory checks and runs in
  the CPU unit tests), LNC 2, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- **Context and batch:** the integration test validates logits up to 41
  positions and at batch 1 and 4 only; the factory rejects a `max_model_len`
  above the 2,048 positions.
- **Not supported:** quantized weights, an FP8 KV cache, prompt embeddings
  and pipeline parallelism.
- **Not tested:** prefix caching, chunked and segmented prefill, LoRA,
  speculative decoding, non-greedy sampling and async scheduling.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not compared with a reference.
- **Not run:** other `OPTForCausalLM` checkpoints, and the offline `LLM(...)`
  example as written (the integration test uses the same TP, LNC, model
  length, block size and prefill bucket).
