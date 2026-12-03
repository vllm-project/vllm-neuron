# Kimi-Linear (Kimi-Linear-48B-A3B)

Serve [Kimi-Linear-48B-A3B-Base](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base)
(`KimiLinearForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor and expert parallelism. Kimi-Linear is a hybrid
MoE decoder of 27 layers: 20 KDA (Kimi delta attention) linear-attention
layers with a recurrent state, 7 MLA (multi-head latent attention) layers
without RoPE, and a 256-expert MoE block with a shared expert in each layer
after the first, which has a dense MLP. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the kernels and
the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/kimi_linear
```

The install adds `src/` as the package `kimi_linear_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`KimiLinearForCausalLM` (Option 3 in [contrib/README.md](../../README.md)).
vLLM runs the entry point in every process it starts, so `vllm serve` and
`LLM(...)` need no other setup. vLLM 0.32 ships its own
`KimiLinearForCausalLM`; while this folder is installed, the entry point
replaces vLLM's class for that architecture with the Neuron one, and
`pip uninstall vllm-neuron-contrib-kimi_linear` removes the replacement. The
Neuron class refuses prefix caching, chunked prefill and speculative decoding
(see "Exceptions"). Its expert routing follows vLLM's and the transformers
`KimiLinearForCausalLM`: the selection bias (`e_score_correction_bias`)
chooses the experts, and the unbiased sigmoid scores weight them.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 with expert parallelism (EP 16) at
LNC 1 on one `trn2.48xlarge` (16 of its 128 logical NeuronCores), a
2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
vllm serve moonshotai/Kimi-Linear-48B-A3B-Base \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 3b171c17bfc4ee348599b6781a2ca8715c21c8dc \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("moonshotai/Kimi-Linear-48B-A3B-Base", revision="3b171c17bfc4ee348599b6781a2ca8715c21c8dc")`
  returns as the model.
- `--trust-remote-code` loads the checkpoint's tiktoken tokenizer
  (`tokenization_kimi.py`). vLLM reads `config.json` with its own
  `kimi_linear` config class, and the model code is the code in `src/`.
- `--enable-expert-parallel` splits the 256 experts over the 16 ranks (16
  experts with the full intermediate dim of 1024 on each rank), which the
  MoE kernels need. Without it each rank keeps all experts with a 64-wide
  intermediate shard, and the routed experts run a dense torch path.
- The model is hybrid, so vLLM Neuron serves it on Model Runner V2 with a
  recurrent state cache. The platform sets the KV block size so that an
  attention page holds one recurrent state page; do not pass `--block-size`.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching, because the KDA layers do not save intermediate state
  checkpoints.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. The factory refuses a smaller value and segmented
  prefill (`kv_segment_size_buckets`).
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout (600 s by default) and the per-graph
  compile timeout for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "moonshotai/Kimi-Linear-48B-A3B-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/kimi_linear), the
# plugin entry point registers the model in every vLLM process.
llm = LLM(
    model="moonshotai/Kimi-Linear-48B-A3B-Base",
    revision="3b171c17bfc4ee348599b6781a2ca8715c21c8dc",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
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
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("KimiLinearForCausalLM", KimiLinearForCausalLM)`
before you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 16 with EP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base> at revision
  `3b171c17bfc4ee348599b6781a2ca8715c21c8dc`, the revision the tests pin.
  The checkpoint is published under the MIT license.

No other `KimiLinearForCausalLM` checkpoint was run.
[Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)
has the same `config.json` apart from the `transformers_version` field and is
untested. The config and the factory refuse a model type other than
`kimi_linear`, a dtype other than bfloat16, a `quantization_config`, a
`neuron_config` quantization other than `bf16`, q LoRA (`q_lora_rank`), RoPE
or an output gate in the MLA layers, a router other than sigmoid, grouped
top-k with more than one group, `moe_layer_freq` other than 1, tied
embeddings, a full-rank KDA gate, KDA key heads that differ from the value
heads, a KDA head dim above 128, layer lists that do not split the layers
into KDA and full-attention layers, speculative decoding, prefix caching, an
FP8 KV cache and other recurrent state dtypes. The model refuses a
tensor-parallel degree that does not divide the 32 MLA heads, the 32 KDA
heads, the dense and shared-expert intermediate dims and the vocabulary, and
an EP degree that does not divide the TP degree and the 256 experts.

## Testing

The integration test reads the checkpoint from `KIMI_LINEAR_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, tokenizer,
remote-code and safetensors files of the pinned revision from the
HuggingFace Hub (about 98 GB). It serves the model through vLLM on Neuron at
TP 16 with EP 16 and LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a
2048-token model length, and validates the raw logits of 16 decoded tokens
for each of two short prompts against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. The reference is the checkpoint loaded as the
`KimiLinearForCausalLM` that transformers 5.17 ships (`load_reference` in
`test/kimi_linear_test_utils.py`); the checkpoint's own remote modeling code
needs the `fla` Triton kernels, which do not run on CPU. The FP32 pass needs
about 200 GB of host memory. Batch 4 runs four copies of each prompt. Each
prompt is prefilled in one step. The test asserts `result.passed`: every
prompt passes the two-way check, or the aggregate three-way score passes.
Longer prompts, up to the 2048-token model length, are untested for accuracy.

```bash
KIMI_LINEAR_CHECKPOINT=/data/kimi-linear-48b-a3b-base \
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    pytest contrib/models/kimi_linear/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kimi_linear/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 61 passed, 0 failed, 0 skipped.

- `test_loading.py` (45 tests): the entry point, the `ModelRegistry`
  entry and the hybrid flags; the config parse of the pinned `config.json`
  as the vLLM config class, a JSON path and a dict; the config, factory and
  engine-setting refusals; the recurrent state geometry at TP 16 from the
  model and from the factory; the model built on the meta device at TP 1, 2,
  4, 8, 16 and 32 with and without EP, with the shard shapes of each layer
  type and the cache declaration, and refused at TP 3 and 64 and at EP
  degrees that do not divide TP 16; the checkpoint mappings against the
  20,493 tensors of the pinned checkpoint index.
- `test_model_cpu.py` (6 tests): a tiny random-weight checkpoint in the
  layout of the real one, loaded through `load_weights` and run with step
  metadata in the Model Runner V2 format: a prefill in one step or in two
  chunks (the second chunk reads the state and the latent cache of the
  first), then four decode steps with a pad row (null slot, null block table,
  null state page). The unwritten state pages and cache rows start as NaN. In
  FP32 at TP 1, TP 2 and TP 2 with EP 2, the logits of every step match HF
  `KimiLinearForCausalLM` within 1e-4 of the largest logit, with top-2
  routing and a nonzero selection bias.
- `test_kernels_cpu.py` (8 tests): the torch KDA recurrence against the
  transformers KDA functions in FP32; the KDA NKI kernel and the nkilib dense
  MLA kernel in the NKI simulator (`NKI_SIMULATOR=1`) against their torch
  paths; the dense MLA attention with NaN cache rows after the last real
  token.
- `test_tiny_e2e.py` (2 tests): a tiny checkpoint through `LLM(...)` on Model
  Runner V2 at TP 2, without and with expert parallelism: two prompts (37 and
  42 tokens), each prefilled in its own step and then decoded together in
  one batch, 4 greedy tokens each, the raw
  logits of every vocabulary id against FP32 and BF16 HF references (at most
  5x the BF16 error). Its checkpoint routes each token to all 8 experts, so
  BF16 rounding cannot flip a top-k choice; `test_model_cpu.py` checks the
  top-2 routing in FP32.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_kimi_linear_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/kimi_linear_test_utils.py` holds the pinned config, the HF reference
loader and the tiny checkpoint. `test/conftest.py` puts `test/` on
`sys.path`, registers the `integration` marker, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 16 with EP 16, with the checkpoint at
the pinned revision. It runs the unit tests, the two integration test cases
and a serve smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `KimiLinearForCausalLM` (`src/factory.py`
validates the config and builds `src/model.py`). At TP 16 each rank holds 2
of the 32 MLA heads and 2 of the 32 KDA heads, 16 of the 256 experts (EP 16)
with their hidden dim padded from 2,304 to 2,560, 64 of the 1,024
shared-expert channels and 10,240 vocabulary rows, about 6.9 GB of BF16
weights per rank, with 12 GiB of HBM per rank at LNC 1. The recurrent state
of a KDA layer takes one 135,680-byte page per request on each rank (a BF16
convolution window and an fp32 delta-rule state); an MLA layer keeps 1,152
bytes for each token (576 BF16 values).

### Exceptions

- **Other parallel layouts:** TP degrees other than 16, TP 16 without EP,
  LNC 2 and more than one node are untested on device; TP 1 and 2 run only in
  the CPU unit tests, on a tiny random-weight checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Context:** logits are checked on two short prompts with 16 generated
  tokens at a 2048-token model length. Longer prompts and model lengths (the
  config allows 1,048,576 positions) are untested.
- **Not supported:** quantization and the FP8 KV cache, prefix caching,
  chunked and segmented prefill, and speculative decoding (each refused by
  the factory), LoRA and data parallelism.
- **Untested on Neuron:** prompt embeddings and non-greedy sampling. The state
  hand-off between two prefill chunks runs only in the CPU unit tests.
- **Also untested:** checkpoints other than
  `moonshotai/Kimi-Linear-48B-A3B-Base` at the pinned revision (also
  `moonshotai/Kimi-Linear-48B-A3B-Instruct`), and the offline `LLM(...)`
  example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
