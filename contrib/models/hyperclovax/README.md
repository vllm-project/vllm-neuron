# HyperCLOVAX (HyperCLOVAX-SEED-Think-14B)

This folder serves the HyperCLOVAX text model
`naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` (whose `config.json` declares
`HyperCLOVAXForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. It is a dense decoder with 14.7B parameters: 38 layers, grouped-query
attention with 48 query heads and 8 KV heads (head dimension 128), a SwiGLU
MLP, an untied LM head over a 110,592-id vocabulary, and two
HyperCLOVAX-specific features: MuP scale factors (embedding, attention softmax,
residual branch and logit multipliers) and peri-layer normalization (an extra
RMSNorm on the output of each attention and MLP branch, before the residual
add). The checkpoint stores FP32 weights; the implementation computes in BF16.
The implementation is in `src/`, and [src/README.md](src/README.md) describes
the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hyperclovax
```

The install adds a `vllm.general_plugins` entry point (option 3 in
[contrib/README.md](../../README.md)) that registers `HyperCLOVAXForCausalLM`
in every vLLM process, so `vllm serve`, `LLM(...)` and tensor parallelism find
it with no other setup. vLLM maps this architecture name to its own
implementation, and the entry point replaces that mapping while the package is
installed; see [Differences from vLLM's own implementation](#differences-from-vllms-own-implementation).
`pip uninstall vllm-neuron-contrib-hyperclovax` removes it.

The tested setup is TP 8 on one `trn2.48xlarge` at LNC 1, the default of vLLM
Neuron 0.32.0.1.3.0. TP 8 then uses 8 of the 128 logical NeuronCores of the
instance (8 physical NeuronCores), with 12 GiB of HBM per rank. The BF16
weights take about 3.7 GB per rank (14.7B parameters, 29.5 GB in BF16).

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Think-14B \
    --revision 9b74e35d4c7e4ffec489f4171273caca8948a2b9 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 9216 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1}'
```

- `--dtype bfloat16` keeps vLLM's model dtype equal to the BF16 compute dtype
  of this implementation (the loader casts each FP32 weight to BF16). The
  tests run with it.
- `--max-num-batched-tokens 1024` is smaller than `--max-model-len` and is a
  supported KV segment size, so vLLM Neuron turns segmented prefill on: a
  prompt longer than 1,024 tokens prefills in 1,024-token steps, and each step
  attends to the K/V that the earlier steps wrote to the paged KV cache.
  Without segmented prefill a prefill step attends only to its own tokens, so
  the factory refuses a token budget below the model length (and prefix
  caching) when segmented prefill is off, with an error that starts with
  `HyperCLOVAX on Neuron needs segmented prefill`. A token budget of at least
  `--max-model-len` (each prompt prefills in one step) is the other accepted
  setup; the integration test runs it at a model length of 2,048.
- `--no-enable-prefix-caching`: prefix caching is not tested with this model.
- `VLLM_ENGINE_READY_TIMEOUT_S=7200`: the first start compiles the prefill and
  decode graphs of the 14B model, which takes longer than vLLM's default
  600-second engine start-up wait.
- `--additional-config '{"logical_nc_config": 1}'` sets the tested LNC 1. It
  is also the default of vLLM Neuron 0.32.0.1.3.0 when
  `NEURON_LOGICAL_NC_CONFIG` is unset, but on Kubernetes the Neuron device
  plugin sets that variable, to 2 on Trn2 unless the node is configured for
  LNC 1. `logical_nc_config` wins over the variable (see
  `docs/design/vllm/additional-config.md`).
- `config.json` allows 131,072 positions, so a longer `--max-model-len` needs
  no `VLLM_ALLOW_LONG_MAX_MODEL_LEN`. Model lengths above 9,216 are untested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the folder installed as above, the offline API needs no registration
call:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="naver-hyperclovax/HyperCLOVAX-SEED-Think-14B",
    revision="9b74e35d4c7e4ffec489f4171273caca8948a2b9",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=9216,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    additional_config={"logical_nc_config": 1},
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

If you do not install the folder, copy `src/` into your application as an
importable package and register the factory before you construct
`LLM(...)` (option 1 in [contrib/README.md](../../README.md)):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/hyperclovax/src/, under whatever name you gave it.
from your_package.factory import HyperCLOVAXForCausalLM

ModelRegistry.register_model("HyperCLOVAXForCausalLM", HyperCLOVAXForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only because
the offline path starts them with the `fork` start method (vLLM's default). Do
not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` with it: a spawned child never
runs the call and resolves vLLM's own `HyperCLOVAXForCausalLM` instead. The
installed entry point has no such limit.

The checkpoint's `config.json` has an `auto_map` that names
`configuration_hyperclovax.py` and `modeling_hyperclovax.py`, two files that
the checkpoint repository does not contain. Do not pass
`trust_remote_code=True` (or `--trust-remote-code`): without it, vLLM and
transformers 5.17 use their built-in HyperCLOVAX configuration.

Prefill runs sequence-parallel, so each prefill token bucket must be larger
than the TP degree and divisible by it; the model raises an error otherwise.
The buckets of the tested setups (1,024 and 2,048 tokens) are.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`; the tiny end-to-end unit test does exactly that.

### Differences from vLLM's own implementation

vLLM 0.32.0 has its own `HyperCLOVAXForCausalLM`
(`vllm/model_executor/models/hyperclovax.py`), which the installed entry point
replaces. Against that class, this implementation differs in these ways:

- It computes in BF16 only, from an FP32 or a BF16 checkpoint, and has no
  quantization path. The factory rejects other checkpoint dtypes, an attention
  or MLP bias (vLLM's class reads `attention_bias` and `mlp_bias`), a RoPE
  type other than `default` (vLLM's class builds any RoPE that
  `rope_parameters` names), and an activation other than SiLU.
- It supports neither LoRA nor pipeline parallelism (vLLM's class declares
  both).
- It runs the native Neuron route (`VLLM_NEURON_BACKEND=neuron_native`, the
  default of vLLM Neuron 0.32.0.1.3.0) only.
- The TP size must divide the 48 query heads, the MLP intermediate size of
  14,336 and the vocabulary of 110,592, and it must divide the 8 KV heads or
  be a multiple of 8 (each KV head then repeats on TP / 8 ranks).
- It refuses prefix caching, and a token budget below the model length,
  unless segmented prefill is on (see the serve flags above).
- It does not accept `inputs_embeds`.

## Compatibility Matrix

| Instance | Neuron SDK 2.34 (vLLM Neuron 0.32.0.1.3.0) | Neuron SDK 2.33 and earlier |
|---|---|---|
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B>. The
  tests pin revision `9b74e35d4c7e4ffec489f4171273caca8948a2b9`.

The checkpoint is released under the HyperCLOVA X SEED model license
(`license: other`, `license_name: hyperclovax-seed` on the model card), not
under an open-source license. Read the `LICENSE` file of the checkpoint before
you use it.

No other `HyperCLOVAXForCausalLM` checkpoint was run. The factory rejects a
checkpoint with an attention or MLP bias, a RoPE type other than `default`, an
activation other than SiLU, or a dtype other than FP32 or BF16.

## Testing

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_hyperclovax_src`, so the tests work without the folder being
installed and after it is copied out of the repository. `test/conftest.py`
puts `test/` on `sys.path` for `_local_src.py` and the shared helper
`hyperclovax_test_utils.py` (checkpoint resolution), and shuts down the
plugin's worker pool at the end of the session. Every contrib folder has a
`test_model.py`, so run one folder per pytest invocation, or pass
`--import-mode=importlib`.

Tests that need the real checkpoint read it from `HYPERCLOVAX_CHECKPOINT_PATH`,
a local snapshot of the pinned revision (the directory or its `files/`
subdirectory):

```bash
hf download naver-hyperclovax/HyperCLOVAX-SEED-Think-14B \
    --revision 9b74e35d4c7e4ffec489f4171273caca8948a2b9 \
    --local-dir /data/HyperCLOVAX-SEED-Think-14B
export HYPERCLOVAX_CHECKPOINT_PATH=/data/HyperCLOVAX-SEED-Think-14B
```

The integration test serves the model with the offline `LLM(...)` API on one
node at TP 8 and LNC 1, and validates its raw per-token logits for 16
generated tokens against a HuggingFace reference (an FP32 baseline plus a
BF16 pass teacher-forced along the FP32 greedy sequence). It has three cases:

| Case | Prompts | Model length | Token budget of one step | Prefill |
|---|---|---|---|---|
| `test_model_accuracy[1-2048]` | the 2 prompts of `PROMPTS` | 2,048 | 2,048 | one step (flash attention) |
| `test_model_accuracy[4-2048]` | the same, each in 4 batch rows | 2,048 | 2,048 | one step (flash attention) |
| `test_model_accuracy[4-9216]` | 2 prompts of 8,000 to 8,192 tokens built in the test, each in 4 batch rows | 9,216 | 1,024 | segmented, 8 steps per prompt |

Each case asserts `result.passed` of `multi_prompt_logit_validation` (every
prompt within `TOL_MAP` against the BF16 reference, or an aggregate check: the
sigma ratio at most 1.0 or the Bhattacharyya check) and then the per-prompt
FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt. Without
`HYPERCLOVAX_CHECKPOINT_PATH` the test downloads the pinned revision (about
59 GB). The HF reference runs on the host CPU, first in FP32 and then in
BF16; the FP32 weights alone take about 59 GB of host memory.

```bash
pytest contrib/models/hyperclovax/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax/test/unit/ -v --timeout=1800
```

The folder has 58 unit tests. Without `HYPERCLOVAX_CHECKPOINT_PATH`, one of
them skips.

- `test_factory.py` (no checkpoint, 46 tests): the registration contract (the
  factory that `src/` exports passes vLLM's model-protocol checks, and the
  `pyproject.toml` entry point registers it), the config validation and parse,
  the checkpoint mappings, the scheduling check (a token budget below the
  model length or prefix caching without segmented prefill, and a segmented
  prefill bucket that is not a multiple of 128, are refused), the O projection
  of `src/o_proj.py` (its FP32-input torch fallback, and the NKI kernel in the
  CPU simulator on the same input), the TP split of the Q and KV heads, the KV
  cache writes of both prefill paths with -1 padding slots, and the uint32 KV
  cache write slots of the decode path.
- `test_checkpoint.py` (4 tests): the config, the 421 weight-index keys and the
  dtype and shape of every tensor of the released checkpoint. Without
  `HYPERCLOVAX_CHECKPOINT_PATH` it downloads only `config.json` and
  `model.safetensors.index.json` and reads the safetensors headers from the
  hub; the one case that reads tensor values skips.
- `test_tiny_hyperclovax_e2e.py` (no checkpoint, no hardware, 8 tests): writes
  a 1-layer random-weight checkpoint in FP32 and in BF16, with MuP multipliers
  other than 1 and distinct post-norm weights, and runs the full vLLM pipeline
  on CPU (NKI kernels in the simulator) at TP 2 and TP 1, plus a 600-token
  prompt at TP 2 with a 512-token step budget (segmented prefill, two steps).
  Each run compares the logits of the first generated token with the
  HuggingFace model in FP32; the segmented run also checks that its logits are
  much closer to that reference than a pass over the second step's tokens
  alone. One more case checks that a 384-token step budget at a model length
  of 1,024 (segmented prefill off) stops at model load. Each case runs in its
  own spawned process. The TP 2 cases start vLLM's multiprocess executor,
  whose message queues need about 240 MiB of `/dev/shm`; in a container, run
  with `--shm-size=1g` (Docker's default is 64 MiB) or `--ipc=host`.

### Optional: module tests

This folder ships no module tests. The tiny end-to-end unit test runs the
decoder on CPU, and the integration test runs the assembled model on Neuron.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

### Exceptions

- TP sizes other than 8 on Neuron (TP 1 and TP 2 ran on CPU only), more than
  one node, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0 are not
  tested.
- The logit test validates contexts of up to 8,207 tokens (prompts of at
  most 8,192 tokens, then 16 generated tokens). Model lengths above 9,216
  tokens (the checkpoint allows 131,072) are not tested.
- Prefix caching, the FP8 KV cache, quantization, LoRA, speculative decoding,
  non-greedy on-device sampling and dataset evaluation are not tested.
- Other HyperCLOVAX checkpoints are not tested.
