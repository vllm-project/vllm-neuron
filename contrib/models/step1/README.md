# Contrib Model: Step1 (Step-Audio-EditX LLM, Text)

[stepfun-ai/Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX)
is an audio editing and text-to-speech model built around a 3B-parameter
language model, `Step1ForCausalLM` (`model_type: step1`): 32 layers, hidden
size 3072, grouped-query attention with 48 Q heads and 4 KV heads, a
square-root ALiBi position bias instead of RoPE, RMSNorm, a SwiGLU MLP of size
8192 and an untied LM head over a 74,752-id vocabulary of text and audio
tokens.

This folder serves that language model with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16. It takes token IDs (text, or the audio token
IDs of the Step-Audio-EditX tokenizer) and generates token IDs. The audio
tokenizer and the audio decoder of Step-Audio-EditX are not part of this
folder, and the tests use text prompts only. The plugin's attention kernels
pass no bias, so the folder adds the bias path of the NKI `attention_cte`
kernel (`src/attention_bias_kernel.py`). See [src/README.md](src/README.md)
for the architecture, the attention path and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The model card states that the code of the Step-Audio-EditX repository is
licensed under Apache 2.0. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step1
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Step1ForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `Step1ForCausalLM`; while this folder is
installed, the registration replaces vLLM's class with this implementation.
`pip uninstall vllm-neuron-contrib-step1` removes the registration.

Differences from vLLM's `Step1ForCausalLM` (both use the same square-root
ALiBi slopes): this implementation runs tensor parallelism only (vLLM's class
also supports pipeline parallelism and EAGLE drafts), takes `input_ids` only
(no `inputs_embeds`), and rejects quantized checkpoints, projection biases
(`attention_bias`, `mlp_bias`), tied embeddings, non-BF16 checkpoints,
prefix caching and any prefill that spans more than one step.

### Serve with the OpenAI-compatible server

This is the serve command that the serve smoke of the validation report runs:

```bash
vllm serve stepfun-ai/Step-Audio-EditX \
    --revision 5fe2f8a05c2353301ad47d3c1747b262115da138 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1}'
```

- `--trust-remote-code`: the Step1 config class is remote code of the
  checkpoint (`configuration_step1.py`); transformers has no `step1` model
  type.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: 8 logical
  NeuronCores at LNC 1, of the 128 logical NeuronCores that a
  `trn2.48xlarge` has at LNC 1. Each rank holds 6 Q heads and 1 KV head (each
  KV head is on 2 ranks). LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0;
  the explicit value keeps it when the environment presets
  `NEURON_LOGICAL_NC_CONFIG` to another degree. The model has about 7.1 GB of
  BF16 weights, about 0.9 GB per rank at TP 8.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: every prompt
  prefills in one step. Step1 has no segmented prefill (the plugin's
  segmented attention kernel has no bias input), so `src/factory.py` rejects
  a smaller value.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill, and
  the plugin refuses to start with prefix caching on when segmented prefill
  is off.
- `--no-async-scheduling`: the integration test runs with synchronous
  scheduling (logit validation needs it), and the serve smoke runs the same
  way. Asynchronous scheduling is not tested.

The plugin's weight loader reads the `.safetensors` files of a Hub id from
the default branch; `--revision` pins the config, the remote code and the
tokenizer. The pinned revision was the head of the default branch when this
README was written. To pin the weights as well, download the revision and
serve the local directory:

```bash
hf download stepfun-ai/Step-Audio-EditX \
    --revision 5fe2f8a05c2353301ad47d3c1747b262115da138 \
    --include "*.json" "*.py" "*.safetensors" "tokenizer.model" \
    --local-dir /data/step-audio-editx
```

The repository also holds the audio decoder (`CosyVoice-300M-25Hz/`), which
this folder does not use.

`config.json` sets `max_seq_len` to 32,768, so vLLM accepts a
`--max-model-len` up to 32,768 without `VLLM_ALLOW_LONG_MAX_MODEL_LEN`. Only a
2,048-token model length was tested: longer lengths are untested. The prefill
bias is a dense `[heads, T, T]` tensor per rank, so its size grows with the
square of the prefill bucket.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/Step-Audio-EditX",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/step1`, the entry point registers the
# architecture in this process and in the engine and worker processes.
llm = LLM(
    model="stepfun-ai/Step-Audio-EditX",
    revision="5fe2f8a05c2353301ad47d3c1747b262115da138",
    trust_remote_code=True,
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={"logical_nc_config": 1},
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

The integration test uses these engine arguments, plus its compile buckets and
the logit-validation settings.

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/step1/src/, under whatever name you gave it.
from your_package.factory import Step1ForCausalLM

ModelRegistry.register_model("Step1ForCausalLM", Step1ForCausalLM)
```

That registration reaches the engine-core and worker processes only because
they are `fork`ed from your process (the default). Because vLLM ships its own
`Step1ForCausalLM`, a process that misses it does not report an unknown
architecture: it resolves vLLM's class, which has no `from_configs`, so the
Neuron model runner fails. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and for
`vllm serve`, use the install above.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version. The code in this folder targets vLLM Neuron 0.32.0.1.3.0
only. Everything outside the tested cell is untested, not known-broken.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 8, LNC 1: device results pending | Not tested |

| Feature | Status |
|---|---|
| BF16 compute (BF16 checkpoint) | The tested configuration |
| Tensor parallelism | TP 8 is the tested configuration. TP 1, 2 and 4 run in the CPU unit tests only (tiny model). TP 16 is accepted and not tested |
| Max model length | 2,048 tested. Longer lengths up to 32,768 are accepted and not tested |
| Batch size | 1 and 4 tested |
| Text prompts | Tested. Audio token prompts are accepted and not tested |
| Prefix caching, chunked and segmented prefill | Rejected: disable prefix caching and keep `--max-num-batched-tokens` at `--max-model-len` as above |
| Speculative decoding, quantized checkpoints, FP8 KV cache | Not supported or not tested |

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/Step-Audio-EditX> at revision
  `5fe2f8a05c2353301ad47d3c1747b262115da138`, the checkpoint and revision
  that the tests pin.

Other checkpoints of the `step1` model type were not run. The factory rejects
configurations that the implementation does not handle: a
`quantization_config`, `attention_bias` or `mlp_bias` set to true,
`tie_word_embeddings` set to true, a checkpoint dtype other than BF16, a
hidden size that does not divide by the head count, and a head count that
does not divide by `num_attention_groups`. The model rejects a TP degree that
does not shard the heads, the KV heads, the MLP and the vocabulary (for
Step-Audio-EditX: 1, 2, 4, 8 and 16 are valid).

## Testing

The tests read the checkpoint from `STEP1_CHECKPOINT_PATH` (a local directory
of the pinned revision, see the download command above). Without it they
download the pinned revision from the Hugging Face Hub. The tests reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_step1_src`, so they need neither the
install nor the repository root on `sys.path`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node (8
logical NeuronCores) with the offline `LLM(...)` API. It validates the raw
logits of 16 greedy tokens for each of three prompts against a Hugging Face
reference (an FP32 baseline, and a BF16 pass teacher-forced along the FP32
sequence) with `multi_prompt_logit_validation`, at batch 1 and batch 4 with a
2,048-token model length:

```bash
STEP1_CHECKPOINT_PATH=/data/step-audio-editx \
    pytest contrib/models/step1/test/integration/test_model.py \
    -v -s --timeout=10800
```

`--timeout` comes from the `pytest-timeout` plugin (`pip install
pytest-timeout`); drop it if the plugin is not installed.

- The prompts are two short prompts (`"The color of the sky is"` and
  `"A short summary of the history of the printing press:"`, 7 and 12
  tokens) and one long prompt of 2,002 tokens, built in the test from fixed
  word lists (the test asserts 1,952 to 2,016 tokens). Step1 has no RoPE: its
  position signal is the ALiBi bias of the query-key distance, which the
  short prompts reach only up to a distance of 26. With its 16 generated
  tokens, the long prompt exercises every distance up to 2,015, in all 16
  query tiles of the 2,048-token prefill bucket and in the decode steps.
- The test asserts `result.passed`. `result.passed` is true when every
  prompt passes the two-way check against `TOL_MAP`, or when the aggregate
  sigma ratio is at most 1.0, or when the aggregate Bhattacharyya check
  passes.
- The tolerance map is the template's BF16 dense map: argmax divergence bound
  `1e-5`, top-K logit bounds 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09
  (all).
- The reference is the remote code of the checkpoint (`modeling_step1.py`)
  on the CPU, loaded with `trust_remote_code=True` and eager attention: the
  remote classes do not declare SDPA support, so transformers rejects
  `attn_implementation="sdpa"`. Their attention module computes the ALiBi
  bias and calls SDPA itself either way.
- The test decodes with `ignore_eos=True`, so every prompt gets all 16
  tokens, as the reference does. Otherwise vLLM would stop at `</s>` (id 2)
  or at `<|EOT|>` (id 3, the `eos_token_id` of `config.json`).

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (12 tests): the registration contract (the architecture of
  the pinned `config.json`, the exported factory, vLLM's text-generation
  model protocol, the entry point in `pyproject.toml` and `src/plugin.py`,
  and the replacement of vLLM's own class), the config parse of the pinned
  `config.json`, the configurations that the factory rejects (7 cases, plus
  segmented prefill), the split-prefill engine check, and the valid TP
  degrees.
- `test_alibi.py` (8 tests): the ALiBi slopes of 48, 12 and 8 heads against
  the formula of the checkpoint's `modeling_step1.py`, the prefill bias of
  one, two packed and one bucket-padded sequence, and the decode bias for
  the head split of TP 1, 8 and 16.
- `test_attention_bias_kernel.py` (20 tests): the PyTorch path of
  `flash_attention_with_bias` against SDPA in the prefill and decode layouts
  (FP32 and BF16), the unscaled bias against the plugin's causal
  `NF.flash_attention`, the kernel eligibility rules, and the query group
  packing and the LNC grid of the kernel path with a stand-in kernel.
- `test_tiny_model.py` (8 tests): on a tiny random checkpoint in the
  published layout (12 heads on 2 KV heads, 2 layers), the full
  `load_weights` path at TP 1, 2 and 4 against the checkpoint tensors and the
  KV cache spec; two prompts (300 and 200 tokens) prefilled one per step and
  4 batched decode steps against an independent transcription of the HF
  forward pass (FP32 and BF16, three-way, prefill and decode rows checked
  separately) at TP 1, 2 and 4; and pad slots (-1) in a padded prefill and a
  padded decode batch, which must leave the logits and the KV cache of the
  live sequences unchanged.

`test_config.py` reads `config.json` from `STEP1_CHECKPOINT_PATH`, or
downloads that one file at the pinned revision. The other unit tests need no
checkpoint and run no remote code.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step1/test/unit/ -v
```

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the ALiBi bias, the
attention path and the full model with references on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Device results pending. The CPU unit tests below ran on 2026-12-02 in the
image of the environment table, without Neuron devices.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | `trn2.48xlarge`, 1 node | 1 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0 | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `stepfun-ai/Step-Audio-EditX` at revision
`5fe2f8a05c2353301ad47d3c1747b262115da138`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, the image above without Neuron devices | 48 passed, 0 failed |
| Integration logit test, `test_model_accuracy[1-2048]` | batch 1, max model length 2,048, TP 8, LNC 1 | Device results pending |
| Integration logit test, `test_model_accuracy[4-2048]` | batch 4, max model length 2,048, TP 8, LNC 1 | Device results pending |
| `vllm serve` smoke | the serve command under Usage, three short `/v1/completions` requests | Device results pending |
| `vllm serve` long-prompt smoke | the serve command under Usage, one prompt of at most 1,856 tokens with `max_tokens` 128 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Exceptions

- Device results are pending for every device row above.
- Tensor parallel degrees other than 8 on device, and Trn3.
- LNC 2.
- vLLM Neuron versions other than 0.32.0.1.3.0.
- Model lengths above 2,048.
- Checkpoints other than `stepfun-ai/Step-Audio-EditX`.
- Audio token prompts, and the audio tokenizer and audio decoder of
  Step-Audio-EditX (not in this folder).
- Quantized checkpoints and the FP8 KV cache (not implemented).
- Prefix caching, chunked and segmented prefill (rejected).
- Asynchronous scheduling.
- LoRA, pipeline parallelism, speculative decoding (the rejection-sampler
  branch is not exercised), and non-greedy on-device sampling.
- Dataset evaluations and performance figures: none are stated.
