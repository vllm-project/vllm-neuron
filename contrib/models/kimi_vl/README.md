# Contrib Model: Kimi-VL-A3B-Thinking-2506 (Text)

[Kimi-VL-A3B-Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506)
is a vision-language model: a MoonViT vision encoder and a projector in front
of a DeepSeek-V3 style mixture-of-experts text decoder. This folder serves the
**text decoder only**: 27 layers, hidden size 2,048, multi-head latent
attention (MLA) with 16 heads, a direct `q_proj` (`q_lora_rank` null), a
512-wide compressed KV latent and a 64-wide rotary key part, a dense MLP of
size 11,264 in layer 0, and in layers 1 to 26 a mixture of experts with 64
routed experts of size 1,408 (6 per token, sigmoid router with a correction
bias, `noaux_tc`, one group) plus 2 shared experts, default RoPE (theta
800,000), and a 163,840-entry vocabulary with an untied LM head. The vision
encoder and the projector are not implemented, so the model takes text
prompts only.

This folder serves the text decoder with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism and expert parallelism
over the tensor-parallel group. See [src/README.md](src/README.md) for the
architecture, the kernels and the feature status.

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
pip install -e contrib/models/kimi_vl
```

The install adds a `vllm.general_plugins` entry point that registers
`KimiVLForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process (front end, engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find it with no other setup.

vLLM ships its own `KimiVLForConditionalGeneration`, which takes text, image
and video input. The install replaces vLLM's class for that architecture while
the folder is installed, and `pip uninstall vllm-neuron-contrib-kimi-vl`
removes the replacement. The differences against vLLM's class:

- Text only. This folder has no vision encoder and no projector, and its class
  does not declare multimodal support to vLLM, so vLLM serves the checkpoint
  as a text model. Image and video input are not supported, and the vision
  tower and projector weights stay unused.
- The checkpoint name `KimiVLForConditionalGeneration` routes to this
  implementation for every checkpoint with that architecture. The factory
  refuses the configurations it does not support (see Example Checkpoints).

vLLM reads the `kimi_vl` config with its own config class. The checkpoint's
tokenizer is remote code (`tokenization_moonshot.py`, which the `auto_map` of
`tokenizer_config.json` names), so the commands below pass
`--trust-remote-code` (`trust_remote_code=True`).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 at LNC 1 on one `trn2.48xlarge` (16 of
its 128 logical NeuronCores), a 2048-token model length, prefill in steps of
1024 tokens, up to 4 sequences.

```bash
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve moonshotai/Kimi-VL-A3B-Thinking-2506 \
    --host 127.0.0.1 \
    --port 8000 \
    --revision aa1730989e7558695b44ee493623e03bd325a994 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [1024], "kv_segment_size_buckets": [1024], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the checkpoint. vLLM reads the config and the tokenizer at
  that revision, and `load_weights` in `src/model.py` downloads and loads the
  safetensors files of the same revision.
- `--trust-remote-code` is for the tokenizer (see above).
- `"logical_nc_config": 1` sets the LNC degree of the server to 1, the vLLM
  Neuron 0.32 default, whatever `NEURON_LOGICAL_NC_CONFIG` the environment
  holds. At LNC 1 a rank has 12 GiB of HBM; at TP 16 the text decoder weights
  take about 2.1 GB of it. Each rank keeps the full 576-wide latent KV row of
  every token (about 31 KB per token over the 27 layers).
- `--tensor-parallel-size 16` gives each rank 1 of the 16 attention heads and
  4 of the 64 routed experts of each MoE layer (expert parallelism over the
  TP group).
- `--max-model-len 2048` is the tested model length (the checkpoint's
  `max_position_embeddings` is 131,072). The logit test checks short prompts
  only; longer prompts are untested for accuracy (see Exceptions).
- `--max-num-batched-tokens 1024` with `"kv_segment_size_buckets": [1024]`
  prefills a prompt in steps of up to 1024 tokens with segmented prefill: each
  prefill step reads the latent rows of the prompt's earlier steps from the
  paged KV cache. The factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` when segmented prefill is off, because full prefill does
  not attend to the tokens of the earlier prefill steps.
- `--no-enable-prefix-caching`: prefix caching is untested.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (1024 tokens; shorter prompts are padded to it) and one decode graph
  (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
  Sampled decoding (temperature above 0) is not validated.
- The commands in this README set `VLLM_ENGINE_READY_TIMEOUT_S=7200`,
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200` and
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` (the defaults are 600, 300 and
  600 seconds) to give the first compile of the graphs time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "moonshotai/Kimi-VL-A3B-Thinking-2506",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/kimi_vl), the
# plugin entry point registers KimiVLForConditionalGeneration in every vLLM
# process.
llm = LLM(
    model="moonshotai/Kimi-VL-A3B-Thinking-2506",
    revision="aa1730989e7558695b44ee493623e03bd325a994",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [1024],
            "kv_segment_size_buckets": [1024],
            "num_seqs_buckets": [4],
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
`ModelRegistry.register_model("KimiVLForConditionalGeneration", KimiVLForConditionalGeneration)`
(option 1 in [contrib/README.md](../../README.md)). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 16, LNC 1) | Not tested |

The software is the 0.32.0.1.3.0 Neuron Deep Learning Container named under
Usage, as shipped: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, transformers 5.17.0,
torch 2.13.0, Python 3.14. The code in this folder has run on 0.32.0.1.3.0
only. Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506> at revision
  `aa1730989e7558695b44ee493623e03bd325a994`, the revision the tests pin (MIT
  license). Text prompts only.

The checkpoint's `config.json` has an `auto_map` to remote modeling code. This
folder does not use it: vLLM builds its own `KimiVLConfig`, and the HF
reference of the integration test is the `DeepseekV3ForCausalLM` class of
transformers (the `model_type` of the checkpoint's `text_config` is
`deepseek_v3`) with the `language_model.*` weights of the checkpoint. The
remote modeling code does not import with transformers 5.17.0, which has no
`is_torch_fx_available`.

No other checkpoint was run. Other Kimi-VL checkpoints with the same text
decoder layout are untested. The factory refuses a checkpoint with a
`q_lora_rank` (a low-rank query projection), a RoPE type other than `default`
(for example YaRN), `n_group` or `topk_group` other than 1, a router other
than `noaux_tc` with `sigmoid` scores, an activation other than `silu`,
`attention_bias=True`, a dtype other than bfloat16, or a
`quantization_config`. It also refuses an FP8 KV cache (`--kv-cache-dtype`)
and a `--max-num-batched-tokens` below `--max-model-len` without segmented
prefill. The model refuses a tensor-parallel degree that does not divide the
16 heads, the 64 routed experts, the MLP sizes and the vocabulary.

## Testing

The device tests read the checkpoint from `KIMI_VL_CHECKPOINT_PATH` (a local
directory). Without it, they download the config, tokenizer and safetensors
files of the pinned revision from the HuggingFace Hub (about 33 GB). The CPU
unit tests need no checkpoint and no download.

### Integration test

Serves the model through vLLM on Neuron at TP 16 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, with
prefill in steps of 1024 tokens and segmented prefill. The two prompts are
single sentences of 27 and 24 tokens, defined in the test ("The Amazon
rainforest is the largest tropical rainforest in the world, ..." and "The
human genome contains approximately three billion base pairs of DNA, ...").
The comment above `PROMPTS` in the test says why it does not use the sky and
printing press prompts of the olmo2 and phi3 folders. Each prompt fits in one
prefill step, and
the raw logits of 16 decoded tokens per prompt are validated against a
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF, Neuron) with the template's BF16 tolerance map (K5 0.03, K50 0.05,
K1000 0.08, All 0.09, atol 1e-5). Batch 4 runs four copies of each prompt. The
test asserts `result.passed`: every prompt passes the two-way check (no
argmax divergence beyond 1 BF16 ULP, every top-K error within the map), or an
aggregate three-way check passes (`agg_sigma_ratio` at most 1.0, or
`agg_bc`). The test prints the prompt lengths in tokens. The HF references run
on the host CPU first.

The tokenizer reports 163,842 ids (163,584 base tokens and 258 reserved
special tokens), and the model scores 163,840. The test therefore packs the
vLLM logprobs into rows of the model's 163,840 ids (`_full_vocab_generate_fn`),
the width of the HF reference rows. The tolerance map does not change.

The logits are checked only at the positions of the two short prompts and
their 16 decoded tokens. Longer prompts, up to the 2,048-token model length,
are untested for accuracy. The decoder uses RoPE with full causal attention
(no sliding window, no ALiBi, no chunked attention), so the test has no
long-prompt case.

```bash
KIMI_VL_CHECKPOINT_PATH=/data/Kimi-VL-A3B-Thinking-2506 \
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/kimi_vl/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself (it does not need the `pip install`),
and the registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kimi_vl/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 (the DLC named under Usage, CPU mode): 35 passed,
0 failed.

- `test_registration.py` (28 tests): the `pyproject.toml` entry point and the
  `ModelRegistry` entry that `register()` makes, the absence of multimodal
  support in the class, the config parse of the pinned `config.json` (through
  vLLM's `KimiVLConfig`, the JSON file and a dict), the factory checks (the
  pinned config passes, 9 unsupported settings are refused), the engine checks
  (6 configurations of the prefill step budget, segmented prefill and the KV
  cache dtype), the revision of the weight files (`snapshot_download` replaced
  by a stub), and the HF reference config.
- `test_loading.py` (2 tests): the checkpoint mappings of the pinned-size
  model, built on the meta device on 16 CPU ranks (TP 16), against the text
  decoder tensors of the pinned revision (names, shapes and dtypes, from the
  safetensors headers), and `load_weights` on a tiny checkpoint at TP 4, every
  shard against the HF layout.
- `test_components.py` (2 tests): on a tiny checkpoint with the router of
  Kimi-VL (6 of 64 experts) at TP 4, the router against the HF router (the
  same experts and weights for 512 tokens), and the MoE block against the HF
  MoE block (three-way).
- `test_tiny_model.py` (2 tests): a tiny random-weight checkpoint with the
  Kimi-VL text structure (3 layers, hidden size 128, 4 MLA heads) at TP 4 on
  CPU. Each rank builds the model on the meta device and runs `load_weights`,
  as the model runner does. A 250-token prompt, padded to 256 tokens with
  padding slots (-1), and 16 decode steps give logits that pass the three-way
  check against FP32 and BF16 HF references, and the padding slots leave the
  unused last cache block untouched. The second test prefills the same prompt
  in two segmented-prefill steps of 128 tokens, then decodes.
- `test_tiny_e2e.py` (1 test): a tiny checkpoint in the Kimi-VL `config.json`
  layout (with a `vision_config`) through the vLLM offline pipeline
  (`LLM(...)`, TP 4, CPU mode, `enforce_eager=True`): two prompts of 700 and
  200 tokens decoded together (batch 2) in a 1024-token model length, with
  512-token prefill steps and segmented prefill, greedy on-device sampling and
  raw full-vocabulary logits. The logits of the 8 decoded tokens of each
  prompt pass the three-way check against FP32 and BF16 HF references.

Every token of the tiny checkpoint of `test_tiny_model.py` and
`test_tiny_e2e.py` uses all 8 of its routed experts. With random router
weights, a BF16 rounding difference changes the top-k choice of a token when
two experts score almost the same, and the logits of that token then differ
far more than BF16 rounding, in the HF BF16 reference as well. The top-k
choice is checked in `test_components.py` instead, where both routers get the
same input.

### Optional: module tests

This folder has no module tests. The unit tests above run the components on
CPU ranks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_kimi_vl_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/kimi_vl_test_utils.py` holds the shared helpers
(the pinned checkpoint, the HF reference loader, the tiny checkpoints and the
CPU harnesses). `test/conftest.py` shuts down the plugin's `MPExecutor` worker
pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode
derives the module name from the file name, so a second folder's files clash
with the first folder's.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

### Exceptions

- Image and video input: the vision encoder and the projector are not
  implemented.
- Tensor-parallel degrees other than 16, LNC 2, and more than one node.
- Trn3, and every vLLM Neuron version other than 0.32.0.1.3.0.
- Full prefill (the path with segmented prefill off) on device: the device
  configuration turns segmented prefill on. Only the CPU unit tests run full
  prefill.
- Prefix caching: off in every tested configuration.
- Accuracy of prompts longer than the two single-sentence prompts of the
  integration test: positions past those prompts and their 16 decoded tokens
  are untested, up to the 2,048-token model length. The long-prompt serve
  smoke (one prompt of at most 1,472 tokens, 512 generated tokens) checks only
  that the server returns every token, not the logits.
- Model lengths above 2,048 (the checkpoint's `max_position_embeddings` is
  131,072).
- Sampled (non-greedy) on-device sampling.
- Quantization and the FP8 KV cache (not implemented).
- LoRA, speculative decoding, data parallelism and prompt embeddings (not
  implemented).
- Checkpoints other than `moonshotai/Kimi-VL-A3B-Thinking-2506` at the pinned
  revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
