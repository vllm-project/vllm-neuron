# Skywork-R1V (Skywork-R1V-38B)

This folder serves Skywork-R1V with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `Skywork/Skywork-R1V-38B`, an image and text reasoning
model, in BF16. The model is an InternViT-style vision encoder (45 layers,
hidden size 3200, 25 heads), a pixel shuffle with the `mlp1` projector, and a
Qwen2 text decoder (64 layers, hidden size 5120, 40 Q heads, 8 KV heads,
head_dim 128, a bias on Q, K and V, a 152064-id vocabulary with an untied LM
head). A request takes text, or text with an image, and gives text out.
`src/README.md` describes the architecture, the image path and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/skywork_r1v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `SkyworkR1VChatModel`, the architecture in the checkpoint's
`config.json`, and the `skywork_r1v` tokenizer mode (`src/tokenizer.py`) in
every vLLM process: the front end, the engine core and each Neuron worker.
`vllm serve` and `LLM(...)` then find the architecture and the mode with no
other setup. `pip uninstall vllm-neuron-contrib-skywork-r1v` removes the
registrations.

vLLM has its own class for `SkyworkR1VChatModel`. This registration replaces
it while the package is installed. The factory keeps vLLM's multimodal
processor of that class (the InternVL-family tiling and the expansion of the
`<image>` placeholder) and declares vLLM's multimodal interface, so the front
end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one 448 x 448 tile in each 1024-patch attention
  block, and writes the image tokens into an on-device encoder cache. The
  factory refuses an engine in which an image can have more tiles than the
  largest encoder bucket, so the tested setup sets `max_dynamic_patch` 1 (one
  tile for each image; the checkpoint default is up to 6 tiles plus a
  thumbnail tile).
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. The disaggregated encoder
  roles (`mm_encoder_only`, `mm_language_model_only`), LoRA and pipeline
  parallelism are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 2 on one `trn2.48xlarge`. At LNC 2 the instance has 64
logical NeuronCores, and TP 8 uses 8 of them (16 physical NeuronCores). The
text decoder's 40 Q heads and 8 KV heads give each rank 5 Q heads and 1 KV
head; the vision encoder runs at encoder TP 8, where its 25 heads pad to 32 (4
head slots per rank). vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where a rank
has 12 GiB of HBM. The BF16 weights are about 77 GB, about 9.7 GB per rank at
TP 8, which leaves little room for the KV cache and the encoder cache at
LNC 1, so this configuration sets LNC 2 (24 GiB of HBM per rank) with the
top-level `"logical_nc_config": 2` key of `--additional-config`. Setting
`NEURON_LOGICAL_NC_CONFIG=2` in the environment has the same effect.

### Serve with the OpenAI-compatible server

The first start compiles the 64-layer text graphs and the 45-layer encoder
graph, which takes longer than the default timeouts of vLLM and of the Neuron
compiler. The integration test raises them to these values unless they are
set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Skywork/Skywork-R1V-38B \
    --revision 363f7c8e12c537b1ef468193597f9e58f998eab9 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --tokenizer-mode skywork_r1v \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_dynamic_patch": 1}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 8, "num_encoder_input_buckets": [1024], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code`: the checkpoint's config class (`model_type`
  `skywork_chat`) is remote code in the checkpoint. vLLM needs it to read
  `config.json`. The model code of this folder does not use the remote model
  code.
- `--tokenizer-mode skywork_r1v`: the tokenizer of the checkpoint is the
  byte-level BPE of its `tokenizer.json`, with the image tokens of
  `added_tokens.json` after its ids, but its `tokenizer_config.json` names
  `LlamaTokenizerFast`. transformers 5.17.0 of the 0.32.0.1.3.0 image loads
  that class with a Metaspace pre-tokenizer and decoder in place of the
  byte-level ones, with other ids for the added tokens and without the BOS
  token that `tokenizer_config.json` asks for. With vLLM's default tokenizer
  mode a prompt loses the spaces between its words, `<img>`, `</img>` and
  `<IMG_CONTEXT>` get the ids 151643 to 151645 (the ids of
  `<｜end▁of▁sentence｜>`, `<｜User｜>` and `<｜Assistant｜>` in
  `tokenizer.json`) in place of 151665 to 151667, and the returned text keeps
  the symbols `Ġ` (space) and `Ċ` (newline). The `skywork_r1v` mode
  (`src/tokenizer.py`, registered by the install) loads `tokenizer.json` as it
  is, appends the tokens of `added_tokens.json` after its ids and prepends
  BOS. For the prompt `The color of the sky is` it gives the ids
  `[151646, 785, 1894, 315, 279, 12884, 374]` (BOS, `The`, `Ġcolor`, `Ġof`,
  `Ġthe`, `Ġsky`, `Ġis`).
- `encoder_neuron_config` compiles the vision encoder for one 1024-patch
  attention block (one tile) at encoder TP 8. Without `"tp_size": 8` the
  encoder runs at TP 1 and every rank holds the whole vision tower (about
  11 GB).
- `--mm-processor-kwargs '{"max_dynamic_patch": 1}'` makes each image one
  448 x 448 tile (256 image tokens), the tested setting, which fits the
  1024-patch bucket. `--limit-mm-per-prompt '{"image": 1}'` is the tested
  setting: one image per prompt.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not attend to the earlier ones.
- `"logical_nc_config": 2` sets LNC 2 (see above).
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device sampling
  greedy, the tested setting. Non-greedy sampling is untested.
- `--no-enable-prefix-caching` and `--no-async-scheduling` are the settings of
  the integration test.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the Hub's
  default branch (it downloads them without a revision). To serve the weights
  of the pinned revision, download that revision and pass its local directory
  as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Skywork/Skywork-R1V-38B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Skywork/Skywork-R1V-38B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 512,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="Skywork/Skywork-R1V-38B",
    revision="363f7c8e12c537b1ef468193597f9e58f998eab9",
    trust_remote_code=True,
    tokenizer_mode="skywork_r1v",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"max_dynamic_patch": 1},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "tp_size": 8,
            "num_encoder_input_buckets": [1024],
            "encoder_attention_block_size": 1024,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# vLLM expands the <image> placeholder to the image's tokens.
image = Image.open("picture.png").convert("RGB")
outputs = llm.generate(
    [
        "The capital of France is",
        {"prompt": "<image>\nThe picture shows", "multi_modal_data": {"image": image}},
    ],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory and the tokenizer mode before you construct `LLM(...)`:
`ModelRegistry.register_model("SkyworkR1VChatModel", SkyworkR1VChatModel)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a custom
model with vLLM?") and `register_tokenizer_mode("<package>.tokenizer")` of
`plugin.py`, with the name of your package. These registrations reach vLLM's
engine-core and worker processes only through the default `fork` start
method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 8, LNC 2)                | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken. The Trn2 cell is the
setup of the Validation report.

## Example Checkpoints

- <https://huggingface.co/Skywork/Skywork-R1V-38B/tree/363f7c8e12c537b1ef468193597f9e58f998eab9>
  — the checkpoint that the tests use, at revision
  `363f7c8e12c537b1ef468193597f9e58f998eab9`, which the tests pin (BF16, 16
  safetensors files, about 77 GB). The model card's license is `mit`.

Other `SkyworkR1VChatModel` checkpoints are untested. The config and the
factory refuse a text activation other than SiLU, a sliding window, a RoPE
type other than `default`, a vision activation other than GELU or a norm other
than RMSNorm, a vision QKV bias, a tile size other than 448 x 448 with 14 x 14
patches, a `select_layer` other than -1, a `ps_version` other than `v2`, a
quantization other than BF16, a quantized checkpoint, a missing
`encoder_neuron_config`, the disaggregated encoder roles, an encoder attention
block other than 1024 or a bucket that is not a multiple of 1024, an image
that can have more tiles than the largest bucket, a KV cache dtype other than
BF16, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 2 on one `trn2.48xlarge` and validates its logits against a CPU
reference, at a 2048-token model length, batch 1 and batch 4 (each prompt in
4 sequences): the two text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
prompt, `"<image>\nThe picture shows"` with a 448 x 448 picture that the test
draws in code (one tile, 256 image tokens). Each prompt generates 16 greedy
tokens, and each prompt prefills in one step. The reference is the
transformers `Qwen2ForCausalLM` with the checkpoint's `language_model.*`
weights, with the image tokens of a plain torch transcription of the
checkpoint's vision encoder and `mlp1` (`test/skywork_r1v_reference.py`), in
FP32 and in BF16. The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5): every prompt passes
its two-way check against the tolerance map, or the aggregate sigma ratio is
at most 1.0, or the aggregate Bhattacharyya check passes. It also checks that
vLLM expands the image placeholder to the reference prompt ids. It reads the
checkpoint from `SKYWORK_R1V_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and downloads the pinned revision (about 77 GB)
otherwise. It registers the architecture and the `skywork_r1v` tokenizer mode
in its own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is
unset or `fork`.

The reference tokenizes the prompts with `load_tokenizer` of
`src/tokenizer.py` (the byte-level `tokenizer.json`, the image tokens of
`added_tokens.json` after its ids, and BOS), and the engine runs the
`skywork_r1v` tokenizer mode of the serve command. Before the reference runs,
the test asserts that each text prompt is BOS followed by the ids that
`tokenizer.json` alone gives (7 and 12 ids) and decodes back to the prompt,
that BOS has its id of `tokenizer.json` (151646), that `<img>`, `</img>` and
`<IMG_CONTEXT>` have the ids after the ids of `tokenizer.json` in the order
of `added_tokens.json` (151665, 151666 and 151667), and that the image prompt
starts with BOS and decodes back to its text. After the engine starts, it
asserts that the engine's tokenizer gives the same ids for the text prompts
and for BOS and the image tokens.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image to size its encoder
budget. So the test process runs torch on one thread with `OMP_NUM_THREADS=1`,
and the reference runs in a forked child on all threads. Run the integration
test in its own pytest process:

```bash
SKYWORK_R1V_CHECKPOINT_PATH=/path/to/Skywork-R1V-38B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/skywork_r1v/test/integration/test_model.py \
    -v -s --timeout=21600
```

The reference runs the 38B model on the host CPU in FP32 and in BF16 before
the engine starts, and each case compiles its graphs, so the timeout is long.
The `--timeout` option comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/skywork_r1v/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, the lazy and repeatable
  registration of the model by `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's InternVL-family processor of this architecture), and the pinned
  revision in the tests and this README.
- `test_config.py` (22 tests): the config of the pinned `config.json` and of
  its transformers 5 layout, the setup that the factory accepts, each
  configuration that it refuses, the engine checks (chunked prefill without
  segmented prefill, the KV cache dtype, the tiles of an image against the
  largest encoder bucket), the encoder runs of several images, and the
  vision head and row padding.
- `test_weight_loading.py` (4 tests): the fused Q, K and V bias loader at
  TP 8, the padded vision loaders at TP 8 with the 25 real heads, and the
  checkpoint mappings against the tensor names of the transformers
  `Qwen2ForCausalLM` and of the vision encoder.
- `test_tiny_model_cpu.py` (5 tests): a tiny random checkpoint (2 text
  layers and 2 vision layers, with 1 KV head per rank and padded vision heads)
  on 2 CPU ranks (TP 2, encoder TP 2). The shards of the production
  `load_weights` put back together give the checkpoint; `embed_multimodal`
  writes image tokens that match the vision reference, for cache blocks larger
  than an image (the layout that the model runner gives a contrib model) and
  for one-tile blocks; three images of one call run as two encoder runs; a
  prefill with the merged image tokens and padding slots (-1), then 3 decode
  steps, give the logits of the transformers
  `Qwen2ForCausalLM` with the reference image tokens. The comparisons are
  three-way (FP32 reference, BF16 reference, the model).
- `test_tokenizer.py` (7 tests): a tiny tokenizer in the file layout of the
  checkpoint's tokenizer (byte-level BPE `tokenizer.json` with the NFC
  normalizer and the split regex of the checkpoint, `added_tokens.json` and
  `special_tokens_map.json` with the image tokens, `tokenizer_config.json`
  with `LlamaTokenizerFast` and `add_bos_token`). `load_tokenizer` encodes
  like `tokenizer.json` with BOS in front and decodes back to the text; BOS
  and EOS keep their ids of `tokenizer.json` and the image tokens get the ids
  after them in the order of `added_tokens.json`; BOS follows
  `add_bos_token`; the `skywork_r1v` mode as vLLM loads it gives the same ids
  with vLLM's HF renderer; vLLM's InternVL-family processor with that
  tokenizer expands `<image>` to the ids of the reference image prompt; and
  `register()` registers the mode by module path.

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 42 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 2: the unit tests and the
integration test with the commands under Testing, then the serve command under
Usage with the requests described below. The unit tests ran with
`VLLM_NEURON_CPU_MODE=1` alone (with `VLLM_NEURON_BACKEND` unset the plugin
takes the same `neuron_native` route) and `--timeout=1800`. The integration
test and the server ran with `NEURON_LOGICAL_NC_CONFIG=2` and the three
timeouts under Usage in the environment.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 (encoder TP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [Skywork/Skywork-R1V-38B](https://huggingface.co/Skywork/Skywork-R1V-38B)
at revision `363f7c8e12c537b1ef468193597f9e58f998eab9`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`SKYWORK_R1V_CHECKPOINT_PATH`; the unit tests use the config of the revision
that `test/skywork_r1v_reference.py` holds and tiny random checkpoints, not
the weights. The server loaded the model by its Hub id with `--revision`. The
weight loader reads the default branch of the Hub repository (see Usage), and
that branch is at the pinned revision (its last commit is from 2025-08-12), so
the server also ran the pinned weights.

The test and the server set `"logical_nc_config": 2`, and the environment of
the run also had `NEURON_LOGICAL_NC_CONFIG=2`, the same degree. `neuron-ls` on
the instance printed `logical-neuroncore-config: 2`. After the weights load,
the workers log `Neuron HBM: 9.11 GiB used, 14.89 GiB free (trn2, LNC 2)` and
a KV cache budget from 24.00 GiB of HBM per logical NeuronCore, 9.07 GiB of
model weights and 0.03 GiB of encoder cache, in both test cases and in the
server. TP 8 uses 8 of the 64 logical NeuronCores of the instance at LNC 2
(16 physical NeuronCores).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` route | 42 passed, 0 failed, 0 skipped (80.80 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, encoder TP 8, BF16, tokenizer mode `skywork_r1v`, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), the 2 text prompts (7 and 12 tokens with BOS) and the image prompt (263 tokens with BOS: one 448 x 448 tile, 256 image tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (427.191 s, with the CPU references) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio, 0.9658, is at most 1.0 as well; `agg_bc` is FAIL. `pp_max_linf_1.5x` 2/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (190.317 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio, 0.9656, is at most 1.0 as well; `agg_bc` is FAIL. `pp_max_linf_1.5x` 2/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/skywork_r1v` (the entry point `skywork_r1v_neuron.plugin:register` registers the model and the tokenizer mode; the workers run `skywork_r1v_neuron.model`) | passed (3/3 prompts): 32 completion tokens each, with the outputs under Serve smoke. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,448-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,448 prompt tokens, prefilled in one step, and 512 completion tokens (1,960 of the 2,048 positions), `finish_reason` `length`, 14.7 s |

The prompt lengths of the logit test come from the progress lines of the log.
A text prompt is BOS followed by the ids of `tokenizer.json`, which the test
asserts before the reference runs; the image prompt is BOS, `<img>`, 256
`<IMG_CONTEXT>` tokens, `</img>` and the 4 ids of `"\nThe picture shows"`. The
integration test took 618.43 s for both cases. The golden cache
(`VLLM_NEURON_GOLDEN_CACHE_DIR`) had no references under the test's
`golden_variant`, so `[1-2048]` ran the FP32 and BF16 CPU references in a
forked child (138.60 s) and stored them, and `[4-2048]` read them back (the
log shows a disk hit); the test checks that the cached prompt ids are the ids
of its prompts. The engine start took 230.40 s in `[1-2048]` (228.85 s of it
compilation), 111.04 s in `[4-2048]` (109.53 s) and 106.16 s in the server
(104.64 s). Both cases and the server warmed up one prefill graph,
`bucket_size=2048, kv_segment_size=0`, one decode batch bucket (1 in
`[1-2048]`, 4 in `[4-2048]` and in the server) and the encoder bucket of 1024
patches.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The server counted
the prompt with the `skywork_r1v` tokenizer mode, 1,448 tokens through
`/tokenize` and in the usage of the response. The first 60 characters of the
completion are `' The ledger contains 46 trade records across various depots,'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0085 at token 13 | 0.0132 at token 14 | 0.0132 at token 14 | 0.0160 at token 13 | none (max 0.0000) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0090 at token 12 | 0.0090 at token 12 | 0.0090 at token 12 | 0.0106 at token 11 | none (max 0.0000) |
| `[1-2048]` | 3/3, `<image>\nThe picture shows` with the test picture | PASSED | 0.0085 at token 6 | 0.0132 at token 15 | 0.0153 at token 1 | 0.0152 at token 1 | none (max 0.0000) |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0087 at token 14 | 0.0133 at token 14 | 0.0133 at token 14 | 0.0125 at token 14 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0055 at token 3 | 0.0093 at token 8 | 0.0093 at token 8 | 0.0099 at token 3 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 3/3, `<image>\nThe picture shows` with the test picture | PASSED | 0.0109 at token 1 | 0.0130 at token 15 | 0.0130 at token 15 | 0.0133 at token 12 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows. The
first generated token comes from a prefill graph of the same shape in both
cases and has the same errors against the FP32 reference (token 0 of the
tables below); the later tokens come from the batch-1 and the batch-4 decode
graphs, and their errors differ. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.026517, 0.016772 and
0.026942 (prompts 1 to 3) in `[1-2048]`, and 0.017577, 0.022152 and 0.038884
in `[4-2048]`.

No generated token of any prompt has an argmax divergence in either case:
the Neuron greedy token equals the CPU BF16 argmax at every token. The
validator follows the FP32 greedy sequence and prompts again after the first
token where a Neuron greedy token differs from the FP32 token. The log shows
one generate call per prompt in each case, so the Neuron greedy tokens equal
the FP32 greedy tokens at generated tokens 0 to 14 in every batch row (a
difference at the last token, 15, would not need a second call).

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 3/3 prompts), and the aggregate σ-ratio rule passes them too. The
aggregate σ-ratio, the RMS of the Neuron error against FP32 over the RMS of
the CPU BF16 error over every prompt, batch row and generated token, is 0.9658
in `[1-2048]` and 0.9656 in `[4-2048]`, at most 1.0. `agg_bc` is FAIL in both:
the cross-prompt Bhattacharyya coefficient of batch row 0 is below 0.99 at
generated token 2 only (0.9859 in `[1-2048]`, 0.9870 in `[4-2048]`). The test
asserts `result.passed`, the prompt ids (see Testing), the expansion of the
image placeholder to the reference prompt ids and the prompt ids of the
cached references; it does not assert the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0111 | 0.0167 | 1.505x | 0.0117 | 0.0131 | 1.120x |
| `[1-2048]` | 2/3 | 0.0085 | 0.0115 | 1.353x | 0.0124 | 0.0159 | 1.282x |
| `[1-2048]` | 3/3 | 0.0198 | 0.0128 | 0.646x | 0.0187 | 0.0135 | 0.722x |
| `[4-2048]` | 1/3 | 0.0111 | 0.0171 | 1.541x | 0.0117 | 0.0137 | 1.171x |
| `[4-2048]` | 2/3 | 0.0085 | 0.0115 | 1.353x | 0.0124 | 0.0147 | 1.185x |
| `[4-2048]` | 3/3 | 0.0198 | 0.0125 | 0.631x | 0.0187 | 0.0132 | 0.706x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. In both
cases it is 2/3 for L-inf and 3/3 for L2: prompt 1 is over at L-inf, where
both maxima are at generated token 12 and the log prints the ratio of that
token as 1.51x in `[1-2048]` and 1.55x in `[4-2048]`. The counts that the log
prints for `[4-2048]`, over all 4 rows, agree with row 0. The CPU BF16 maximum
of each prompt is the same in both cases, because the reference is the same.

Token by token, the largest L-inf ratio is 1.51x (prompt 1, token 12), 1.54x
(prompt 2, token 11) and 1.14x (prompt 3, token 14) in `[1-2048]`, and 1.63x
(prompt 1, token 11), 1.55x (prompt 2, token 3) and 1.13x (prompt 3, token
14) in `[4-2048]`. The largest L2 ratio is 1.53x (prompt 1, token 1), 1.29x
(prompt 2, token 9) and 1.02x (prompt 3, token 14) in `[1-2048]`, and 1.48x
(prompt 1, token 8), 1.33x (prompt 2, token 8) and 1.05x (prompt 3, token 14)
in `[4-2048]`. The other checks that the log prints for information are
`pp_tok_linf_1.5x` 1/3, `pp_tok_l2_1.5x` 2/3, `agg_l2_1.2x` FAIL and
`agg_l2_1.5x` PASS in `[1-2048]`; `pp_tok_linf_1.5x` 1/3, `pp_tok_l2_1.5x`
3/3, `agg_l2_1.2x` PASS and `agg_l2_1.5x` PASS in `[4-2048]`; and
`pp_tok_linf_2.0x`, `pp_tok_l2_2.0x`, `pp_max_linf_2.0x`, `pp_max_l2_2.0x`,
`pp_static_0.03` and `pp_static_0.05` 3/3, and `agg_linf_1.2x` and
`agg_linf_1.5x` FAIL, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal, as the server
returned it, with the prompt token count of the response:

| Prompt | Prompt tokens | Output |
|---|---|---|
| `The capital of France is` | 6 | `' Paris. Paris is located in the northern part of France. The'` |
| `1, 2, 3, 4, 5,` | 15 | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | 5 | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

The prompt token counts are BOS followed by the ids that `tokenizer.json`
gives the prompts (5, 14 and 4 ids), the tokenization of the
`--tokenizer-mode skywork_r1v` of the serve command. One request with the 3
prompts at `max_tokens` 16 returned a prefix of each output above:

- `' Paris. Paris is located in the northern part of France. The Eiffel'`
- `' 6, 7, 8, 9, 10,'`
- `' \n    if n <= 1: \n        return n \n    else:'`

The server logs that the checkpoint's `generation_config.json` sets its
default sampling parameters (`temperature` 0.6, `top_p` 0.95); every smoke
request set `temperature` 0.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `SkyworkR1VChatModel` (the `architectures` field of the checkpoint) |
| Implementation | InternViT-style vision encoder, pixel shuffle, `mlp1` projector and Qwen2 text decoder, BF16 |
| Parallelism | TP 8 at LNC 2 on one `trn2.48xlarge` (5 Q heads and 1 KV head per rank); vision encoder TP 8 (4 head slots per rank) |
| Context length | `--max-model-len 2048`; the logit test reaches 279 positions (the 263-token image prompt and 16 generated tokens); the long-prompt serve smoke 1,960 (1,448 prompt tokens and 512 generated tokens, with no reference check); contexts above 2048 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 448 x 448 tile per image (`max_dynamic_patch` 1), one tile per 1024-patch attention block |
| Registration | `pip install -e contrib/models/skywork_r1v` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Tokenizer | `--tokenizer-mode skywork_r1v` (`src/tokenizer.py`): the byte-level `tokenizer.json` of the checkpoint, the image tokens of `added_tokens.json` after its ids, and BOS |
| Model-specific serving args | `--trust-remote-code`, `--tokenizer-mode skywork_r1v`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_dynamic_patch": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Tokenizer modes: the tests and the serve command use
  `--tokenizer-mode skywork_r1v`. vLLM's default tokenizer mode loads the
  tokenizer of the checkpoint without its byte-level pre-tokenizer and
  decoder, with other ids for BOS and the image tokens, and without BOS (see
  Usage), and is not supported.
- Only TP 8 at LNC 2 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, LNC 1, other encoder TP degrees and encoder data parallelism are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the three prompts
  (sequences of at most 279 tokens), and batch sizes other than 1 and 4 in the
  logit test. A longer context runs on Neuron only in the long-prompt serve
  smoke (1,448 prompt tokens), whose 512-token completion is not checked
  against a reference.
- Context beyond the 1,960 positions that the long-prompt smoke reaches. The
  test and the serve command use a 2,048-token model length; the checkpoint
  allows 131072 positions.
- Images of more than one tile (`max_dynamic_patch` above 1, with a larger
  encoder bucket), more than one image in one prompt, and encoder buckets
  other than 1024 are untested on device. Only the logit test sent an image
  (the one test picture); the server got no image request. Precomputed image
  embeddings and the disaggregated encoder roles are not supported.
- Segmented (chunked) prefill, prefix caching, quantization (refused), the
  FP8 KV cache (refused), LoRA, speculative decoding and pipeline parallelism
  are untested or not supported.
- Non-greedy on-device sampling and asynchronous scheduling are untested.
  Every smoke request set `temperature` 0. The server logs that the
  checkpoint's `generation_config.json` sets its default sampling parameters
  (`temperature` 0.6, `top_p` 0.95); a request that leaves them to the
  default is untested.
- `/v1/chat/completions` and the chat template of the checkpoint: only
  `/v1/completions` was exercised. The image request through
  `/v1/chat/completions` and the offline `LLM(...)` example in Usage were not
  run as written. The integration test builds its engine with the same TP,
  LNC, lengths, tokenizer mode and encoder config (and, in its batch-4 case,
  the same buckets), but from a local copy of the pinned revision, with its
  own registration and the logit-validation arguments, and sends its prompts
  as token ids.
- Dataset evaluation (for example MMMU or MathVista) was not run.
- Other checkpoints of the architecture are untested.
