# Idefics3 (Idefics3-8B-Llama3)

This folder serves Idefics3 with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `HuggingFaceM4/Idefics3-8B-Llama3`, in BF16. The model is
a SigLIP vision encoder (27 layers, 364 x 364 tiles of 14 x 14 patches), a
pixel-shuffle connector (scale factor 2, one projection to the text width),
and a Llama 3 text decoder (32 layers, 32 Q heads and 8 KV heads of dimension
128, the `llama3` RoPE scaling). A request takes one image and text, or text
only, and gives text out. `src/README.md` describes the architecture, the
image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/idefics3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Idefics3ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Idefics3ForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the checkpoint's image processor
and the expansion of the `<image>` placeholder into the tile tokens) and
declares vLLM's multimodal interface, so the front end accepts images as
before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph on a bucket of tiles and writes the image tokens
  into an on-device encoder cache.
- Each tile must be a full 364 x 364 tile, as the checkpoint's image processor
  gives for one image per prompt. A tile with a partial pixel mask raises an
  error.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  and LoRA are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 2 on one `trn2.48xlarge`: 16 logical NeuronCores (32
physical NeuronCores) of the 64 logical NeuronCores that the instance has at
LNC 2. The text decoder's 32 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head, and 2 ranks share each KV head. The vision encoder runs at
encoder TP 4 x encoder DP 4 on the same 16 ranks: 4 of its 16 heads on each
rank, and its tiles split over 4 groups. The BF16 weights (about 17 GB) take
about 1.1 GB of the 24 GiB of HBM of each rank. The model length is 2048
tokens (the checkpoint's `max_position_embeddings` is 131072), and each prompt
prefills in one step. The integration test reaches a context of 920 tokens
(a 904-token image prompt and 16 generated tokens), and the long-prompt
serve smoke of the validation report runs a text prompt of up to 1,472 tokens
with 512 generated tokens, without a logit check. Longer contexts are
untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve HuggingFaceM4/Idefics3-8B-Llama3 \
    --host 127.0.0.1 --port 8000 \
    --revision fddb4ff79181e55a994674777e06cd5456ce3dc3 \
    --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"size": {"longest_edge": 728}}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [5408], "encoder_attention_block_size": 676, "tp_size": 4, "dp_size": 4}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder for one bucket of
  5408 patches (8 tiles of 676 patches), with one tile in each attention block
  (`encoder_attention_block_size` 676), at encoder TP 4 x encoder DP 4. The
  factory rejects an engine without `num_encoder_input_buckets`, an attention
  block size other than 676, and a bucket smaller than one tile.
- `--mm-processor-kwargs '{"size": {"longest_edge": 728}}'` resizes each
  image so that its longest edge is 728 pixels. The processor then cuts it
  into at most 2 x 2 tiles plus one global tile, at most 5 tiles (845 image
  tokens), which fit the 8-tile bucket. The checkpoint's default of 1456
  gives up to 17 tiles, more than the bucket holds; it is untested.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 2` sets the LNC degree. vLLM Neuron 0.32 defaults to
  LNC 1; the tested setup uses LNC 2.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test.
- `--revision` pins the config, the tokenizer and the processor files. To
  serve the weights of the pinned revision for certain, download that
  revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "HuggingFaceM4/Idefics3-8B-Llama3",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="HuggingFaceM4/Idefics3-8B-Llama3",
    revision="fddb4ff79181e55a994674777e06cd5456ce3dc3",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"size": {"longest_edge": 728}},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [5408],
            "encoder_attention_block_size": 676,
            "tp_size": 4,
            "dp_size": 4,
        },
    },
)

# The chat prompt of the checkpoint for one image. vLLM expands <image> to the
# image's tile tokens.
prompt = "<|begin_of_text|>User:<image>What is shown in this image?<end_of_utterance>\nAssistant:"
image = Image.open("photo.jpg").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 2)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/tree/fddb4ff79181e55a994674777e06cd5456ce3dc3>
  — the checkpoint that the tests use, at revision
  `fddb4ff79181e55a994674777e06cd5456ce3dc3`, which the tests pin. The model
  card's license is `apache-2.0`.

Other checkpoints with the `Idefics3ForConditionalGeneration` architecture are
untested. For example, `ibm-granite/granite-docling-258M` has 9 Q heads, which
TP 16 does not divide. The config and the factory reject a text RoPE type
other than `default` or `llama3`, attention or MLP bias, a text activation
other than SiLU, a vision activation other than `gelu_pytorch_tanh`, a tile
size that is not a multiple of the patch size, a quantization other than
BF16, an engine without `num_encoder_input_buckets`, an encoder attention
block size other than one tile, `encoder_graph_shapes`, the disaggregated
encoder roles, a chunked prefill without segmented prefill, and a KV cache
dtype other than BF16.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `IDEFICS3_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. The unit tests read only the config, tokenizer and processor
files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at
TP 16 and LNC 2 and validates its logits against the `transformers`
`Idefics3ForConditionalGeneration` on the host CPU, with three prompts at a
2048-token model length, batch 1 and batch 4: the text prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
request with a 728 x 728 image drawn in the test (5 tiles, 845 image tokens,
904 prompt tokens). Each prompt generates 16 greedy tokens. The two reference
passes compute the patch position coordinates of the vision embeddings in
FP32 (see `test/idefics3_reference.py`). The test asserts `result.passed` of
`multi_prompt_logit_validation`, and it checks that vLLM expands the image
placeholder to the HF processor's token ids. It needs 16 logical NeuronCores
at LNC 2 of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/idefics3/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, a plugin import that loads no vLLM code, vLLM's view of the
  factory (a multimodal text generation model with vLLM's Idefics3
  processor), and the pinned revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint as a dict and as a
  `PretrainedConfig`, the `llama3` RoPE against `transformers` up to position
  131071, the rejected configurations, the prefill chunking check, the encoder
  budget and cache layout, the KV cache dtype check, and the expansion of the
  test image: 5 full tiles,
  and vLLM's `<image>` replacement gives the HF processor's token ids.
- `test_reference.py`: the FP32 patch positions of the reference equal the
  `transformers` FP32 ones (a full tile and a padded tile), and the
  `transformers` BF16 path moves the positions of a full tile.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers with 2 Q
  heads and 1 shared KV head per rank, a padded vocabulary, 2 SigLIP layers of
  the 364 x 364 tile geometry) on 4 CPU ranks (TP 4, encoder TP 2 x encoder
  DP 2), with the NKI kernels in the NKI CPU simulator. The shards of the
  production `load_weights` put back together give the checkpoint;
  `embed_multimodal` writes image tokens that match the `transformers` image
  features; an image prefill with the merged image tokens and padding slots
  gives the reference logits; two decode steps at batch 3 (with a padding
  row) give the reference logits. The comparisons are three-way (FP32
  reference, BF16 reference, the model).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/idefics3/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 31 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the NKI CPU simulator.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Idefics3ForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | SigLIP vision encoder, pixel-shuffle connector, and a Llama 3 text decoder, BF16 |
| Parallelism | TP 16 at LNC 2 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision encoder TP 4 x encoder DP 4 on the same 16 ranks (4 heads per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts are a 904-token image prompt and two short text prompts, plus 16 generated tokens; contexts above 920 tokens are untested for logit accuracy |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One bucket of 8 tiles (5408 patches) per encoder call, one tile per attention block; images resized to a longest edge of 728 pixels (at most 5 tiles) |
| Registration | `pip install -e contrib/models/idefics3` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"size": {"longest_edge": 728}}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 2 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, LNC 1, and other encoder TP and DP layouts are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 920 tokens are untested for logit accuracy: the longest test
  prompt is the 904-token image prompt, with 16 generated tokens. The
  long-prompt serve smoke reaches up to 1,984 tokens, with no logit check. A `--max-model-len` above
  2048, up to the checkpoint's 131072, is untested.
- Encoder buckets other than 8 tiles are untested. The integration test runs
  one image size (728 x 728, 5 tiles); the CPU tests run 5 tiles of random
  pixels with the tiny checkpoint. Other image sizes and aspect ratios, and a
  processor `longest_edge` other than 728, are untested.
- More than one image in one prompt is untested. Precomputed image embeddings
  and the disaggregated encoder roles are not supported.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths, buckets,
  processor resize and encoder config, plus the logit-validation arguments
  and its own registration, and sends the image through `LLM.generate`. Image
  requests through `vllm serve` are untested; the serve smoke sends text
  prompts.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, speculative decoding, non-greedy on-device
  sampling, and a dataset accuracy evaluation.
- Other `Idefics3ForConditionalGeneration` checkpoints are untested.
