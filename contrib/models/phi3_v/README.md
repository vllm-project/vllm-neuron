# Phi-3-Vision (Phi-3-vision-128k-instruct)

This folder serves Phi-3-Vision with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `microsoft/Phi-3-vision-128k-instruct`, in BF16. The
model is a CLIP ViT-L/14-336 image encoder with an HD transform (a global crop
and up to 16 sub crops of 336 x 336 pixels, 2 x 2 token merge, learned
separators), a two-layer projector, and a Phi-3-mini text decoder (32 layers,
32 Q heads and 32 KV heads of dimension 96, LongRoPE). A request takes images
and text, or text only, and gives text out. `src/README.md` describes the
architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/phi3_v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Phi3VForCausalLM`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `Phi3VForCausalLM`. This registration replaces it
while the package is installed. The factory keeps vLLM's multimodal processor
of that class (the checkpoint's HD image processor and the expansion of the
`<|image_N|>` placeholders) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the image encoder runs
  as its own compiled graph on a bucket of crops and writes the image tokens
  into an on-device encoder cache.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  are rejected.
- LongRoPE: vLLM's class uses the long factors at every position when
  `--max-model-len` is above 4096 (`original_max_position_embeddings`). This
  model selects the factors per step, as the HF reference does: a step uses
  the long factors when one of its positions is 4096 or more. At the tested
  model length of 4096 both use the short factors.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 32 Q heads and 32 KV heads give each rank 2 Q heads
and 2 KV heads; the image encoder's 16 CLIP heads give each rank 1 head, which
makes 16 the largest TP degree. The BF16 weights (about 8.3 GB) take about
0.5 GB of the 12 GiB of HBM of each rank. The model length is 4096 tokens (the
checkpoint's `max_position_embeddings` is 131072), and each prompt prefills
in one step. The integration test reaches a context of 1,955 tokens (a
1,939-token image prompt and 16 generated tokens). Longer contexts are
untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve microsoft/Phi-3-vision-128k-instruct \
    --host 127.0.0.1 --port 8000 \
    --revision ed2772fabe9dc9acd0caad54b62761d92520cc44 \
    --trust-remote-code --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [20], "tp_size": 16}}'
```

The model-specific arguments:

- `--trust-remote-code`: the config and the image processor of the checkpoint
  are remote code (`configuration_phi3_v.py`, `processing_phi3_v.py`,
  `image_processing_phi3_v.py`).
- `encoder_neuron_config` compiles the image encoder for one bucket of 20
  crops, at encoder TP 16. With the checkpoint's `num_crops` of 16, an image
  has at most 17 crops (the global crop and up to 16 sub crops), so the
  largest image fits one bucket. The factory rejects an engine without
  `num_encoder_input_buckets`.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test.
- `--revision` pins the config, the tokenizer and the processor code. To serve
  the weights of the pinned revision for certain, download that revision and
  pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-3-vision-128k-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request goes through `/v1/chat/completions`, here as a base64 data
URL of a local file. The chat template of the checkpoint puts the
`<|image_1|>` placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 photo.jpg)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-3-vision-128k-instruct",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "What is shown in this image?"}
        ]}],
        "max_tokens": 128,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="microsoft/Phi-3-vision-128k-instruct",
    revision="ed2772fabe9dc9acd0caad54b62761d92520cc44",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=4096,
    max_num_seqs=4,
    max_num_batched_tokens=4096,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {"num_encoder_input_buckets": [20], "tp_size": 16},
    },
)

# The chat prompt of the checkpoint for one image. vLLM expands <|image_1|>
# to the image's tokens.
prompt = "<|user|>\n<|image_1|>\nWhat is shown in this image?<|end|>\n<|assistant|>\n"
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
| Trn2                   | Device results pending (TP 16, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/Phi-3-vision-128k-instruct/tree/ed2772fabe9dc9acd0caad54b62761d92520cc44>
  — the checkpoint that the tests use, at revision
  `ed2772fabe9dc9acd0caad54b62761d92520cc44`, which the tests pin. The model
  card's license is `mit`.

Other checkpoints with the `Phi3VForCausalLM` architecture are untested. The
config and the factory reject a `model_type` other than `phi3_v`, a text
activation other than SiLU, a RoPE scaling type other than `su` or
`longrope`, LongRoPE factor lists that are not `head_dim / 2` long, a sliding
window smaller than `max_position_embeddings`, an image encoder other than
`openai/clip-vit-large-patch14-336`, an HD transform order other than
`sub_glb`, a projector other than the MLP, a checkpoint without the HD
transform and learnable separators, a quantization other than BF16, an engine
without `num_encoder_input_buckets`, the disaggregated encoder roles, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `PHI3V_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. The unit tests read only the config, code, processor and
tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at
TP 16 and LNC 1 and validates its logits against a reference on the host CPU
(the `Phi3ForCausalLM` of `transformers` for the text decoder, with the
checkpoint's own `image_embedding_phi3_v.py` for the image tokens), with three
prompts at a 4096-token model length, batch 1 and batch 4: the text prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
request with a 640 x 480 image drawn in the test (a 3 x 4 grid of crops,
1,921 image tokens, 1,939 prompt tokens). Each prompt generates 16 greedy
tokens. The test asserts `result.passed` of `multi_prompt_logit_validation`,
and it checks that vLLM expands the image placeholder to the HF processor's
token ids. It needs 16 NeuronCores of one `trn2.48xlarge`. The test registers
the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
reference runs in a forked child on all threads. Run the integration test in
its own pytest process:

```bash
pytest contrib/models/phi3_v/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, a package import that loads no vLLM model code, vLLM's view of
  the factory (a multimodal text generation model with vLLM's Phi-3-Vision
  processor), and the pinned revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the TP 16 head split, the rejected configurations, the prefill chunking
  check, the weight mappings against the tensor names of the pinned
  checkpoint, the image-token count and the HD gather plan of the test image,
  vLLM's placeholder expansion against the HF processor, the LongRoPE tables
  against `transformers` (short, boundary and long positions), and the padded
  head layout.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers with head
  dimension 96 and 2 Q and 2 KV heads per rank, 3 CLIP layers of the
  ViT-L/14-336 geometry) on 2 CPU ranks (TP 2). The shards of the production
  `load_weights` put back together give the checkpoint; `embed_multimodal`
  writes image tokens that match the checkpoint's `Phi3ImageEmbedding`; an
  image prefill with the merged image tokens and padding slots gives the
  reference logits; two decode steps at batch 3 (with a padding row) give
  the reference logits; the decode MLP with the fused residual add matches
  the `transformers` Phi-3 MLP.
  The comparisons are three-way (FP32 reference, BF16 reference, the model).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi3_v/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 22 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
image encoder, the image merge and the decoder on the CPU paths of the
kernels.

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
| Architecture class | `Phi3VForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | CLIP image encoder, HD transform and projector, and a Phi-3 text decoder, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 2 KV heads per rank); image encoder TP 16 (1 CLIP head per rank) |
| Context length | `--max-model-len 4096`; the integration test prompts are a 1,939-token image prompt and two short text prompts, plus 16 generated tokens; contexts above 1,955 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Image encoder | One bucket of 20 crops per encoder call; images of up to 17 crops (the processor's `num_crops` 16) |
| Registration | `pip install -e contrib/models/phi3_v` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 4096`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, other encoder TP degrees, encoder data parallelism and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 1,955 tokens are untested: the longest test prompt is the
  1,939-token image prompt, with 16 generated tokens. A `--max-model-len`
  above 4096, up to the checkpoint's 131072, is untested; positions of 4096
  and more use the long LongRoPE factors, which only the CPU unit tests
  check.
- Encoder buckets other than 20 crops are untested. The integration test runs
  one image size (640 x 480, 13 crops); the CPU tests run the same image at
  `num_crops` 4 (5 crops) with the tiny checkpoint.
- More than one image in one prompt is untested. Precomputed image embeddings
  and the disaggregated encoder roles are not supported.
- The image request through `/v1/chat/completions` and the offline `LLM(...)`
  example in Usage were not run as written. The integration test builds its
  engine with the same TP, LNC, lengths, buckets and encoder config, plus the
  logit-validation arguments and its own registration, and sends the image
  through `LLM.generate`.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, speculative decoding, non-greedy on-device
  sampling, and a dataset accuracy evaluation.
- Other `Phi3VForCausalLM` checkpoints are untested.
