# SPDX-License-Identifier: Apache-2.0
"""Logit validation of Muse-Glimmer-1.5-30B (text) against a HuggingFace CPU reference.

Serves the checkpoint through vLLM on Neuron (Trn2, TP=4, logical NeuronCore config 2) and
compares the raw logits of 32 greedy steps per prompt with the HF goldens, using
``vllm_neuron.accuracy.multi_prompt_logit_validation`` (two-way check against the BF16 HF
reference teacher-forced along the FP32 greedy sequence, plus three-way metrics against FP32).

Prompts (built in this file from fixed text, so the golden-cache key is stable):

  en_short    "The capital of France is"                     (6 tokens)
  ja_short    "日本で一番高い山は"                              (7 tokens)
  chat_en     chat template, one user turn, reasoning_effort=low  (162 tokens)
  passkey_3k  a pass key at token 35, asked about at the end (3013 tokens). The key is
              ~2980 tokens before the question, outside the 2048-token sliding window,
              so only the global (NoPE, full-attention) layers can read it.

Pass criteria:

  * The three short prompts pass the two-way check with ``TOL_MAP`` (the contrib default).
  * Every prompt (including passkey_3k) keeps its largest L-inf error against FP32 within
    1.5x the BF16 HF reference's (``pp_max_linf_1.5x``) and its L2 error within 2x
    (``pp_max_l2_2.0x``).
  * passkey_3k answers the pass key.

passkey_3k is not held to ``TOL_MAP``: over a 3k-token context the BF16 HF reference itself
exceeds it against FP32 (K5 0.095 / K50 0.130 / K1000 0.131 / All 0.154 on CPU), so the bound
for long prompts is relative to BF16 HF, not absolute.

The goldens are computed on the host CPU (FP32 and BF16, about 2 hours for the 30B model) and
cached by ``get_cached_reference_goldens``. ``MUSE_GLIMMER_GOLDENS`` can point at a precomputed
``torch.save`` file with the same layout (``input_ids``, ``fp32_logits``, ``dtype_logits``).

    pip install -e contrib/models/muse_glimmer
    NEURON_LOGICAL_NC_CONFIG=2 MUSE_GLIMMER_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B \\
        pytest contrib/models/muse_glimmer/test/integration/test_logits.py -v -s --timeout=14400

``test_image_logits`` runs when ``MUSE_GLIMMER_VISION_GOLDENS`` points at precomputed image
goldens (see its docstring); there is no on-the-fly reference for image prompts.
"""

import glob
import os

import pytest
import torch

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
MODEL_PATH = os.environ.get("MUSE_GLIMMER_MODEL_PATH", MODEL_ID)
GOLDENS_PATH = os.environ.get("MUSE_GLIMMER_GOLDENS")
VISION_GOLDENS_PATH = os.environ.get("MUSE_GLIMMER_VISION_GOLDENS")
IMAGE_LINF_RATIO = 2.0

TENSOR_PARALLEL_SIZE = 4
MAX_MODEL_LEN = 4096
PREFILL_CHUNK_TOKENS = 1024
OUTPUT_LENGTH = 32
PASS_KEY = "68271"

TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}
SHORT_PROMPTS = ("en_short", "ja_short", "chat_en")
PER_PROMPT_CHECKS = ("pp_max_linf_1.5x", "pp_max_l2_2.0x")

pytestmark = pytest.mark.skipif(
    not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)"
)


def build_prompts(tokenizer) -> list[tuple[str, str]]:
    """(name, text) pairs. Every text is tokenized with the tokenizer's BOS added."""
    prompts = [
        ("en_short", "The capital of France is"),
        ("ja_short", "日本で一番高い山は"),
    ]
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain in two sentences why the sky is blue."}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
        current_date="2026-12-19",
    )
    # The template writes the BOS text itself; drop it, the tokenizer adds BOS.
    if tokenizer.bos_token and chat.startswith(tokenizer.bos_token):
        chat = chat[len(tokenizer.bos_token) :]
    prompts.append(("chat_en", chat))
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. "
        "Here we go. There and back again. "
    )
    head = (
        "There is an important pass key hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about the pass key later.\n"
        f"The pass key is {PASS_KEY}. Remember it. {PASS_KEY} is the pass key.\n"
    )
    tail = "\nWhat is the pass key? The pass key is"
    n = 1
    while len(tokenizer(head + filler * n + tail)["input_ids"]) < 3000:
        n += 1
    prompts.append(("passkey_3k", head + filler * n + tail))
    return prompts


def make_generate_fn(llm, output_length: int, vocab_size: int):
    """Dense per-step logits from vLLM, over the model's full vocabulary.

    ``create_offline_vllm_generate_fn`` requests ``tokenizer.vocab_size`` (200000) logprobs;
    the model scores 202048 ids, so this asks for all of them, and does not stop at EOS
    (the goldens decode a fixed number of steps).
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids):
        params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            logprobs=vocab_size,
            ignore_eos=True,
        )
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=list(ids)) for ids in input_ids], params
        )
        logits, tokens = [], []
        for out in outs:
            rows = []
            for step in out.outputs[0].logprobs:
                row = torch.full((vocab_size,), -float("inf"))
                ids = [t for t in step if t < vocab_size]
                row[torch.tensor(ids)] = torch.tensor(
                    [step[t].logprob for t in ids], dtype=torch.float32
                )
                rows.append(row)
            logits.append(torch.stack(rows))
            tokens.append(
                torch.tensor(out.outputs[0].token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(logits, dim=1), torch.stack(tokens, dim=0)

    return generate_fn


def print_summary(name, neuron_out, fp32, bf16):
    """One line per prompt: greedy agreement with FP32 and the logit errors before the split."""
    logits, tokens = neuron_out
    neuron, fp32, bf16 = logits[:, 0].float(), fp32[:, 0].float(), bf16[:, 0].float()
    tokens = tokens[0]
    ref = fp32.argmax(-1)
    split = next((k for k in range(len(tokens)) if tokens[k] != ref[k]), len(tokens))
    err, base = (neuron[:split] - fp32[:split]).abs(), (bf16[:split] - fp32[:split]).abs()
    print(
        f"SUMMARY {name}: greedy=fp32 {int((tokens == ref[: len(tokens)]).sum())}/{len(tokens)},"
        f" first split {split if split < len(tokens) else None},"
        f" |neuron-fp32| max {err.max():.3f} mean {err.mean():.4f},"
        f" |hf_bf16-fp32| max {base.max():.3f} mean {base.mean():.4f}"
    )


def load_goldens(model_config, tokenizer, prompts):
    if GOLDENS_PATH:
        return torch.load(GOLDENS_PATH, weights_only=False)
    from vllm_neuron.accuracy import get_cached_reference_goldens

    return get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=MODEL_PATH,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=[text for _, text in prompts],
        output_length=OUTPUT_LENGTH,
    )


def _engine_args() -> dict:
    return dict(
        model=MODEL_PATH,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=PREFILL_CHUNK_TOKENS,
        max_num_seqs=1,
        num_gpu_blocks_override=4 * (MAX_MODEL_LEN // 32) * 2,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1, "video": 0},
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [PREFILL_CHUNK_TOKENS],
                "num_seqs_buckets": [1],
            },
            # The vision graphs are compiled with the model even for text prompts.
            "encoder_neuron_config": {
                "encoder_attention_block_size": 1024,
                "num_encoder_input_buckets": [1024, 1564, 1632, 2080],
                "encoder_cache_num_blocks": 16,
            },
        },
    )


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    engine = LLM(**_engine_args())
    yield engine
    engine.llm_engine.engine_core.shutdown()


@pytest.mark.integration
def test_text_logits(llm):
    from transformers import AutoConfig, AutoTokenizer

    from vllm_neuron.accuracy import multi_prompt_logit_validation

    model_config = AutoConfig.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts = build_prompts(tokenizer)
    names = [name for name, _ in prompts]
    goldens = load_goldens(model_config, tokenizer, prompts)
    prompts_input_ids = [[list(ids) for ids in p] for p in goldens["input_ids"]]
    for (name, text), ids in zip(prompts, prompts_input_ids):
        assert ids[0] == tokenizer(text)["input_ids"], f"{name}: golden ids differ"
    vocab_size = goldens["fp32_logits"][0].shape[-1]

    engine_fn = make_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
    first_runs = {}

    def generate_fn(input_ids):
        out = engine_fn(input_ids)
        first_runs.setdefault(tuple(input_ids[0]), out)
        return out

    answer = tokenizer.decode(
        generate_fn([prompts_input_ids[names.index("passkey_3k")][0]])[1][0]
    )
    assert PASS_KEY in answer, f"passkey_3k answered {answer!r}"

    result = multi_prompt_logit_validation(
        prompts_input_ids=prompts_input_ids,
        generate_fn=generate_fn,
        prompts_expected_logits=goldens["dtype_logits"],
        prompts_baseline_logits=goldens["fp32_logits"],
        colorize=False,
        tol_map=TOL_MAP,
    )
    for name, ids, fp32, bf16 in zip(
        names, prompts_input_ids, goldens["fp32_logits"], goldens["dtype_logits"]
    ):
        print_summary(name, first_runs[tuple(ids[0])], fp32, bf16)
    for name, (passed, _) in zip(names, result.per_prompt_results):
        if name in SHORT_PROMPTS:
            assert passed, f"{name} failed the two-way logit validation"
    n = len(names)
    for check in PER_PROMPT_CHECKS:
        value = result.aggregate_metrics.get(check)
        assert value == f"{n}/{n}", f"{check} is {value}"


@pytest.mark.integration
@pytest.mark.skipif(
    not VISION_GOLDENS_PATH, reason="set MUSE_GLIMMER_VISION_GOLDENS to run"
)
def test_image_logits(llm):
    """Image prompts against precomputed HF goldens (``MUSE_GLIMMER_VISION_GOLDENS``).

    The goldens file holds, per prompt: the rendered chat-template text with one image
    placeholder (``prompts``), the image path (``images``, relative to the file), the
    expanded token ids (``input_ids``) and the FP32 / BF16 logits of 32 greedy steps.
    The check: the processor gives the same pixel values (goldens ``pixel_values``) and
    expands the prompt to the same ids as HF, and until the
    first greedy split from FP32 the largest |Neuron - FP32| stays within
    ``IMAGE_LINF_RATIO`` x the BF16 HF reference's (the 50-layer BF16 vision tower has a
    few sensitive tokens, so the bound is looser than for text).
    """
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import SamplingParams

    from muse_glimmer_neuron.processing import prepare_image

    hf_processor = AutoProcessor.from_pretrained(MODEL_PATH)
    goldens = torch.load(VISION_GOLDENS_PATH, weights_only=False)
    root = os.path.dirname(VISION_GOLDENS_PATH)
    vocab_size = goldens["fp32_logits"][0].shape[-1]
    for i, name in enumerate(goldens["names"]):
        path = goldens["images"][i]
        image = Image.open(path if os.path.isabs(path) else os.path.join(root, path))
        # the pixels the vision encoder gets are the HF reference's
        _, pixel_values = prepare_image(hf_processor, image)
        torch.testing.assert_close(
            pixel_values.float(), goldens["pixel_values"][i].float(), rtol=0, atol=1e-6
        )
        params = SamplingParams(
            temperature=0, max_tokens=OUTPUT_LENGTH, logprobs=vocab_size, ignore_eos=True
        )
        out = llm.generate(
            [
                {
                    "prompt": goldens["prompts"][i],
                    "multi_modal_data": {"image": image.convert("RGB")},
                }
            ],
            params,
        )[0]
        assert list(out.prompt_token_ids) == list(goldens["input_ids"][i][0]), (
            f"{name}: prompt ids differ from HF"
        )
        rows = []
        for step in out.outputs[0].logprobs:
            row = torch.full((vocab_size,), -float("inf"))
            ids = [t for t in step if t < vocab_size]
            row[torch.tensor(ids)] = torch.tensor([step[t].logprob for t in ids])
            rows.append(row)
        neuron = torch.stack(rows)
        fp32 = goldens["fp32_logits"][i][:, 0].float()
        bf16 = goldens["dtype_logits"][i][:, 0].float()
        tokens = torch.tensor(out.outputs[0].token_ids)
        split = next(
            (k for k in range(len(tokens)) if tokens[k] != fp32[k].argmax()), len(tokens)
        )
        assert split >= 1, f"{name}: the first token differs from FP32"
        err = (neuron[:split] - fp32[:split]).abs().max()
        ref = (bf16[:split] - fp32[:split]).abs().max()
        print(
            f"SUMMARY {name}: greedy=fp32 {int((tokens == fp32.argmax(-1)[: len(tokens)]).sum())}/"
            f"{len(tokens)}, first split {split if split < len(tokens) else None},"
            f" |neuron-fp32| max {err:.3f} mean {(neuron[:split] - fp32[:split]).abs().mean():.4f},"
            f" |hf_bf16-fp32| max {ref:.3f} mean {(bf16[:split] - fp32[:split]).abs().mean():.4f}"
        )
        assert err <= IMAGE_LINF_RATIO * ref, (
            f"{name}: max |Neuron - FP32| {err:.3f} > {IMAGE_LINF_RATIO} x HF BF16 {ref:.3f}"
        )
