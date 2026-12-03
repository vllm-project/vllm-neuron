# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Skywork-R1V contrib model, served through vLLM on Neuron.

The test serves ``Skywork/Skywork-R1V-38B`` with the implementation in
``contrib/models/skywork_r1v/src/`` and compares the raw per-token logits with
a CPU golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers ``SkyworkR1VChatModel`` and the ``skywork_r1v`` tokenizer mode itself
before it builds the engine (option 1 in ``contrib/README.md``). The
registration replaces vLLM's own class for the architecture and reaches the
engine core and the workers because they are forked from this process. A
spawned process would resolve vLLM's class, so the test requires ``fork``.

Prompts
-------
The two text prompts of ``PROMPTS`` and ``IMAGE_PROMPT`` with a 448x448
picture drawn in code (``skywork_r1v_reference.make_image``): one tile, which
vLLM's processor expands to ``<img>``, 256 ``<IMG_CONTEXT>`` tokens and
``</img>``. Each prompt is followed by ``OUTPUT_LENGTH`` generated tokens. The
model length and ``max_num_batched_tokens`` are both 2048, so each prompt
prefills in one step. The Qwen2 decoder has full causal attention on every
layer, so the test has no long-prompt case.

Tokenizer
---------
The checkpoint's ``tokenizer_config.json`` names ``LlamaTokenizerFast``, which
transformers loads without the byte-level pipeline of ``tokenizer.json`` (see
``src/tokenizer.py``). The reference tokenizes with ``load_tokenizer`` and the
engine uses the ``skywork_r1v`` tokenizer mode. Before the logit check the test
asserts the prompt ids against ``tokenizer.json`` and against the engine's
tokenizer. The golden cache key holds the prompt text, not the ids, so
``GOLDEN_VARIANT`` also names this tokenization.

Golden reference
----------------
The checkpoint's model code is remote code, so ``get_cached_reference_goldens``
gets a ``compute_fn`` that runs on the host CPU: the transformers
``Qwen2ForCausalLM`` with the checkpoint's ``language_model.*`` tensors, and a
plain torch transcription of the vision encoder and ``mlp1``
(``test/skywork_r1v_reference.py``) for the image tokens. ``fp32_logits`` is the
FP32 greedy baseline, and ``dtype_logits`` a BF16 pass teacher-forced along the
FP32 greedy sequence. ``multi_prompt_logit_validation`` compares the engine's
logits with both against ``TOL_MAP``; the test asserts ``result.passed`` and
that vLLM expands the image placeholder to the reference prompt ids.

CPU threads
-----------
Torch's GNU OpenMP threads do not survive a fork: once the parent has run a
multi-threaded torch op, a forked child that runs one hangs. The engine core
runs such an op at startup, so the test process runs torch on one thread
(``_single_cpu_thread``) and the reference runs in a forked child
(``_run_in_forked_child``).

Running
-------
TP 8 at LNC 2 on one trn2.48xlarge. Run the test in its own pytest process:

    pytest contrib/models/skywork_r1v/test/integration/test_model.py \
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

Set ``SKYWORK_R1V_CHECKPOINT_PATH`` to a local snapshot of the pinned revision;
otherwise the test downloads it (about 77 GB). The test raises the vLLM and
compiler default timeouts (``_COMPILE_TIMEOUTS``) unless they are set.
"""

import importlib.util
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_skywork_r1v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("skywork_r1v_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "SkyworkR1VChatModel"

MODEL_ID = "Skywork/Skywork-R1V-38B"
# The HF revision that the tests and the README pin. Without
# SKYWORK_R1V_CHECKPOINT_PATH, the test downloads this revision.
REVISION = "363f7c8e12c537b1ef468193597f9e58f998eab9"
assert REVISION == _reference.REVISION

# The golden cache namespace. The cache key holds the prompt text, not the
# token ids, so the tokenization (``load_tokenizer``: the byte-level
# ``tokenizer.json`` and BOS) is part of this name.
GOLDEN_VARIANT = "skywork_r1v_qwen2_text_and_vision_reference_bytelevel_bos"

# The vLLM tokenizer mode of src/tokenizer.py, as in the serve command.
TOKENIZER_MODE = "skywork_r1v"

# Text decoder: 40 Q heads and 8 KV heads. TP 8 gives each rank 5 Q heads and
# 1 KV head. Vision encoder: 25 heads, padded to 32 at encoder TP 8, so each
# rank holds 4 head slots.
TENSOR_PARALLEL_SIZE = 8
# LNC 2 gives each rank 24 GiB of HBM. At the default LNC 1 (12 GiB), the
# BF16 weights (about 9.7 GB per rank at TP 8) leave little room for the KV
# and encoder caches.
LOGICAL_NC_CONFIG = 2

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# One 448x448 tile (32 x 32 patches) per image, in one attention block.
ENCODER_NEURON_CONFIG = {
    "tp_size": TENSOR_PARALLEL_SIZE,
    "num_encoder_input_buckets": [1024],
    "encoder_attention_block_size": 1024,
}
MM_PROCESSOR_KWARGS = {"max_dynamic_patch": 1}

# Text prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]
# ``<image>`` marks the picture of make_image().
IMAGE_PROMPT = "<image>\nThe picture shows"

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The template's BF16 tolerance map. The argmax (divergence) lower bound stays
# strict at 1e-5; the per-K upper bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The first start compiles the 64-layer text graphs and the 45-layer encoder
# graph after the references run. vLLM's defaults (600 s for the engine start,
# 600 s for one graph compile, 300 s for one model execution) are too short.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "10800",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)

# The torch thread count of this process before ``_single_cpu_thread`` sets it
# to 1. The reference runs on this many threads in a forked child.
_REFERENCE_THREADS = torch.get_num_threads()


@pytest.fixture
def _single_cpu_thread(monkeypatch):
    """Run torch on one thread in this process and set ``OMP_NUM_THREADS=1``.

    vLLM forks the engine core from this process, and a forked child hangs in
    its first multi-threaded torch op once the parent has run one. The engine
    core processes a dummy image at startup to size its encoder budget, and the
    front end processes each request image in this process, both on
    ``OMP_NUM_THREADS`` threads (the Neuron platform sets it to at most 8 when
    unset). Both settings are restored after the test.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(_REFERENCE_THREADS)


# =============================================================================
# Golden reference
# =============================================================================


def _run_in_forked_child(fn):
    """Return ``fn()``, computed in a forked child on ``_REFERENCE_THREADS``.

    This process starts no OpenMP threads, so the engine core that vLLM forks
    later does not hang. The result comes back through a ``torch.save`` file.

    Raises:
        RuntimeError: If the child exits with an error. The child prints the
            traceback.
    """
    import multiprocessing
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "result.pt")

        def child():
            torch.set_num_threads(_REFERENCE_THREADS)
            torch.save(fn(), path)

        process = multiprocessing.get_context("fork").Process(target=child)
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                "The reference failed in its child process (exit code "
                f"{process.exitcode}). The traceback is above."
            )
        return torch.load(path)


def _make_compute_fn(config: dict, items: list[dict]):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    The FP32 and BF16 passes run in a forked child (``_run_in_forked_child``).

    Args:
        config: The ``config.json`` of the checkpoint.
        items: One dict per prompt with ``ids`` (the reference prompt ids) and,
            for the image prompt, ``pixel_values``.
    """
    import gc

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        assert len(prompts) == len(items)
        image_token_id = tokenizer.convert_tokens_to_ids(_reference.IMG_CONTEXT)

        def run(pass_dtype, teachers):
            image_tokens = [
                _reference.image_features(
                    model_checkpoint, config, item["pixel_values"], pass_dtype
                )
                if "pixel_values" in item
                else None
                for item in items
            ]
            gc.collect()
            model = _reference.build_text_model(
                model_checkpoint, config["llm_config"], pass_dtype
            )
            logits = [
                _reference.text_logits(
                    model,
                    item["ids"],
                    output_length,
                    image_embeds=embeds,
                    image_token_id=image_token_id,
                    teacher=None if teachers is None else teachers[i],
                )
                for i, (item, embeds) in enumerate(zip(items, image_tokens))
            ]
            del model
            gc.collect()
            return logits

        def compute():
            fp32_logits = run(torch.float32, None)
            teachers = [logits.argmax(dim=-1)[:, 0].tolist() for logits in fp32_logits]
            dtype_logits = run(dtype, teachers)
            return {
                "input_ids": [[list(item["ids"])] for item in items],
                "fp32_logits": fp32_logits,
                "dtype_logits": dtype_logits,
            }

        return _run_in_forked_child(compute)

    return compute_fn


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    A spawned child does not inherit the in-process registration and resolves
    vLLM's own ``SkyworkR1VChatModel`` class, which has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _check_reference_token_ids(
    model_path: str, tokenizer, items: list[dict], collapsed_ids: list[int]
) -> None:
    """Check the prompt token ids of the reference against the tokenizer files.

    Args:
        model_path: The checkpoint directory, with ``tokenizer.json`` and
            ``added_tokens.json``.
        tokenizer: The tokenizer of the reference (``load_tokenizer``).
        items: The reference prompts: the ids of each of ``PROMPTS``, then the
            image prompt.
        collapsed_ids: The ids of ``IMAGE_PROMPT`` before the image expansion.
    """
    import json

    from tokenizers import Tokenizer

    file_tokenizer = Tokenizer.from_file(os.path.join(model_path, "tokenizer.json"))
    bos = tokenizer.bos_token_id
    assert bos == file_tokenizer.token_to_id(tokenizer.bos_token), (
        f"BOS {tokenizer.bos_token!r} has the id {bos}, tokenizer.json gives "
        f"{file_tokenizer.token_to_id(tokenizer.bos_token)}"
    )
    for prompt, item in zip(PROMPTS, items[: len(PROMPTS)], strict=True):
        ids = list(item["ids"])
        file_ids = [bos] + file_tokenizer.encode(prompt).ids
        assert ids == file_ids, (
            f"The ids of {prompt!r} are {ids}, BOS and tokenizer.json give {file_ids}"
        )
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        assert decoded == prompt, f"The ids of {prompt!r} decode to {decoded!r}: {ids}"

    # The image tokens are not in tokenizer.json. A fast tokenizer appends the
    # tokens of added_tokens.json after the ids of tokenizer.json, in the order
    # of the ids that added_tokens.json lists for them.
    with open(os.path.join(model_path, "added_tokens.json")) as f:
        added = sorted(json.load(f).items(), key=lambda entry: entry[1])
    appended = [
        token for token, _ in added if file_tokenizer.token_to_id(token) is None
    ]
    first_id = file_tokenizer.get_vocab_size(with_added_tokens=True)
    expected = {token: first_id + i for i, token in enumerate(appended)}
    for token in (_reference.IMG_START, _reference.IMG_END, _reference.IMG_CONTEXT):
        token_id = tokenizer.convert_tokens_to_ids(token)
        assert token_id == expected[token], (
            f"{token!r} has the id {token_id}, expected {expected[token]}"
        )
    assert collapsed_ids[0] == bos, f"The image prompt starts with {collapsed_ids[0]}"
    decoded = tokenizer.decode(collapsed_ids, skip_special_tokens=True)
    assert decoded == IMAGE_PROMPT, f"The image prompt ids decode to {decoded!r}"


def _check_engine_token_ids(tokenizer, engine_tokenizer, items: list[dict]) -> None:
    """Check that the engine's tokenizer gives the ids of the reference.

    Args:
        tokenizer: The tokenizer of the reference (``load_tokenizer``).
        engine_tokenizer: The tokenizer of the vLLM engine
            (``tokenizer_mode=TOKENIZER_MODE``).
        items: The reference prompts: the ids of each of ``PROMPTS``, then the
            image prompt.
    """
    for prompt, item in zip(PROMPTS, items[: len(PROMPTS)], strict=True):
        ids = list(item["ids"])
        engine_ids = engine_tokenizer.encode(prompt)
        assert engine_ids == ids, (
            f"The engine tokenizes {prompt!r} to {engine_ids}, the reference to {ids}"
        )
    for token in (
        engine_tokenizer.bos_token,
        _reference.IMG_START,
        _reference.IMG_END,
        _reference.IMG_CONTEXT,
    ):
        ids = (
            tokenizer.convert_tokens_to_ids(token),
            engine_tokenizer.convert_tokens_to_ids(token),
        )
        assert ids[0] == ids[1], f"{token!r} has the ids {ids} (reference, engine)"


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` sizes each row from the
    largest returned id, and the tokenizer has fewer ids than the 152064 rows
    of the LM head. This function requests all ``vocab_size`` logprobs and
    builds rows of that width, without detokenization (ids above the tokenizer
    have no text), and always decodes ``output_length`` tokens (``ignore_eos``).

    For the image prompt it sends the ids with the one ``<image>`` placeholder
    and the picture, and tokens appended by a teacher-forced re-entry after
    them; vLLM expands the placeholder, and the function checks the expanded
    ids against the reference ids.

    Returns:
        ``generate_fn(input_ids, multimodal_inputs=None) -> (logits,
        sampled_token_ids)``. ``logits`` has the shape
        ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(
        input_ids: list[list[int]], multimodal_inputs: list[dict] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = []
        for i, ids in enumerate(input_ids):
            mm = multimodal_inputs[i] if multimodal_inputs is not None else None
            if mm is None:
                prompts.append(TokensPrompt(prompt_token_ids=list(ids)))
                continue
            expanded = mm["expanded_ids"]
            assert list(ids[: len(expanded)]) == expanded
            prompts.append(
                TokensPrompt(
                    prompt_token_ids=mm["collapsed_ids"] + list(ids[len(expanded) :]),
                    multi_modal_data={"image": mm["image"]},
                )
            )
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output, ids in zip(outputs, input_ids):
            assert list(output.prompt_token_ids) == list(ids), (
                "vLLM's prompt ids differ from the reference prompt ids. Check "
                "the image placeholder expansion."
            )
            completion = output.outputs[0]
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) >= vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                token_ids = torch.tensor(list(logprob_dict.keys()))
                values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                keep = token_ids < vocab_size
                row[token_ids[keep]] = values[keep]
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1 and batch 4 at the 2048-token model length. Each pair compiles its
# own graphs.
@pytest.mark.integration
@pytest.mark.usefixtures("_single_cpu_thread")
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve Skywork-R1V through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")
    _require_fork_start_method()
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)

    # Register the contrib architecture before the engine builds the model.
    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing the module in a new subprocess, which cannot import a
    # module loaded from a file location.
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().SkyworkR1VChatModel)
    # Register the tokenizer mode of the serve command under the module name
    # that ``_local_src`` gives src/tokenizer.py.
    _local_src.load("plugin").register_tokenizer_mode(
        f"{_local_src.SRC_PACKAGE}.tokenizer"
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config: bfloat16, the
    # dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["llm_config"]["vocab_size"]
    # The byte-level tokenizer.json with BOS, not AutoTokenizer.
    tokenizer = _local_src.load("tokenizer").load_tokenizer(model_path)

    image = _reference.make_image()
    collapsed_ids, image_ids = _reference.image_prompt_ids(tokenizer, IMAGE_PROMPT)
    items = [{"ids": tokenizer(prompt)["input_ids"]} for prompt in PROMPTS]
    items.append({"ids": image_ids, "pixel_values": _reference.pixel_values(image)})
    # The ids against tokenizer.json, before the reference runs on them.
    _check_reference_token_ids(model_path, tokenizer, items, collapsed_ids)
    # The cache key: a text prompt is keyed by its text, the image prompt by
    # its text and the SHA-256 of the picture pixels.
    prompt_keys = list(PROMPTS) + [
        f"{IMAGE_PROMPT} [image sha256 {_reference.image_digest(image)}]"
    ]

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompt_keys,
        output_length=OUTPUT_LENGTH,
        compute_fn=_make_compute_fn(config, items),
        golden_variant=GOLDEN_VARIANT,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    assert prompts_input_ids == [[item["ids"]] for item in items], (
        "The cached goldens hold other prompt ids. Change golden_variant."
    )

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the HF reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic.
    #
    # The bucket lists pin compilation to the shapes this case uses: one
    # 2048-token prefill, one decode batch size, and one 1024-patch vision
    # encoder block. tokenizer_mode is the one of the serve command.
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        tokenizer_mode=TOKENIZER_MODE,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs=MM_PROCESSOR_KWARGS,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [MAX_NUM_BATCHED_TOKENS],
                "num_seqs_buckets": [batch_size],
            },
            "encoder_neuron_config": ENCODER_NEURON_CONFIG,
        },
    )
    try:
        _check_engine_token_ids(tokenizer, llm.get_tokenizer(), items)
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
        image_inputs = {
            "image": image,
            "collapsed_ids": collapsed_ids,
            "expanded_ids": image_ids,
        }
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
            prompts_multimodal_inputs=[None] * len(PROMPTS) + [[image_inputs]],
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
