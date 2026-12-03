# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Skywork-R1V contrib model on Neuron.

The test serves ``Skywork/Skywork-R1V-38B`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a CPU
golden reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``.

Tokenizer
---------
``tokenizer_config.json`` of the checkpoint names ``LlamaTokenizerFast``, and
the image's transformers loads that class without the byte-level
pre-tokenizer and decoder of the checkpoint's ``tokenizer.json``, with other
ids for BOS and the image tokens, and without BOS in front of a prompt (see
``src/tokenizer.py``). The test tokenizes the prompts for the reference with
``load_tokenizer`` of ``src/tokenizer.py``, which loads ``tokenizer.json`` as
it is and prepends BOS as ``tokenizer_config.json`` sets. It builds the engine
with the ``skywork_r1v`` tokenizer mode of the serve command. Before the logit
check it asserts that each text prompt is BOS followed by the ids of
``tokenizer.json`` and decodes back to the prompt, that the engine's tokenizer
gives the same ids and the same image token ids, and that BOS and the image
tokens have the ids that ``tokenizer.json`` and the order of
``added_tokens.json`` give them. The golden cache key holds the prompt text,
not the token ids, so ``GOLDEN_VARIANT`` also names this tokenization.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). It
registers the ``skywork_r1v`` tokenizer mode the same way. vLLM ships its own
class for ``SkyworkR1VChatModel``; the registration replaces it. The
registrations reach the engine core and the workers because they are forked
from this process and inherit its registries. A spawned process would resolve
vLLM's own class, so the test requires the ``fork`` start method.

Prompts and lengths
-------------------
Three prompts, each followed by ``OUTPUT_LENGTH`` generated tokens:

1. and 2. The two short text prompts of ``PROMPTS``.
3. An image prompt: ``IMAGE_PROMPT`` with one 448x448 picture that this file
   draws in code (``skywork_r1v_reference.make_image``). The picture is one
   tile, so vLLM's processor expands the ``<image>`` placeholder to ``<img>``,
   256 ``<IMG_CONTEXT>`` tokens and ``</img>``. The vision encoder runs the
   tile in one 1024-patch attention block, and the prefill merges the 256
   image tokens into the prompt.

Both cases use a 2048-token model length. ``max_num_batched_tokens`` is also
2048, so each prompt prefills in one step and segmented prefill stays off. The
Qwen2 decoder of the checkpoint has full causal attention on every layer
(``use_sliding_window`` is false, and there is no ALiBi and no chunked or
local attention), so the test has no long-prompt case. The longest prompt has
fewer than 300 tokens; logit accuracy at longer prompts is untested.

Golden reference
----------------
The checkpoint's own model code is remote code, so
``get_cached_reference_goldens`` gets a ``compute_fn`` of this file, which runs
on the host CPU: the text reference is the transformers ``Qwen2ForCausalLM``
with the ``language_model.*`` tensors of the checkpoint, and the image tokens
come from a plain torch transcription of the checkpoint's vision encoder and
``mlp1`` projector (``test/skywork_r1v_reference.py``). ``fp32_logits`` is the
FP32 greedy baseline, and ``dtype_logits`` is a BF16 pass (vision encoder and
text decoder) teacher-forced along the FP32 greedy sequence. The cache key
holds the SHA-256 of the picture pixels, and ``GOLDEN_VARIANT`` keeps the key
apart from goldens of other reference code and of other tokenizations.

CPU threads
-----------
vLLM forks the engine core from the test process. Torch runs its CPU threads
on GNU OpenMP, which does not survive a fork: after the parent has run a torch
op on more than one thread, a forked child that runs one waits forever for
threads that the fork did not copy. At startup the engine core processes a
dummy image to size its encoder budget, on ``OMP_NUM_THREADS`` threads. So the
test process runs torch on one thread and sets ``OMP_NUM_THREADS=1`` for
vLLM's own threads (``_single_cpu_thread``), and the reference runs in a
forked child with the default thread count (``_run_in_forked_child``).

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. It also asserts the prompt token ids (see Tokenizer) and that
vLLM expands the image placeholder to the same token ids as the reference
prompt.

Running
-------
The test runs at TP 8 and LNC 2 (``logical_nc_config`` 2) on one
trn2.48xlarge: 8 of the 64 logical NeuronCores, which are 16 physical
NeuronCores, with 24 GiB of HBM per rank. Run it in its own pytest process,
so that no earlier test has run torch on several threads in the process that
vLLM forks:

    pytest contrib/models/skywork_r1v/test/integration/test_model.py \
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

Set ``SKYWORK_R1V_CHECKPOINT_PATH`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 77 GB) from the
HuggingFace Hub. A first run computes the references on the host CPU (FP32
and BF16 passes of the 38B model) and compiles the graphs, which takes longer
than the vLLM and compiler default timeouts, so the test raises them
(``_COMPILE_TIMEOUTS``) unless they are set.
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
# SKYWORK_R1V_CHECKPOINT_PATH, the test downloads this revision and serves the
# local snapshot.
REVISION = "363f7c8e12c537b1ef468193597f9e58f998eab9"
assert REVISION == _reference.REVISION

# The golden cache namespace of the CPU reference, with the prompts tokenized
# by ``load_tokenizer`` (the byte-level ``tokenizer.json`` and BOS). The cache
# key holds the prompt text, not the token ids, so the tokenization is part of
# this name.
GOLDEN_VARIANT = "skywork_r1v_qwen2_text_and_vision_reference_bytelevel_bos"

# The vLLM tokenizer mode of src/tokenizer.py, as in the serve command.
TOKENIZER_MODE = "skywork_r1v"

# Text decoder: 40 Q heads and 8 KV heads. TP 8 gives each rank 5 Q heads and
# 1 KV head. Vision encoder: 25 heads, padded to 32 at encoder TP 8, so each
# rank holds 4 head slots.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree. vLLM Neuron 0.32 defaults to 1, where a rank has 12 GiB of
# HBM. The BF16 weights are about 77 GB, about 9.6 GB per rank at TP 8 with
# the encoder sharded, which leaves little room at LNC 1, so the test sets
# LNC 2 (24 GiB of HBM per rank).
LOGICAL_NC_CONFIG = 2

# The model length of both cases.
MAX_MODEL_LEN = 2048
# One prefill step holds a whole prompt, so segmented prefill stays off.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN

# The vision encoder runs one 448x448 tile (32 x 32 patches) in one attention
# block, and one tile per request.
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
# The image prompt. ``<image>`` marks the picture of make_image().
IMAGE_PROMPT = "<image>\nThe picture shows"

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a
# real correctness bug and must not be widened to hide it. The per-K upper
# bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The first start compiles the 64-layer text graphs and the 45-layer encoder
# graph, and the references run first. vLLM's defaults (600 s for the engine
# start, 600 s for the compile of one graph, 300 s for one model execution)
# are too short for that.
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
    """Run torch on one thread in this process, and vLLM's threads too.

    vLLM forks the engine core from this process. A forked child hangs in its
    first multi-threaded torch op once the parent has run one (GNU OpenMP does
    not survive a fork), and the engine core runs such an op at startup: it
    processes a dummy image to size its encoder budget, on ``OMP_NUM_THREADS``
    threads. vLLM's front end processes each request image in this process on
    ``OMP_NUM_THREADS`` threads too, and the Neuron platform sets the variable
    (to at most 8) when it is unset. So the batch-4 engine would hang after the
    batch-1 requests unless the variable is 1. The Neuron workers set it to 1
    themselves. Both settings are restored after the test.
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

    The child starts its own OpenMP threads, and this process starts none, so
    the engine core that vLLM forks later does not hang (``_single_cpu_thread``).
    The child saves the result with ``torch.save`` to a temporary file, and
    this process loads it.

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

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``SkyworkR1VChatModel`` class, which has no
    ``from_configs``.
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

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The tokenizer has fewer ids than the 152064 rows of the LM head,
    so each step would return rows of different lengths. This function
    requests all ``vocab_size`` ids and builds each row with that length, the
    width of the reference. An id above the tokenizer has no token text, so
    the request skips the detokenization (``detokenize=False``). The function
    always decodes ``output_length`` tokens (``ignore_eos``), as the reference
    does.

    For the image prompt it sends the prompt ids with the one ``<image>``
    placeholder and the picture; vLLM expands the placeholder again, and the
    function checks that the expanded ids are the reference ids. A teacher
    forced re-entry appends tokens after the prompt, and the function sends
    them after the placeholder ids.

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
# own graphs, so the list stays short.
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
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["llm_config"]["vocab_size"]
    # The byte-level tokenizer.json with BOS, not AutoTokenizer (see the
    # module docstring).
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
    #     and deterministic, so a rerun compares the same token sequence.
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
