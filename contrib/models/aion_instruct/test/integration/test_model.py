# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Aion Instruct contrib model, served through vLLM on Neuron.

The test serves ``microsoft/Aion-1.0-Instruct-2.3B`` with the implementation
in ``contrib/models/aion_instruct/src/`` at TP 8 and LNC 1 on one
trn2.48xlarge and compares the raw per-token logits with a HuggingFace golden
reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Prompts
-------
Two short prompts and one long prompt of 2,688 to 2,944 tokens, built in this
file from fixed text and cut with the checkpoint's tokenizer (see
``_long_prompt``). 21 of the 28 layers attend to a 2,048-token window, so the
long prompt crosses the window in prefill and in every decode step. Its
question asks about the first lines of the prompt, which only the 7
full-attention layers reach from the last positions. ``max_num_batched_tokens``
equals the 4,096-token model length, so each prompt prefills in one step.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the config class of ``src/hf_config.py`` with ``AutoConfig`` and the
architecture with ``ModelRegistry.register_model`` before it builds the engine
(option 1 in ``contrib/README.md``). It loads both from this folder through
``test/_local_src.py``. vLLM's engine-core and worker processes inherit the
registration through the default ``fork`` start method, so the test stops
early when ``VLLM_WORKER_MULTIPROC_METHOD`` names another method. The engine
runs without ``trust_remote_code``.

Running
-------
``AION_INSTRUCT_CHECKPOINT_PATH`` points at a local copy of the pinned
revision. Without it, the test downloads ``HF_REVISION`` (about 4.6 GB) from
the HuggingFace Hub. The reference is the checkpoint's own
``AionInstructForCausalLM`` (``modeling_aion_instruct.py``, loaded with
``trust_remote_code``), run on the host CPU in FP32 and in BF16. The engine
uses 8 NeuronCores:

    pytest contrib/models/aion_instruct/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits over the
200,029 ids that the model scores, and ``multi_prompt_logit_validation``
compares the three. ``result.passed`` is true when every prompt passes the
two-way check (no argmax divergence and every top-K error within
``TOL_MAP``), or the aggregate sigma-ratio is at most 1.0, or the aggregate
Bhattacharyya check passes.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_aion_instruct_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("aion_instruct_test_utils")

ARCHITECTURE = utils.ARCHITECTURE
# microsoft/Aion-1.0-Instruct-2.3B at the pinned revision.
# AION_INSTRUCT_CHECKPOINT_PATH overrides the download with a local copy of the
# same revision.
MODEL_ID = utils.MODEL_ID
HF_REVISION = utils.HF_REVISION

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here. The long
# prompt is built by _long_prompt below.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# Model length of every case.
MAX_MODEL_LEN = 4096

# Sliding window of the sliding_attention layers (config.json).
SLIDING_WINDOW = 2048

# Token count of the long prompt, as the golden reference tokenizes it.
# ``_long_prompt`` aims at LONG_PROMPT_TARGET_TOKENS and the test checks the
# range. Every count in the range is past the 2,048-token window.
LONG_PROMPT_MIN_TOKENS = 2688
LONG_PROMPT_MAX_TOKENS = 2944
LONG_PROMPT_TARGET_TOKENS = 2816

# The bf16 dense-golden tolerance map of the template. The argmax (divergence)
# lower bound stays strict at 1e-5 - a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Single-node TP 8. 24 Q heads and 8 KV heads: TP 8 gives 3 Q heads and 1 KV
# head on each rank.
TENSOR_PARALLEL_SIZE = utils.DEVICE_TP

# LNC 1, the default of vLLM Neuron 0.32.0.1.3.0: each rank is one physical
# NeuronCore with 12 GiB of HBM, and holds about 0.63 GiB of BF16 weights.
# Set here so that an inherited NEURON_LOGICAL_NC_CONFIG does not change it.
LOGICAL_NC_CONFIG = 1

# The first run compiles the model; these limits leave margin for that
# compile. A value that is already set in the environment wins.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "1800",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1800",
}

# Deterministic results across runs.
torch.manual_seed(42)

# -----------------------------------------------------------------------------
# Fixed text of the long prompt
# -----------------------------------------------------------------------------

# A seed library ledger, then a question about its first entries. The answer
# is more than 2,048 tokens before the question, outside the window of the
# sliding layers.
_LEDGER_HEADER = (
    "The ledger below has one line for each packet of seeds in a community "
    "seed library. Each line gives the packet number, the plant, the shelf "
    "and the year the seeds were collected.\n\n"
)
_PLANTS = (
    "tomato",
    "bean",
    "pumpkin",
    "lettuce",
    "pepper",
    "sunflower",
    "carrot",
    "onion",
    "basil",
    "pea",
    "radish",
)
_LEDGER_LINES = 400
_LEDGER_QUESTION = (
    "\n\nQuestion: Which plant and which shelf belong to packets 2, 3 and 5?"
    "\nAnswer: Packet 2 holds"
)


def _ledger_text() -> str:
    lines = [
        f"Packet {i}: {_PLANTS[(5 * i) % len(_PLANTS)]} seeds on shelf "
        f"{(7 * i) % 23 + 1}, collected in {1990 + (3 * i) % 34}.\n"
        for i in range(1, _LEDGER_LINES + 1)
    ]
    return _LEDGER_HEADER + "".join(lines)


def _num_prompt_tokens(tokenizer, prompt: str) -> int:
    """Token count of ``prompt``, tokenized as the golden reference does."""
    ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
    return ids["input_ids"].shape[1]


def _long_prompt(tokenizer) -> str:
    """Return the long prompt, cut to about LONG_PROMPT_TARGET_TOKENS tokens.

    The cut is at a token boundary, then back to the end of the last whole
    ledger line, so the kept text ends with a whole line before the question.
    """
    num_special = len(tokenizer("")["input_ids"])
    num_question = len(
        tokenizer(_LEDGER_QUESTION, add_special_tokens=False)["input_ids"]
    )
    budget = LONG_PROMPT_TARGET_TOKENS - num_special - num_question
    body_ids = tokenizer(_ledger_text(), add_special_tokens=False)["input_ids"]
    assert len(body_ids) > budget, (
        f"The fixed text has {len(body_ids)} tokens, fewer than {budget}."
    )
    kept = tokenizer.decode(body_ids[:budget])
    prompt = kept[: kept.rfind("\n")].rstrip("\n") + _LEDGER_QUESTION
    n = _num_prompt_tokens(tokenizer, prompt)
    assert LONG_PROMPT_MIN_TOKENS <= n <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {n} tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    return prompt


def _require_fork_start_method() -> None:
    """Stop early unless vLLM starts its processes with ``fork``.

    The in-process registration reaches the engine core and the workers only
    by fork inheritance.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if method not in (None, "", "fork"):
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: the test registers the "
            f"model in this process, and only a forked engine core and forked "
            f"workers inherit that. Unset the variable, set it to 'fork', or "
            f"install this folder with pip install -e "
            f"contrib/models/aion_instruct."
        )


def _register_model() -> None:
    """Register the config class and the factory of ``src/`` with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    _local_src.load("hf_config").register_hf_config()
    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))


def _checkpoint() -> str:
    """Return a local directory with the checkpoint at the pinned revision."""
    return utils.resolve_checkpoint()


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn``, changed to
    request all ``vocab_size`` ids: the tokenizer's ``vocab_size`` is 200,019
    (it leaves out the added tokens), but the model scores 200,029 ids, and
    the rows must have the width of the HF reference. ``detokenize=False``
    skips turning the logprob ids into strings, and ``ignore_eos`` makes vLLM
    decode ``output_length`` tokens as the HF reference does.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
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
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM generated {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
            )
            assert completion.logprobs is not None, "vLLM returned no logprobs."
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) == vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
                    [lp.logprob for lp in logprob_dict.values()]
                )
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# The (batch_size, seq_len) pairs. Batch 1 and batch 4 run the same 3 prompts
# (batch 4 runs four copies of each prompt). Each pair compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, MAX_MODEL_LEN),
        (4, MAX_MODEL_LEN),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    for name, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(name, value)
    _require_fork_start_method()
    # Register first: the tokenizer and the engine then read config.json with
    # the config class of src/hf_config.py, without the checkpoint's code.
    _register_model()
    checkpoint = _checkpoint()

    # The reference is the checkpoint's own configuration and model classes.
    # They are loaded by name from the checkpoint directory, so the config
    # class that _register_model() gave AutoConfig does not replace them, and
    # init_hf_model builds the checkpoint's AionInstructForCausalLM from this
    # config. The checkpoint stores BF16 weights and the engine serves BF16.
    config_class, model_class = utils.checkpoint_classes(checkpoint)
    model_config = config_class.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    assert model_class.__name__ == ARCHITECTURE
    assert model_config.sliding_window == SLIDING_WINDOW
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = PROMPTS + [_long_prompt(tokenizer)]
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"aion_instruct-rev-{HF_REVISION}",
    )

    # These token ids are what vLLM receives. The last prompt is the long one.
    prompt_lengths = [len(prompt[0]) for prompt in cached_goldens["input_ids"]]
    print(f"Prompt lengths: {prompt_lengths}")
    assert LONG_PROMPT_MIN_TOKENS <= prompt_lengths[-1] <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {prompt_lengths[-1]} reference tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    assert prompt_lengths[-1] > SLIDING_WINDOW
    assert max(prompt_lengths) + OUTPUT_LENGTH <= seq_len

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
    # max_num_batched_tokens equals the model length, so a whole prompt is
    # prefilled in one step. The two bucket lists pin compilation to the one
    # prefill shape and the one decode batch that this case uses.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.vocab_size
        )
        prompts_input_ids = [
            [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
        ]
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
