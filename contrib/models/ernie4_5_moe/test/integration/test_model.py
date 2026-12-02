# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the contrib ERNIE 4.5 MoE model on Neuron.

The test serves ``baidu/ERNIE-4.5-21B-A3B-PT`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits against a
HuggingFace golden reference, in the shape of the contrib template.

Scope
-----
* One trn2.48xlarge, TP 4 at LNC 2 (8 physical NeuronCores). ERNIE-4.5-21B-A3B
  has 20 Q heads and 4 KV heads, so TP 4 gives 5 Q heads and 1 KV head per
  rank, and the 1536-wide expert MLPs split into 384 columns per rank. The
  BF16 weights are about 11 GB per rank at TP 4, which does not fit in the
  12 GiB of HBM per rank at LNC 1, so the test sets ``logical_nc_config`` to 2
  (24 GiB per rank).
* A model length of 4,096 tokens, at batch 1 and batch 4.
  ``max_num_batched_tokens`` equals the model length, so each prompt prefills
  in one step.
* Two short prompts and 16 decoded tokens for each prompt, with the template
  tolerance map except K5, which is 0.04 (the comment in ``TOL_MAP`` gives the
  measured reason). ERNIE 4.5 MoE has full causal attention with RoPE and no
  sliding window, ALiBi or chunked attention, so the test has no long-prompt
  case. Logit accuracy at longer prompts is untested.

The test asserts ``result.passed``. It is true when every prompt passes its
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio
(``agg_sigma_ratio``) is at most 1.0, or when the aggregate Bhattacharyya
check (``agg_bc``) passes.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py`` and
registers the class with vLLM's ``ModelRegistry`` before it builds the engine
(Option 1 of ``contrib/README.md``, "How do I register a custom model with
vLLM?"). The engine core and the workers inherit the registration because
they are forked from this process. vLLM also ships an
``Ernie4_5_MoeForCausalLM``, so a spawned child would build vLLM's class
instead. The test therefore fails early with an explanation unless
``VLLM_WORKER_MULTIPROC_METHOD`` is unset or ``fork``.

Running
-------
Serving the model needs Neuron hardware (8 physical NeuronCores). The first
run computes the HuggingFace references on the host CPU and compiles the
Neuron graphs, so raise the engine-start and compile time limits::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
        pytest contrib/models/ernie4_5_moe/test/integration/test_model.py \
        -v -s --timeout=14400

Set ``ERNIE45_MOE_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 44 GB) from the
Hugging Face Hub.
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ernie4_5_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Ernie4_5_MoeForCausalLM"

MODEL_ID = "baidu/ERNIE-4.5-21B-A3B-PT"
# The HF revision that the tests and the README pin.
REVISION = "87db95487941cb39592ee0abca3b9155a6d19c5c"
# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "ERNIE45_MOE_CHECKPOINT_DIR"
# Namespaces the cached HF goldens by the checkpoint revision.
GOLDEN_VARIANT = f"rev_{REVISION[:12]}"

# One trn2.48xlarge, TP 4 at LNC 2: 20 Q heads and 4 KV heads, so each rank
# has 5 Q heads and 1 KV head.
TENSOR_PARALLEL_SIZE = 4
LOGICAL_NC_CONFIG = 2

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of both cases.
CONTEXT_LENGTH = 4096

# The prompts to validate. The HF reference logits come from these same
# prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The template tolerance map with one change: K5 is 0.04 (the template uses
# 0.03). The argmax (divergence) lower bound stays at the strict 1e-5 on every
# key: a nonzero divergence is a real correctness bug and must not be widened
# to hide it.
TOL_MAP = {
    # K5 is 0.04 on trn2 at TP 4 and LNC 2 (vLLM Neuron 0.32.0.1.3.0). One
    # early token of the second prompt, generated token 1, is numerically
    # sensitive: the CPU BF16 reference is itself 0.0391 (L-inf) from FP32
    # there, while the Neuron logits are 0.0079 (batch 1) and 0.0083 (batch 4)
    # from FP32. The measured K5 error against the BF16 reference at that token
    # is 0.0332 at batch 1 and 0.0388 at batch 4. Every other token of that
    # prompt is within K5 0.03, and the worst K5 of the first prompt is 0.0107
    # (batch 1) and 0.0104 (batch 4). No token diverges in argmax, and K50,
    # K1000 and All are within the template bounds, so they are unchanged.
    "5": (1e-5, 0.04),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Deterministic results across runs.
torch.manual_seed(42)


def _checkpoint_path() -> str:
    """Return a local directory that holds the pinned checkpoint revision."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
    )


def _require_fork_start_method() -> None:
    """Fail unless vLLM's child processes inherit this process's registry.

    The registration below reaches the engine core and the workers only when
    they are forks of this process. vLLM ships its own
    ``Ernie4_5_MoeForCausalLM``, so a spawned child would resolve vLLM's class,
    which has no ``from_configs``, and fail with an error that does not name
    the cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"This test registers {ARCHITECTURE!r} in this process, which reaches "
            f"vLLM's child processes only with the fork start method. "
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. Unset it, or install the "
            f"folder (pip install -e contrib/models/ernie4_5_moe) and serve the "
            f"model."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.

    * That helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back. The ERNIE 4.5 tokenizer has
      100,295 base ids and the model scores 103,424, so a row can miss ids or
      change width from one step to the next. This function requests all
      ``vocab_size`` ids and builds every row with that width, the width of
      the HF reference.
    * The HF reference decodes exactly ``output_length`` tokens and does not
      stop at the end-of-text token. This function sets ``ignore_eos=True``,
      so that vLLM also returns ``output_length`` tokens for each prompt.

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
            logprobs=vocab_size,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM returned {len(completion.token_ids)} tokens, expected "
                f"{output_length}."
            )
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


# TP 4 at LNC 2 with the 4,096-token model length, at batch 1 and at batch 4.
# Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, CONTEXT_LENGTH),
        (4, CONTEXT_LENGTH),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve ERNIE 4.5 MoE through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()

    # Register the contrib architecture before the engine builds the model.
    # This replaces vLLM's own entry for the same architecture string.
    #
    # Pass the class object, not the ``"module:Class"`` string form: vLLM
    # inspects a string registration by importing it in a fresh interpreter,
    # which cannot import a module that ``_local_src`` loaded from a file
    # location. A class object is inspected in this process instead.
    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))

    model_path = _checkpoint_path()

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # The checkpoint stores BF16 weights (the router weight in FP32), so the
    # same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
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
    # The two bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=model_path,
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
