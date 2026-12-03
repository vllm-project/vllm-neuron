# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the GLM-5.3-Flash text model, served through vLLM on Neuron.

The test serves the text model of ``zai-org/GLM-5.3-Flash`` with the
implementation in ``contrib/models/glm5_next/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does. The vision
tower and the MTP layer are not part of the implementation; the prompts are
text.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``.

The offline ``LLM(...)`` path starts the engine-core and worker processes with
the ``fork`` start method, so they inherit the populated ``ModelRegistry``.
``_require_fork_start_method`` fails the test if
``VLLM_WORKER_MULTIPROC_METHOD`` selects another method.

Checkpoint
----------
``GLM5_NEXT_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the test downloads that revision (``REVISION`` in
``test/glm5_next_test_utils.py``) from the HuggingFace Hub, about 330 GB.

Running
-------
TP 64 at LNC 2 on one trn2.48xlarge node (all 64 of its logical NeuronCores
at LNC 2). The first run compiles the Neuron graphs and computes the HF
reference on the host CPU (the FP32 model needs about 1.25 TB of host memory
and the BF16 model about 630 GB, one after the other), so raise the time
limits:

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \\
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \\
        pytest contrib/models/glm5_next/test/integration/test_model.py \\
        -v -s --timeout=36000 > /tmp/test_output.txt 2>&1

``VLLM_NEURON_GOLDEN_CACHE_DIR`` keeps the reference logits between runs.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``model_loader`` builds the
transformers ``Glm5NextTextModel`` and the LM head from the checkpoint
(``load_text_reference``): the FP8 weights dequantized with their block
scales, without the vision tower and the MTP layer, with the HF sparse
attention indexer; ``golden_variant`` keys the cache on that loader and the
pinned revision. ``multi_prompt_logit_validation`` compares the vLLM logits
with the two references. ``result.passed`` is true when every prompt passes
the two-way check (no argmax divergence beyond 1 BF16 ULP and every top-K
error within ``TOL_MAP``), or when an aggregate three-way check passes. Only
the positions of the two short prompts and their 16 decoded tokens are
checked.

The tokenizer reports a base vocabulary of 154,820 ids and the model scores
154,880, so ``_full_vocab_generate_fn`` requests the logits of every model id
for each row. The engine starts with ``skip_tokenizer_init=True``: the prompts
reach it as token ids.
"""

import os

import pytest
import torch

from _local_src import src_package
from glm5_next_test_utils import (
    ARCHITECTURE,
    DEVICE_TP,
    MODEL_ID,
    REVISION,
    load_text_reference,
    resolve_checkpoint,
)

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The BF16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug and must
# not be widened to hide it. The per-K upper bounds bound the allowed top-K
# logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# TP 64 on one trn2.48xlarge node. 64 MLA heads and 64 KDA heads: TP 64 gives
# 1 of each on each rank, with a copy of the 512-wide MLA latent. The 288
# routed experts form 32 groups of 9 experts, and the 2 ranks of a group split
# the expert intermediate dim of 2048. About 10 GB of BF16 weights on each
# rank.
TENSOR_PARALLEL_SIZE = DEVICE_TP

# The Logical NeuronCore degree. LNC 2 gives each rank 24 GiB of HBM; the
# vLLM Neuron 0.32 default (LNC 1) gives 12 GiB, and 64 ranks then take half
# of the node. The test sets the degree explicitly.
LOGICAL_NC_CONFIG = 2

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Stop unless the engine processes inherit the registration by fork."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, and the registration reaches "
            "the engine core and the workers only when they are forked from "
            "it. Unset the variable (the default is fork), or install the "
            "folder (pip install -e contrib/models/glm5_next)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    This replaces vLLM's own class for the architecture string.
    """
    from vllm import ModelRegistry

    package = src_package()
    ModelRegistry.register_model(ARCHITECTURE, getattr(package, ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.

    * That helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back. The tokenizer has 154,820 base
      ids, and the model scores 154,880, so the rows can miss ids or change
      width from one step to the next. This function requests all
      ``vocab_size`` ids and builds every row with that width, the width of
      the HF reference.
    * The HF reference decodes exactly ``output_length`` tokens and does not
      stop at an end-of-text token. This function sets ``ignore_eos=True``,
      so that vLLM also returns ``output_length`` tokens for each prompt.

    ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not change.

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
            detokenize=False,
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


# Batch 1 and batch 4 (four copies of each prompt) at a 2,048-token model
# length, the index_topk limit of the factory. Each pair compiles its own
# graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    model_path = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores FP8 and BF16 weights with a BF16 compute
    # dtype, and the engine serves BF16, so the same-dtype reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is
    # what the reference model loads from. ``golden_variant`` keys the cache on
    # the text-model loader and the pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        model_loader=load_text_reference,
        golden_variant=f"text-model-fp8-dequant-rev-{REVISION[:12]}",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    print(f"Prompt lengths: {[len(prompt[0]) for prompt in prompts_input_ids]}")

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
    # Model-specific:
    #   * hf_overrides clears the checkpoint's FP8 quantization_config: the
    #     model dequantizes the FP8 blocks itself, and vLLM Neuron 0.32.0.1.3.0
    #     does not accept the checkpoint's quantization method.
    #   * max_num_batched_tokens equals seq_len, so each prompt prefills in one
    #     step. The recurrent state does not support prefix caching. The
    #     platform sets the KV block size so that an attention page holds a
    #     recurrent state page.
    #   * The two bucket lists pin compilation to the one prefill shape and the
    #     one decode batch this case uses. logical_nc_config overrides
    #     NEURON_LOGICAL_NC_CONFIG.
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
        skip_tokenizer_init=True,
        hf_overrides={"quantization_config": None},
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
            llm, OUTPUT_LENGTH, model_config.get_text_config().vocab_size
        )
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
