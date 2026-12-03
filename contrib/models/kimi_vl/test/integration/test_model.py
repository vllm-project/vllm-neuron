# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Kimi-VL contrib model, served through vLLM on Neuron.

The test serves the text decoder of ``moonshotai/Kimi-VL-A3B-Thinking-2506``
with the implementation in ``contrib/models/kimi_vl/src/`` and compares the
raw per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does. The prompts
are text only.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
from this folder through ``test/_local_src.py``. The registration replaces
vLLM's built-in ``KimiVLForConditionalGeneration`` entry, and it reaches the
engine-core and worker processes because the offline ``LLM(...)`` path starts
them with the ``fork`` start method. ``_require_fork_start_method`` stops the
test if ``VLLM_WORKER_MULTIPROC_METHOD`` selects another method.

Checkpoint
----------
``KIMI_VL_CHECKPOINT_PATH`` points at a local copy of the checkpoint. Without
it, the test downloads the pinned revision (``HF_REVISION`` in
``test/kimi_vl_test_utils.py``) from the HuggingFace Hub, about 33 GB. The
tokenizer is remote code, so the test passes ``trust_remote_code=True``.

Running
-------
The configuration runs on one trn2.48xlarge node at TP 16 and LNC 1:

    pytest contrib/models/kimi_vl/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
on the host CPU: ``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is
a BF16 pass teacher-forced along the FP32 greedy sequence. The reference is
the ``DeepseekV3ForCausalLM`` class of transformers (``reference_loader`` in
``test/kimi_vl_test_utils.py``), because the checkpoint's remote modeling code
does not import with transformers 5.17. ``_full_vocab_generate_fn`` wraps the
vLLM ``LLM`` so that it returns dense per-token logits, and
``multi_prompt_logit_validation`` compares the two. A case passes when every
prompt is within ``TOL_MAP`` and the 1-ULP argmax bound (the two-way check),
or when the aggregate ``agg_sigma_ratio`` is at most 1.0 or ``agg_bc`` passes.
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
    name = "contrib_kimi_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("kimi_vl_test_utils")

# Prompts to validate: two single sentences of 27 and 24 tokens. The HF
# reference logits come from these same prompts, so no expected text or logits
# are hard-coded here. The template prompts are not used: with this checkpoint
# the FP32 greedy continuation of "The color of the sky is" has near ties at
# decoded tokens 1 and 3 (top-2 logit gaps 0.12 and 0.04), and the BF16
# reference of the printing-press prompt is off FP32 at decoded token 14.
PROMPTS = [
    "The Sahara is the largest hot desert in the world, covering most of North "
    "Africa and stretching from the Atlantic Ocean to the Red Sea.",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a real
# correctness bug and must not be widened to hide it. The per-K upper bounds
# bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# One trn2.48xlarge node at TP 16 (``TP_SIZE`` in test/kimi_vl_test_utils.py)
# and LNC 1.
TENSOR_PARALLEL_SIZE = utils.TP_SIZE
LOGICAL_NC_CONFIG = 1

# The prefill step: the token budget of one step, the one prefill bucket and
# the one segment size of segmented prefill.
PREFILL_CHUNK = 1024

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Stop unless the engine processes inherit the registration by fork."""
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method}: the in-process registration "
            "reaches the engine core and the workers only through fork. Unset the "
            "variable, or install the folder (pip install -e contrib/models/kimi_vl)."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    The class object is passed rather than the ``"module:Class"`` string form,
    because vLLM imports a string registration in a fresh interpreter, which
    cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().KimiVLForConditionalGeneration
    )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn``, except that each
    row has the model's ``vocab_size`` (163,840) instead of
    ``tokenizer.vocab_size``: the Kimi-VL tokenizer reports 163,842 ids
    (163,584 base tokens and 258 reserved special tokens), which would make the
    rows wider than the HF reference rows.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``text_config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0, max_tokens=output_length, logprobs=vocab_size
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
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


# The (batch_size, seq_len) pairs. Batch 4 runs four copies of each prompt
# (``replicate_to_batch_size``). Each pair compiles its own graphs.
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

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    checkpoint = utils.resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint stores BF16 weights, so the same-dtype reference
    # is BF16. model_config is the DeepseekV3Config of the text_config.
    model_config = utils.reference_config(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision and on the reference loader.
    cached_goldens = get_cached_reference_goldens(
        model_id=utils.MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"transformers-deepseek-v3-sdpa-rev-{utils.HF_REVISION[:12]}",
        model_loader=utils.reference_loader,
    )
    prompt_lengths = [len(prompt[0]) for prompt in cached_goldens["input_ids"]]
    print(f"Prompt lengths: {prompt_lengths}")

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
    # Prefill runs in steps of PREFILL_CHUNK tokens with segmented prefill on
    # (kv_segment_size_buckets). The bucket lists pin compilation to the one
    # prefill shape and the one decode batch this case uses. logical_nc_config
    # overrides NEURON_LOGICAL_NC_CONFIG.
    llm = LLM(
        model=checkpoint,
        trust_remote_code=True,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=PREFILL_CHUNK,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [PREFILL_CHUNK],
                "kv_segment_size_buckets": [PREFILL_CHUNK],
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
