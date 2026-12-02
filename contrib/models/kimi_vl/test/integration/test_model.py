# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Kimi-VL contrib model, served through vLLM on Neuron.

The test serves the text decoder of ``moonshotai/Kimi-VL-A3B-Thinking-2506``
with the implementation in ``contrib/models/kimi_vl/src/`` and compares the
raw per-token logits with a HuggingFace golden reference, in the shape of
``contrib/models/template/test/integration/test_model.py``. The prompts are
text only. This implementation has no vision encoder.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``, "How do I register a
custom model with vLLM?"). It loads the factory straight out of this folder,
through ``test/_local_src.py``. vLLM ships its own
``KimiVLForConditionalGeneration``, so the registration replaces the built-in
entry.

The registration reaches vLLM's engine-core and worker processes by
inheritance: the offline ``LLM(...)`` path starts them with the ``fork`` start
method, so they inherit this process's ``sys.modules`` and the populated
``ModelRegistry``. ``_require_fork_start_method`` stops the test if
``VLLM_WORKER_MULTIPROC_METHOD`` selects another method. If this folder is also
installed (``pip install -e contrib/models/kimi_vl``), its plugin entry point
registers the same implementation in every process.

Checkpoint
----------
``KIMI_VL_CHECKPOINT_PATH`` points at a local copy of the checkpoint. Without
it, the test downloads the config, tokenizer and safetensors files of the
pinned revision (``HF_REVISION`` in ``test/kimi_vl_test_utils.py``) from the
HuggingFace Hub, about 33 GB. The tokenizer is remote code, so the test passes
``trust_remote_code=True``. vLLM reads the ``kimi_vl`` config with its own
config class.

Running
-------
The configuration runs on one trn2.48xlarge node: TP 16 at LNC 1 uses 16 of
its 128 logical NeuronCores. The HF FP32 and BF16 references of the two
prompts run on the host CPU first, which takes a while:

    pytest contrib/models/kimi_vl/test/integration/test_model.py \\
        -v -s --timeout=14400 > /tmp/test_output.txt 2>&1

Scope
-----
The two prompts are single sentences, so the logits are checked at the first
few dozen positions only. The cases configure a 2048-token model length, but
positions past the prompt and its 16 decoded tokens are not checked by this
test. The decoder uses RoPE with full causal attention (no sliding window, no
ALiBi, no chunked attention), so no position boundary needs a long prompt.

Prefill runs in steps of at most ``PREFILL_CHUNK`` (1024) tokens with
segmented prefill on (``kv_segment_size_buckets``): each prefill step reads the
latent KV rows of the prompt from the paged cache. Each prompt of this test
fits in one step.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. The checkpoint's remote modeling
code does not import with transformers 5.17, so the reference is the
``DeepseekV3ForCausalLM`` class of transformers (``reference_loader`` in
``test/kimi_vl_test_utils.py``) with the ``language_model.*`` weights of the
checkpoint. ``_full_vocab_generate_fn`` wraps the vLLM ``LLM`` so that it
returns dense per-token logits of the model's 163,840 ids, and
``multi_prompt_logit_validation`` compares the two. ``result.passed`` is true
when every prompt passes the two-way check (no argmax divergence beyond 1 BF16
ULP and every top-K error within ``TOL_MAP``), or when an aggregate three-way
check passes (``agg_sigma_ratio`` at most 1.0, or ``agg_bc``). The test asserts
``result.passed``.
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

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here. They are
# the two single-sentence prompts of contrib/models/{granite,exaone4,seed_oss}
# (27 and 24 tokens with the pinned tokenizer). The pair "The color of the sky
# is" / "A short summary of the history of the printing press:" is not used.
# With this checkpoint the FP32 greedy continuation of the first has near ties
# at decoded tokens 1 and 3 (top-2 logit gaps 0.12 and 0.04, about two and
# under one BF16 step), so a BF16 run takes either token there. The BF16
# reference of the second is off FP32 at decoded token 14 (about 6x its error
# at the other tokens), and the two-way check against it failed in every
# measured BF16 run of the model, on Neuron and in CPU emulations of the TP 16
# numerics.
PROMPTS = [
    "The Amazon rainforest is the largest tropical rainforest in the world, "
    "spanning across nine countries and containing approximately ten percent "
    "of all species on Earth.",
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

# One trn2.48xlarge node at TP 16 (``TP_SIZE`` in test/kimi_vl_test_utils.py,
# which gives the head split) and LNC 1.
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

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        utils.ARCHITECTURE, _local_src.load().KimiVLForConditionalGeneration
    )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with one change.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    with that value. The Kimi-VL tokenizer reports 163,842 ids (163,584 base
    tokens and 258 reserved special tokens), and the model scores 163,840 ids,
    so the rows would be wider than the HF reference rows. This function
    requests all ``vocab_size`` ids and builds each row with that length, so a
    row has the same width as the HF reference. ``multi_prompt_logit_validation``
    and ``TOL_MAP`` do not change.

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
    # is BF16. model_config is the transformers DeepseekV3Config of the
    # checkpoint's text_config.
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
    # (kv_segment_size_buckets), so a prompt longer than one step reads the
    # cached tokens of its earlier steps. The bucket lists pin compilation to
    # the one prefill shape and the one decode batch this case uses.
    # logical_nc_config sets the LNC degree of the run, whatever
    # NEURON_LOGICAL_NC_CONFIG the environment holds.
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
