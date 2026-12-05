# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the contrib Step-3.7-Flash text model on Neuron.

The test serves ``stepfun-ai/Step-3.7-Flash`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits against a
HuggingFace golden reference, in the shape of the contrib template. The
model is the text decoder of the checkpoint; the vision tower is not loaded,
and the prompts are text only.

Scope
-----
* One trn2.48xlarge, TP 64 at LNC 2 (all 64 logical NeuronCores). The model
  splits the 64 ranks into 16 replicas of a 4-rank attention sub-group: each
  rank holds 16 (full layers) or 24 (sliding layers) Q heads and 2 KV heads,
  and 18 of the 288 routed experts with the expert intermediate size split 4
  ways. LNC 2 gives each rank 24 GiB of HBM.
* A 2,048-token model length at batch 1 and batch 4. ``max_num_batched_tokens``
  equals the model length, so each prompt prefills in one step.
* Three prompts: two short prompts and one prompt of 650 to 800 tokens. Only
  the long prompt crosses the 512-token sliding window of 33 of the 45 layers,
  in the prefill and in every decode step. Logit accuracy at longer prompts
  is untested. The test checks the long prompt's token count and that every
  prompt decodes back to its text with the checkpoint's ``tokenizer.json``.
* 16 decoded tokens for each prompt and the template tolerance map.

The test asserts ``result.passed``, which is true when every prompt passes its
two-way check against ``TOL_MAP``, or when the aggregate sigma ratio
(``agg_sigma_ratio``) is at most 1.0, or when the aggregate Bhattacharyya
check (``agg_bc``) passes.

HF reference
------------
transformers has the Step-3.7-Flash model (``Step3p7TextModel`` for the text
path), and the remote code of the checkpoint is not used for the reference.
``Step3p7Reference`` (``test/helpers/reference.py``) builds the text model with
eager attention on CPU from the ``text_config`` of the checkpoint, loads the
checkpoint into it, and adds the untied ``lm_head``. The router weight and
bias stay in FP32 in the BF16 pass too, as the checkpoint's ``need_fp32_gate``
specifies. The FP32 pass needs about 790 GB of host memory, and the BF16 pass
runs after it frees that memory.

Registering the model
---------------------
The test loads the factory from this folder's ``src/`` through
``test/_local_src.py`` and registers it with vLLM's ``ModelRegistry`` before it
builds the engine (Option 1 of ``contrib/README.md``, "How do I register a
custom model with vLLM?"). The engine core and the workers inherit the
registration because they are forked from this process; vLLM ships its own
multimodal ``Step3p7ForConditionalGeneration``, so a spawned child would build
vLLM's class instead. The test therefore fails early unless
``VLLM_WORKER_MULTIPROC_METHOD`` is unset or ``fork``.

The engine reads the checkpoint's config class (remote code), so the test
passes ``trust_remote_code=True``. The modeling code of the checkpoint is not
used.

Running
-------
The first run computes the HF reference on CPU and compiles the Neuron graphs,
so raise the engine-start, compile and first-step time limits::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \\
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \\
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \\
        pytest contrib/models/step3p7/test/integration/test_model.py \\
        -v -s --timeout=28800

Set ``STEP3P7_CHECKPOINT_DIR`` to a local snapshot of the pinned revision;
without it, the test downloads that revision (about 403 GB) from the Hub.
"""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

_LOADER = importlib.util.spec_from_file_location(
    "contrib_step3p7_local_src",
    Path(__file__).resolve().parents[1] / "_local_src.py",
)
_local_src = importlib.util.module_from_spec(_LOADER)
_LOADER.loader.exec_module(_local_src)

reference = _local_src.load_helper("reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Step3p7ForConditionalGeneration"

MODEL_ID = "stepfun-ai/Step-3.7-Flash"
# The HF revision that the tests and the README pin.
REVISION = "5f6244077ac62e04eec3f320501ff8c2b293373a"
# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "STEP3P7_CHECKPOINT_DIR"

# One trn2.48xlarge, TP 64 at LNC 2. The model splits TP 64 into 16 replicas
# of a 4-rank sub-group: 64 (full layers) or 96 (sliding layers) Q heads and
# 8 KV heads over 4 ranks give 16 or 24 Q heads and 2 KV heads per rank, and
# 288 / 16 = 18 experts per replica.
TENSOR_PARALLEL_SIZE = 64
LOGICAL_NC_CONFIG = 2

# The model length of both cases.
CONTEXT_LENGTH = 2048

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The sliding window of the checkpoint. The long prompt must be longer.
SLIDING_WINDOW = 512
LONG_PROMPT_MIN_TOKENS = 650
LONG_PROMPT_MAX_TOKENS = 800

# A long prompt of plain prose. Its token count is checked against
# LONG_PROMPT_MIN_TOKENS and LONG_PROMPT_MAX_TOKENS with the checkpoint's
# tokenizer, so that it crosses the sliding window.
LONG_PROMPT = (
    "The canal left the river at a stone lock below the old town and climbed "
    "through the valley in a chain of nine locks. Each lock was a long chamber "
    "of cut stone with a pair of wooden gates at each end. When a boat came up "
    "the valley, the lock keeper closed the lower gates behind it and opened "
    "small sluices in the upper gates. Water from the higher level then ran "
    "into the chamber, and the boat rose slowly with it until the water inside "
    "the chamber stood level with the canal above. Then the keeper pushed the "
    "long balance beams of the upper gates, the gates swung open, and a horse "
    "on the towpath pulled the boat out of the chamber and on toward the next "
    "lock. A boat that came down the valley went through the same steps in the "
    "opposite order.\n\n"
    "The canal had no river of its own to fill it. Every boat that passed a "
    "lock took a chamber of water down the valley, so the engineers who built "
    "the canal dug a reservoir in the hills above the highest lock. In wet "
    "years the reservoir stayed full, and the boats passed day and night. In "
    "dry summers the water fell, and the company that ran the canal made the "
    "boats wait until several of them could share one filling of a chamber. The "
    "lock keepers measured the depth of the water each morning with a marked "
    "pole and wrote the number in a book that the company inspector read once a "
    "month.\n\n"
    "Most of the boats carried coal from the mines in the north and limestone "
    "from the quarries on the hills. The coal went to the forges and the brick "
    "kilns of the town, and the limestone went to the kilns that burned it into "
    "lime for the fields and for mortar. On the way back the boats carried "
    "grain, timber, salt and iron goods. A loaded boat drew almost four feet of "
    "water, so the canal had to be dredged every winter, when traffic was "
    "light. The dredging crews used a flat barge with a bucket on a long arm, "
    "and they loaded the mud onto carts that took it to the fields beside the "
    "canal.\n\n"
    "The families who worked the boats often lived on them. A boat had one "
    "small cabin at the stern with a stove, a bench that was also a bed, and "
    "painted cupboards for food and clothes. Children learned to lead the horse "
    "along the towpath and to work the gates as soon as they were strong enough "
    "to push a balance beam. At night the boats tied up near the locks or "
    "beside the inns along the canal, where the horses could be fed and "
    "stabled. Some families worked the same route for three generations and "
    "knew every bridge, every lock and every keeper on the way.\n\n"
    "The canal lost most of its trade when the railway reached the valley. A "
    "train could carry coal faster and in larger loads, and it did not stop in "
    "a dry summer or a frozen winter. The company lowered its tolls, but the "
    "boats left the canal one by one. In the end only a few boats carried stone "
    "to the kilns, and then they stopped too. The locks fell into disrepair, "
    "the gates rotted, and reeds grew across the water.\n\n"
    "Many years later a group of volunteers began to restore the canal. They "
    "cleared the reeds, rebuilt the walls of the chambers, and made new gates "
    "from oak in the old pattern. Today small boats travel the whole length of "
    "the canal again, and visitors can walk the towpath from the river to the "
    "reservoir.\n\n"
    "Question: Explain how a boat climbed through a lock, and why the canal "
    "needed a reservoir.\n"
    "Answer:"
)

# The prompts to validate. The HF reference logits come from these same
# prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
    LONG_PROMPT,
]

# The template tolerance map. The argmax (divergence) lower bound stays at the
# strict 1e-5: a nonzero divergence is a real correctness bug and must not be
# widened to hide it.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The golden cache key of this reference (transformers text model with eager
# attention, FP32 router). It keeps these goldens apart from the default loader.
GOLDEN_VARIANT = "transformers-step3p7-text-eager-fp32-router"

# Deterministic results across runs.
torch.manual_seed(42)


def _checkpoint_path() -> str:
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def _require_fork_start_method() -> None:
    """Fail unless the engine processes are forked from this process.

    The registration below reaches the engine core and the workers only when
    they are forks of this process. vLLM ships its own
    ``Step3p7ForConditionalGeneration``, so a spawned child would resolve that
    class, which has no ``from_configs``, and fail with an error that does not
    name the cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which reaches the engine core "
            "and the workers only when they are forked from it. Unset the "
            "variable (the default is fork), or install the folder "
            "(pip install -e contrib/models/step3p7) and serve the model."
        )


def _check_prompts(tokenizer) -> None:
    """Check that every prompt round-trips and the long prompt's length."""
    for prompt in PROMPTS:
        ids = tokenizer(prompt)["input_ids"]
        assert tokenizer.decode(ids, skip_special_tokens=True) == prompt, (
            f"The tokenizer does not decode {prompt[:40]!r} back to its text."
        )
    ids = tokenizer([LONG_PROMPT], return_tensors="pt", padding=True)["input_ids"]
    n = ids.shape[1]
    assert LONG_PROMPT_MIN_TOKENS <= n <= LONG_PROMPT_MAX_TOKENS, (
        f"The long prompt has {n} tokens, outside "
        f"[{LONG_PROMPT_MIN_TOKENS}, {LONG_PROMPT_MAX_TOKENS}]."
    )
    assert n > SLIDING_WINDOW, (
        f"The long prompt has {n} tokens and does not cross the "
        f"{SLIDING_WINDOW}-token sliding window."
    )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a generate function whose logit rows have the model's width.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.

    * That helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back. The model scores 128,896 ids, and
      the tokenizer reports fewer, so a row would miss ids. This function
      requests all ``vocab_size`` ids and builds every row with that width,
      the width of the HF reference.
    * The HF reference decodes exactly ``output_length`` tokens and does not
      stop at an end-of-sequence token. This function sets ``ignore_eos=True``,
      so that vLLM also returns ``output_length`` tokens for each prompt.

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


# TP 64 at LNC 2 with the 2,048-token model length, at batch 1 and at batch 4.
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
    """Validate the Neuron logits against the HF reference for one case.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig, TokenizersBackend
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
    # The engine serves BF16, so the same-dtype reference is BF16. The
    # reference loader reads the text config from config.json itself; this
    # config gives the dtype of the reference and the vocabulary size.
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    model_config.torch_dtype = torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
    # The checkpoint's tokenizer_config.json names LlamaTokenizerFast. From a
    # local snapshot path, AutoTokenizer then builds a Llama tokenizer with a
    # Metaspace pre-tokenizer in place of the byte-level one in tokenizer.json,
    # and the prompts lose their spaces. TokenizersBackend loads tokenizer.json
    # as it is, as the vLLM engine does for this model type.
    tokenizer = TokenizersBackend.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        # The reference tokenizes one prompt per call, so the pad token does
        # not change the input ids.
        tokenizer.pad_token = tokenizer.eos_token
    _check_prompts(tokenizer)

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
        model_loader=reference.Step3p7Reference(),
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
    # trust_remote_code loads the checkpoint's config class. The two bucket
    # lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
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
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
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
