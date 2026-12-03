# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the LLaVA-1.5 contrib model, served through vLLM on Neuron.

The test serves ``llava-hf/llava-1.5-7b-hf`` with the implementation in
``contrib/models/llava/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

The prompts are text only. The engine runs with the encoder config of the
README, so it builds, compiles and warms up the vision encoder, but no image
goes through it in this test. The CPU unit tests compare the image path with
HF on a tiny random checkpoint.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM ships its own
``LlavaForConditionalGeneration``, and this registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set
to another method. If this folder is also installed
(``pip install -e contrib/models/llava``), its plugin entry point registers the
same implementation in every process.

Checkpoint
----------
``LLAVA_CHECKPOINT_PATH`` points at a local copy of the checkpoint. Without
it, the test downloads the pinned revision (``HF_REVISION``) from the
HuggingFace hub, about 14 GB.

CPU threads
-----------
vLLM forks the engine core from the test process. Torch runs its CPU threads
on GNU OpenMP, which does not survive a fork: after the parent has run a torch
op on more than one thread, a forked child that runs one waits forever for
threads that the fork did not copy. When the engine core builds its scheduler,
it processes a dummy image of the largest size through the HF processor to
size its encoder budget, on ``OMP_NUM_THREADS`` threads. So the test process
runs torch on one thread and sets ``OMP_NUM_THREADS=1`` for vLLM's own threads
(``_single_cpu_thread``), and the reference runs in a forked child with the
default thread count (``_run_in_forked_child``).

Running
-------
The engine runs at TP 16 and LNC 1 (``logical_nc_config`` 1), so it uses 16
logical NeuronCores, which are 16 physical NeuronCores, of one trn2.48xlarge.
Run the test in its own pytest process, so that no earlier test has run torch
on several threads in the process that vLLM forks:

    VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/llava/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. Its ``compute_fn``
(``_make_compute_fn``) runs the plugin's default
``generate_three_way_reference_logits`` in a forked child, so the goldens and
their cache key are those of the default path. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits of every
vocabulary id, and ``multi_prompt_logit_validation`` compares the three. The
test asserts ``result.passed``, which is true when every prompt passes the
two-way check against ``TOL_MAP`` and the argmax bound, or when the aggregate
sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
"""

import os

import pytest
import torch
from _local_src import src_package
from llava_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    NUM_IMAGE_TOKENS,
    resolve_checkpoint,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax
# (divergence) lower bound stays strict at 1e-5 — a nonzero divergence is a
# real correctness bug and must not be widened to hide it. The per-K upper
# bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Single-node TP. 32 Q heads and 32 KV heads: TP 16 gives 2 Q heads and 2 KV
# heads on each rank. The vision encoder runs at encoder TP 1 and encoder DP
# 16 (the defaults for the 16 ranks).
TENSOR_PARALLEL_SIZE = 16

# The LNC degree, set explicitly. It is the 0.32.0.1.3.0 default. At LNC 1 a
# rank has 12 GiB of HBM; llava-1.5-7b-hf has about 0.9 GB of BF16 weights per
# rank at TP 16.
LOGICAL_NC_CONFIG = 1

# The encoder config of the README: one 576-token bucket, which holds one
# image, and one encoder attention block per image.
ENCODER_NEURON_CONFIG = {
    "num_encoder_input_buckets": [NUM_IMAGE_TOKENS],
    "encoder_attention_block_size": NUM_IMAGE_TOKENS,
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
    not survive a fork), and the engine core runs such an op when it builds
    its scheduler: it processes a dummy image of the largest size to size its
    encoder budget, on ``OMP_NUM_THREADS`` threads. The Neuron platform sets
    the variable (to at most 8) when it is unset, and the logit comparison
    runs torch ops in this process before the batch-4 engine forks its engine
    core. The Neuron workers set the variable to 1 themselves. Both settings
    are restored after the test.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(_REFERENCE_THREADS)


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


def _make_compute_fn(model_config):
    """Return the ``compute_fn`` of ``get_cached_reference_goldens``.

    It runs ``generate_three_way_reference_logits``, the function and the
    arguments of the default path of ``get_cached_reference_goldens``, in a
    forked child (``_run_in_forked_child``).

    Args:
        model_config: The HF config of the checkpoint, with ``torch_dtype``
            BF16.
    """
    from vllm_neuron.accuracy import generate_three_way_reference_logits

    def compute_fn(model_checkpoint, dtype, output_length, prompts, tokenizer):
        return _run_in_forked_child(
            lambda: generate_three_way_reference_logits(
                model_checkpoint,
                dtype,
                output_length,
                prompts,
                tokenizer,
                config=model_config,
            )
        )

    return compute_fn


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
            f"workers inherit that. Unset the variable, or set it to 'fork'."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three changes,
    all needed for this checkpoint:

    * The model scores 32,064 ids, but the tokenizer reports a base
      ``vocab_size`` of 32,000 (and 32,002 entries with ``<image>`` and
      ``<pad>``). The plugin helper requests ``tokenizer.vocab_size`` logprobs
      and sizes each row from the largest id it gets back, so the rows would
      get different lengths. This function requests all ``vocab_size`` ids of
      the model config and builds each row with that width, the width of the
      HF reference.
    * ``detokenize=False``: vLLM would otherwise decode every one of the
      32,064 logprob ids to a string at each step, including the 62 ids that
      have no token in the tokenizer. The comparison reads only the logits.
    * ``ignore_eos=True``: the HF reference decodes exactly ``output_length``
      tokens, so the vLLM run must not stop early on an end-of-sequence token.

    ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not change.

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
            detokenize=False,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.logprobs) == output_length, (
                f"Got {len(completion.logprobs)} logprob steps, expected "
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


# The (batch_size, seq_len) pairs: batch 1 and batch 4 at a 2048-token model
# length. Batch 4 runs each prompt as four sequences. Each pair compiles its
# own graphs.
@pytest.mark.integration
@pytest.mark.usefixtures("_single_cpu_thread")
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
        batch_size: Number of sequences in one batch. Each prompt runs as
            ``batch_size`` identical sequences.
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
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The reference is the transformers built-in
    # LlavaForConditionalGeneration, run on the text prompts. The checkpoint
    # stores FP16 weights and the engine serves BF16, so the same-dtype
    # reference must be BF16. The tokenizer adds the BOS token <s>, as a
    # /v1/completions request does.
    model_config = AutoConfig.from_pretrained(checkpoint)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # pinned revision. ``compute_fn`` runs the default reference in a forked
    # child, and it is not part of the cache key.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        compute_fn=_make_compute_fn(model_config),
        golden_variant=f"rev-{HF_REVISION[:12]}",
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
    # max_num_batched_tokens equals the model length, so a whole prompt
    # prefills in one step and segmented prefill stays off (the factory
    # rejects anything else). The two bucket lists pin compilation to the one
    # shape this case uses. logical_nc_config sets the LNC degree of the engine
    # and its workers. encoder_neuron_config builds the vision encoder, as the
    # README serve command does.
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
        limit_mm_per_prompt={"image": 1},
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
            "encoder_neuron_config": ENCODER_NEURON_CONFIG,
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.text_config.vocab_size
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
