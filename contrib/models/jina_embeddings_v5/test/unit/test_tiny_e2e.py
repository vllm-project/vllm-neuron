# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end test of the Jina Embeddings v5 model through vLLM, in CPU mode.

The test runs the vLLM pooling pipeline on CPU with a random-weight tiny
checkpoint of the architecture (``TINY_OVERRIDES`` in ``jina_v5_test_utils.py``):
architecture resolution to the factory of ``src/``, the factory checks, the
serving weight loader, one prefill step per input in a padded bucket (1-token
inputs included), the LAST pooling and the L2 normalization. The engine uses
the settings of the integration test (pooling runner, TP 2, prefix caching off,
the batched-token limit equal to the context length, sync scheduling), with a
smaller context and eager execution. The checkpoint's ``EuroBertModel`` on the
same weights is the reference, compared three ways as in the integration test.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
and the TP workers are forked from it, so the ``ModelRegistry`` registration
below is in effect everywhere the model is built.

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/jina_embeddings_v5/test/unit/test_tiny_e2e.py -v
"""

import os
import shutil

import pytest
import torch

from vllm_neuron import envs

from _local_src import src_package
from jina_v5_test_utils import (
    TINY_OVERRIDES,
    get_reference_files,
    hf_embeddings,
    make_tiny_checkpoint,
    random_token_ids,
)

ARCHITECTURE = "JinaEmbeddingsV5Model"
TENSOR_PARALLEL_SIZE = 2
MAX_MODEL_LEN = 128
MAX_NUM_SEQS = 4
MIN_COS = 0.99
VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
EOS_TOKEN_ID = TINY_OVERRIDES["eos_token_id"]
FIRST_REGULAR_TOKEN_ID = 4
# Three prefills of different lengths, then two 1-token inputs.
INPUT_LENGTHS = (100, 37, 5, 1, 1)

# The CPU-mode environment of this test:
# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process, so
#   the registration below is in effect there. The TP workers are still
#   separate processes, forked from this one.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NKI_SIMULATOR=1 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker
#   needs a concrete platform target.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

# vLLM's multiprocess executor gives each TP worker a 240 MiB shared-memory
# response queue in /dev/shm and refuses to start with less free space.
_MIN_SHM_FREE_BYTES = 256 << 20


@pytest.fixture(autouse=True, scope="module")
def _tiny_e2e_env():
    """Set the env vars of the CPU engine. Restore them at teardown."""
    assert envs.VLLM_NEURON_CPU_MODE, (
        "VLLM_NEURON_CPU_MODE is not set. Set VLLM_NEURON_CPU_MODE=1 to run "
        "the CPU tests."
    )
    free = shutil.disk_usage("/dev/shm").free
    assert free >= _MIN_SHM_FREE_BYTES, (
        f"/dev/shm has {free >> 20} MiB free; vLLM's TP 2 engine needs "
        f"{_MIN_SHM_FREE_BYTES >> 20} MiB. Start the container with "
        "--shm-size or --ipc=host."
    )
    old = {k: os.environ.get(k) for k in _ENV_OVERRIDES}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _save_tiny_tokenizer(model_dir: str) -> None:
    """Save a word-level tokenizer that covers the tiny vocabulary.

    vLLM loads a tokenizer at startup. The test sends token IDs, so the
    tokenizer only has to cover the vocabulary and the special tokens of the
    tiny config.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<mask>": 3}
    vocab.update({f"w{i}": i for i in range(FIRST_REGULAR_TOKEN_ID, VOCAB_SIZE)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
        mask_token="<mask>",
    )
    tokenizer.save_pretrained(model_dir)


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    model_dir = make_tiny_checkpoint(
        get_reference_files(),
        str(tmp_path_factory.mktemp("tiny_jina_v5_e2e")),
        num_key_value_heads=TINY_OVERRIDES["num_key_value_heads"],
    )
    _save_tiny_tokenizer(model_dir)
    return model_dir


def test_tiny_embeddings_match_hf(tiny_dir):
    from vllm import LLM, ModelRegistry
    from vllm.config import PoolerConfig
    from vllm.inputs import TokensPrompt

    from vllm_neuron.accuracy.testing import assert_pooling_close_three_way

    factory_cls = getattr(src_package(), ARCHITECTURE)
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    token_ids = [
        random_token_ids(seed, length, FIRST_REGULAR_TOKEN_ID, VOCAB_SIZE, EOS_TOKEN_ID)
        if length > 1
        else [FIRST_REGULAR_TOKEN_ID + 7 * seed]
        for seed, length in enumerate(INPUT_LENGTHS)
    ]

    llm = LLM(
        model=tiny_dir,
        runner="pooling",
        trust_remote_code=True,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        # CPU mode sizes the KV cache from host memory; cap it.
        num_gpu_blocks_override=64,
        pooler_config=PoolerConfig(seq_pooling_type="LAST", use_activation=True),
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [MAX_NUM_SEQS],
            }
        },
    )
    try:
        model_config = llm.llm_engine.model_config
        assert model_config.architecture == ARCHITECTURE
        assert model_config.runner_type == "pooling"
        outputs = llm.embed([TokensPrompt(prompt_token_ids=ids) for ids in token_ids])
    finally:
        llm.llm_engine.engine_core.shutdown()

    for out, ids in zip(outputs, token_ids):
        assert list(out.prompt_token_ids) == ids
    actual = torch.stack(
        [torch.tensor(out.outputs.embedding, dtype=torch.float32) for out in outputs]
    )
    assert actual.shape == (len(token_ids), TINY_OVERRIDES["hidden_size"])
    norms = actual.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3), norms.tolist()

    references = hf_embeddings(tiny_dir, token_ids)
    result = assert_pooling_close_three_way(
        baseline=references["fp32"],
        expected=references["bf16"],
        actual=actual,
        task="embed",
        name=f"jina_v5/tiny_e2e/tp{TENSOR_PARALLEL_SIZE}",
        min_cos=MIN_COS,
    )
    print(
        f"worst cos {result.min_tgt_cos:.6f} (floor {MIN_COS}), "
        f"BF16-HF worst cos {result.min_base_cos:.6f}"
    )
    assert result.passed
