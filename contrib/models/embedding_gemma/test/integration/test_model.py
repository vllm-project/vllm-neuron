# SPDX-License-Identifier: Apache-2.0
"""Serve EmbeddingGemma through vLLM on Neuron and compare with Sentence Transformers.

Needs access to the gated checkpoint, and one Neuron device or
``VLLM_NEURON_CPU_MODE=1``. Install the folder first: its plugin entry point
registers the model in the engine process, which does not inherit a
registration from this process when vLLM starts it with ``spawn``.

    pip install sentence-transformers
    pip install -e contrib/models/embedding_gemma
    pytest contrib/models/embedding_gemma/test/integration/test_model.py -v -s
"""

import os
from importlib.metadata import entry_points

import pytest
import torch
import torch.nn.functional as F

MODEL = os.environ.get("EMBEDDING_GEMMA_CHECKPOINT", "google/embeddinggemma-300m")
MIN_COS = 0.99
SENTENCE = "Trainium serves embedding models through the vLLM pooling runner. "


@pytest.mark.integration
def test_embeddings_match_sentence_transformers() -> None:
    """Full and truncated embeddings, for inputs below and above the window."""
    import sentence_transformers

    plugins = {e.name for e in entry_points(group="vllm.general_plugins")}
    assert "embedding_gemma_neuron" in plugins, (
        "Run `pip install -e contrib/models/embedding_gemma` first."
    )
    from vllm import LLM, PoolingParams
    from vllm.inputs import TokensPrompt

    from vllm_neuron.accuracy.testing import assert_pooling_close_three_way

    # 257 tokens is the first length at which the sliding window cuts a key.
    texts = ["The sky is blue.", SENTENCE * 20, SENTENCE * 100]
    references = {}
    for dtype in (torch.float32, torch.bfloat16):
        reference = sentence_transformers.SentenceTransformer(
            MODEL, device="cpu", model_kwargs={"torch_dtype": dtype}
        )
        references[dtype] = torch.stack(
            [reference.encode(t, convert_to_tensor=True).float() for t in texts]
        )
    token_ids = [reference.tokenizer(t)["input_ids"] for t in texts]
    assert len(token_ids[0]) < 257 < len(token_ids[-1]) <= 2048

    llm = LLM(
        model=MODEL,
        runner="pooling",
        dtype="bfloat16",
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=1,
        enable_prefix_caching=False,
        hf_overrides={"matryoshka_dimensions": [768, 512, 256, 128]},
    )
    try:
        for dimensions in (768, 256):
            outputs = llm.embed(
                [TokensPrompt(prompt_token_ids=ids) for ids in token_ids],
                pooling_params=PoolingParams(dimensions=dimensions),
            )
            actual = torch.tensor([o.outputs.embedding for o in outputs])
            baseline, expected = (
                F.normalize(references[dtype][:, :dimensions], dim=-1)
                for dtype in (torch.float32, torch.bfloat16)
            )
            result = assert_pooling_close_three_way(
                baseline=baseline,
                expected=expected,
                actual=actual,
                task="embed",
                name=f"embedding_gemma/embed_{dimensions}",
                min_cos=MIN_COS,
            )
            print(f"dim {dimensions}: worst cos {result.min_tgt_cos:.6f}")
            assert result.passed
    finally:
        llm.llm_engine.engine_core.shutdown()
