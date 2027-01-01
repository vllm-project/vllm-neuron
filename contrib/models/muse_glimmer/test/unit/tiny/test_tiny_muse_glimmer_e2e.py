# SPDX-License-Identifier: Apache-2.0
"""Tiny E2E test for Muse-Glimmer: vLLM Neuron (CPU mode) vs HF transformers, greedy.

Random weights, real architecture: [local, local, local, global] layers, gated
attention, weight-less Q/K norm with qk_scale_factor, NoPE global layers,
centered norms, logit softcap. ``sliding_window=16`` with a 24-token prompt and
16 new tokens, so the window is crossed in both prefill and decode. The
checkpoint uses the real weight names (``model.language_model.*``,
``model.vision_tower.*``), so the weight mapping is covered too.

With random weights the top logits are nearly tied (gaps of ~0.01), so BF16
rounding alone can change the greedy token. The check is therefore near-greedy:
HF scores vLLM's tokens teacher-forced, and every token vLLM picked must be
within ``MARGIN`` of HF's best logit at that step. A random token is typically
0.3-0.6 below the best, so a wrong model or a wrong weight mapping fails.

Text only: a multimodal request needs a tokenizer and the transformers
processor, which the tiny checkpoint does not have. The vision tower is still
built and loaded.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/muse_glimmer/test/unit/tiny/test_tiny_muse_glimmer_e2e.py -v
"""

import importlib.metadata

import pytest
import torch
from transformers import AutoModelForImageTextToText
from transformers.models.muse_glimmer import MuseGlimmerConfig
from vllm import LLM, SamplingParams

# TP=2 workers are separate processes: they see the model only through the
# installed vllm.general_plugins entry point.
INSTALLED = any(
    ep.value.startswith("muse_glimmer_neuron")
    for ep in importlib.metadata.entry_points(group="vllm.general_plugins")
)

PROMPT = list(range(5, 29))  # 24 tokens > sliding_window
NEW_TOKENS = 16
MARGIN = 0.05  # logit units; see the module docstring


@pytest.fixture(scope="module")
def tiny_muse_glimmer_dir(tmp_path_factory):
    cfg = MuseGlimmerConfig(
        text_config=dict(
            num_hidden_layers=4,
            hidden_size=512,
            intermediate_size=1024,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            vocab_size=4096,
            sliding_window=16,
            max_position_embeddings=512,
            bos_token_id=1,
            eos_token_id=2,
        ),
        vision_config=dict(
            num_hidden_layers=2,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
        ),
        out_hidden_size=128 * 4,
        projector_hidden_size=256,
        image_token_id=4000,
        video_token_id=4001,
    )
    assert cfg.text_config.layer_types == ["sliding_attention"] * 3 + ["full_attention"]
    torch.manual_seed(0)
    hf = AutoModelForImageTextToText.from_config(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():  # norms near 0 / 1 so that every norm does something
        for name, prm in hf.named_parameters():
            if "layernorm" in name or name.endswith("norm.weight"):
                base = 0.0 if "layernorm" in name else 1.0
                prm.copy_(torch.randn_like(prm) * 0.1 + base)
    model_dir = tmp_path_factory.mktemp("tiny_muse_glimmer")
    hf.save_pretrained(str(model_dir))
    return str(model_dir), hf


def _hf_margins(hf, tokens):
    """HF's best logit minus HF's logit of each generated token (teacher-forced)."""
    with torch.no_grad():
        logits = hf(input_ids=torch.tensor([PROMPT + tokens])).logits[0].float()
    steps = logits[len(PROMPT) - 1 : len(PROMPT) - 1 + len(tokens)]
    picked = steps[torch.arange(len(tokens)), torch.tensor(tokens)]
    return (steps.max(dim=-1).values - picked).tolist()


@pytest.mark.parametrize("impl", ["reference", "optimized"])
@pytest.mark.parametrize(
    "tp_size,world_size",
    [
        pytest.param(1, 1, id="tp1"),
        pytest.param(
            2,
            2,
            id="tp2",
            marks=pytest.mark.skipif(
                not INSTALLED,
                reason="TP=2 workers need the installed entry point: "
                "pip install -e contrib/models/muse_glimmer",
            ),
        ),
    ],
)
def test_greedy_matches_hf(
    tiny_muse_glimmer_dir, tp_size, world_size, impl, monkeypatch
):
    """vLLM's greedy tokens are HF's best (within MARGIN) at every step.

    TP=2 covers sharded loading and collectives. ``world_size`` is the
    core-allocator parameter of the test suite. ``impl`` selects the reference
    or the optimized implementation (``MUSE_GLIMMER_IMPL``).
    """
    monkeypatch.setenv("MUSE_GLIMMER_IMPL", impl)
    if impl == "optimized":
        # The optimized path calls NKI kernels. Under the NKI CPU simulator
        # (nki 0.7 / 0.8), the qkv_proj kernel's pre-RoPE QK RMSNorm without RoPE
        # (the NoPE global layers) returns Q/K with RMS ~1.14 instead of 1.0,
        # so the tokens drift. On trn2 the same kernel call normalizes correctly
        # (RMS 1.000, max diff to torch 0.016 in bf16), so this is a simulator
        # difference. Check the torch fallbacks here; the kernels are checked
        # on Trainium.
        monkeypatch.setenv("NKI_SIMULATOR", "0")
    import muse_glimmer_neuron

    muse_glimmer_neuron.register()
    model_dir, hf = tiny_muse_glimmer_dir
    llm = LLM(
        model=model_dir,
        max_num_seqs=1,
        max_model_len=128,
        block_size=16,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        # vLLM makes 4 KV-cache groups (sliding-window and full layers):
        # 4 x (128 / 16) blocks for one sequence.
        num_gpu_blocks_override=64,
        limit_mm_per_prompt={"image": 0, "video": 0},
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [32, 128]}},
    )
    out = llm.generate(
        [{"prompt_token_ids": PROMPT}],
        SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True),
    )
    got = list(out[0].outputs[0].token_ids)
    assert len(got) == NEW_TOKENS
    margins = _hf_margins(hf, got)
    print(
        f"{impl} TP={tp_size}: tokens {got}, HF margins {[round(m, 4) for m in margins]}"
    )
    assert max(margins) <= MARGIN, (
        f"TP={tp_size}: a vLLM token is {max(margins):.3f} below HF's best logit "
        f"(margins {[round(m, 3) for m in margins]})"
    )


LONG_PROMPT = [5 + (i * 37) % 3900 for i in range(380)]


@pytest.mark.parametrize("trim", ["0", "256"])
def test_optimized_hybrid_off_window_trim(tiny_muse_glimmer_dir, trim, monkeypatch):
    """With --disable-hybrid-kv-cache-manager the runner does not trim the sliding-window
    table; ``MUSE_GLIMMER_SWA_MODEL_TRIM`` makes the optimized model trim it.

    max_model_len 512 at block 16 is a 32-block table. The window table is 8 blocks
    padded to 16 (256 tokens), so a 380-token prompt decodes with a trimmed table that
    starts at a non-zero block. Both settings must give HF's greedy tokens.
    """
    monkeypatch.setenv("MUSE_GLIMMER_IMPL", "optimized")
    monkeypatch.setenv("NKI_SIMULATOR", "0")
    monkeypatch.setenv("MUSE_GLIMMER_SWA_MODEL_TRIM", trim)
    import muse_glimmer_neuron

    muse_glimmer_neuron.register()
    model_dir, hf = tiny_muse_glimmer_dir
    llm = LLM(
        model=model_dir,
        max_num_seqs=1,
        max_model_len=512,
        block_size=16,
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        disable_hybrid_kv_cache_manager=True,
        num_gpu_blocks_override=64,
        limit_mm_per_prompt={"image": 0, "video": 0},
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 512]}},
    )
    out = llm.generate(
        [{"prompt_token_ids": LONG_PROMPT}],
        SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True),
    )
    got = list(out[0].outputs[0].token_ids)
    with torch.no_grad():
        logits = hf(input_ids=torch.tensor([LONG_PROMPT + got])).logits[0].float()
    steps = logits[len(LONG_PROMPT) - 1 : len(LONG_PROMPT) - 1 + len(got)]
    picked = steps[torch.arange(len(got)), torch.tensor(got)]
    margins = (steps.max(dim=-1).values - picked).tolist()
    print(f"trim={trim}: tokens {got}, HF margins {[round(m, 4) for m in margins]}")
    assert max(margins) <= MARGIN, (
        f"trim={trim}: margins {[round(m, 3) for m in margins]}"
    )
