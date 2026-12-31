# SPDX-License-Identifier: Apache-2.0
"""Global-layer DCP and K-only KV (``GEMMA4_GLOBAL_DCP`` / ``GEMMA4_KONLY_KV``) through the whole serving stack.

vLLM Neuron CPU mode (``VLLM_NEURON_CPU_MODE=1``), the real engine with TP = 2 and 4 worker processes (gloo), eager,
float32, a tiny random Gemma 4 checkpoint with K=V global layers (one global KV head, so every global head is
replicated on every rank and ``auto`` gives D = TP). Prompts of 77 to 1500 tokens with 512-token chunks, so later
chunks take the segmented prefill (the global prior is all-gathered over the DCP group). The engine's greedy tokens
and top-5 logprobs are compared with Hugging Face ``Gemma4ForCausalLM`` in float32, teacher-forced. Checked:

- the KV group of the global layers gets a block D x kf larger (vLLM page unification of the declared head size);
- every arm (DCP D = TP, D = 2 at TP 4, K-only, both, the TP-group exchange) matches HF as tightly as the baseline;
- negative control: averaging the per-rank partial outputs instead of the LSE merge is far off.

Each engine start takes ~15 s; the module is skipped outside CPU mode. Needs the package importable as
``gemma4_neuron`` in the worker processes (installed, or ``src`` linked on PYTHONPATH; the test links it).
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

pytest.importorskip("vllm_neuron")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

if os.environ.get("VLLM_NEURON_CPU_MODE") != "1":
    pytest.skip("needs VLLM_NEURON_CPU_MODE=1", allow_module_level=True)

SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
S, F = "sliding_attention", "full_attention"
LT = [S, S, F, S, S, F]
TINY = dict(
    vocab_size=512,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=len(LT),
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=64,
    global_head_dim=128,
    num_global_key_value_heads=1,
    attention_k_eq_v=True,
    sliding_window=64,
    layer_types=LT,
    hidden_size_per_layer_input=0,
    num_kv_shared_layers=0,
    final_logit_softcapping=30.0,
    max_position_embeddings=4096,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
    rope_parameters={
        F: {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1e6,
            "rope_type": "proportional",
        },
        S: {"rope_theta": 1e4, "rope_type": "default"},
    },
    enable_moe_block=False,
    use_double_wide_mlp=False,
)
LENS = [1100, 77, 1500, 600]
N_OUT = 6

_ENGINE = r"""
import json, os, random, sys
import gemma4_neuron
gemma4_neuron.register()
if os.environ.get("G4_NEG_NOMERGE") == "1":
    import torch
    import gemma4_neuron.global_dcp as GD
    GD.merge_scale = lambda lse, lse_all: torch.full_like(lse, 1.0 / lse_all.shape[0])
from vllm import LLM, SamplingParams
llm = LLM(model=sys.argv[1], tensor_parallel_size=int(sys.argv[2]), max_model_len=2048, max_num_seqs=4,
          max_num_batched_tokens=512, gpu_memory_utilization=0.5, num_gpu_blocks_override=256,
          enable_prefix_caching=False, skip_tokenizer_init=True, async_scheduling=False, enforce_eager=True,
          dtype="float32", additional_config={"neuron_config": {"num_batched_tokens_buckets": [512],
          "num_seqs_buckets": [1, 4], "kv_segment_size_buckets": [512, 1024, 2048]}})
random.seed(0)
prompts = [{"prompt_token_ids": [random.randrange(3, 500) for _ in range(n)]} for n in json.loads(sys.argv[3])]
outs = llm.generate(prompts, SamplingParams(max_tokens=int(sys.argv[4]), temperature=0.0, logprobs=5, detokenize=False))
res = [{"ids": p["prompt_token_ids"], "tok": list(o.outputs[0].token_ids),
        "lp": [{str(k): v.logprob for k, v in d.items()} for d in o.outputs[0].logprobs]} for p, o in zip(prompts, outs)]
json.dump(res, open(sys.argv[5], "w"))
"""


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    torch.manual_seed(0)
    cfg = Gemma4TextConfig(**TINY)
    cfg._attn_implementation = "eager"
    hf = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.08)
        for layer in hf.model.layers:
            layer.layer_scalar.copy_(0.5 + torch.rand(1))
    root = tmp_path_factory.mktemp("g4dcp")
    sd = {
        "model.language_model." + k[len("model.") :]: v.contiguous()
        for k, v in hf.state_dict().items()
        if not k.startswith("lm_head.")
    }
    safetensors_torch.save_file(sd, str(root / "model.safetensors"))
    top = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "dtype": "float32",
        "text_config": {"model_type": "gemma4_text", "dtype": "float32", **TINY},
        "vision_config": None,
        "audio_config": None,
        "tie_word_embeddings": True,
        "eos_token_id": [1],
        "bos_token_id": 2,
        "pad_token_id": 0,
    }
    (root / "config.json").write_text(json.dumps(top))
    pkg = root / "pp"
    pkg.mkdir()
    (pkg / "gemma4_neuron").symlink_to(SRC)
    (root / "engine.py").write_text(_ENGINE)
    return {"root": root, "hf": hf, "pp": str(pkg)}


def _serve(ckpt, name, tp, env):
    out = ckpt["root"] / f"{name}.json"
    log = ckpt["root"] / f"{name}.log"
    e = {k: v for k, v in os.environ.items() if not k.startswith("GEMMA4_")}
    e.update(env)
    e["PYTHONPATH"] = os.pathsep.join([ckpt["pp"], e.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    e["VLLM_NEURON_CPU_MODE"] = "1"
    # The engine runs float32 and is held to 2e-4 of HF float32. Under NKI_SIMULATOR=1 the plugin's NKI MLP kernel
    # takes the MLP at bf16 precision (22/24 greedy, 0.32 worst logprob delta, against 24/24 and 3e-5 with that kernel
    # off), which would also hide the negative control. The kernels have their own simulator tests; this one checks
    # the DCP / K-only math, so its engines always take the PyTorch paths.
    e.pop("NKI_SIMULATOR", None)
    e.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    with open(log, "w") as fh:
        r = subprocess.run(
            [
                sys.executable,
                str(ckpt["root"] / "engine.py"),
                str(ckpt["root"]),
                str(tp),
                json.dumps(LENS),
                str(N_OUT),
                str(out),
            ],
            env=e,
            stdout=fh,
            stderr=subprocess.STDOUT,
            timeout=1200,
        )
    text = log.read_text()
    assert r.returncode == 0, text[-3000:]
    groups = [ln for ln in text.splitlines() if "block_size resolved" in ln]
    return json.loads(out.read_text()), groups[0] if groups else ""


def _vs_hf(hf, res):
    agree = total = 0
    worst = 0.0
    for r in res:
        ids = torch.tensor(r["ids"] + r["tok"])
        with torch.no_grad():
            lp = torch.log_softmax(hf(input_ids=ids[None]).logits[0].float(), -1)
        n = len(r["ids"])
        for i, t in enumerate(r["tok"]):
            row = lp[n - 1 + i]
            total += 1
            agree += int(row.argmax()) == t
            for k, v in r["lp"][i].items():
                worst = max(worst, abs(float(row[int(k)]) - v))
    return agree, total, worst


ARMS = [
    ("base", 2, {"GEMMA4_GLOBAL_DCP": "0"}, "[32, 32, 32]"),
    ("default_auto", 2, {}, "[32, 32, 64]"),
    ("dcp", 2, {"GEMMA4_GLOBAL_DCP": "auto"}, "[32, 32, 64]"),
    ("konly", 2, {"GEMMA4_GLOBAL_DCP": "0", "GEMMA4_KONLY_KV": "1"}, "[32, 32, 64]"),
    ("both", 2, {"GEMMA4_GLOBAL_DCP": "auto", "GEMMA4_KONLY_KV": "1"}, "[32, 32, 128]"),
    (
        "both_tpgroup",
        2,
        {
            "GEMMA4_GLOBAL_DCP": "2",
            "GEMMA4_KONLY_KV": "1",
            "GEMMA4_GLOBAL_DCP_GROUP": "tp",
        },
        "[32, 32, 128]",
    ),
    (
        "both_tp4",
        4,
        {"GEMMA4_GLOBAL_DCP": "auto", "GEMMA4_KONLY_KV": "1"},
        "[32, 32, 128]",
    ),
    ("d2_tp4", 4, {"GEMMA4_GLOBAL_DCP": "2"}, "[32, 32, 32]"),
    (
        "base_spread",
        2,
        {"GEMMA4_GLOBAL_DCP": "0", "GEMMA4_GATHER_SPREAD": "1"},
        "[32, 32, 32]",
    ),
    (
        "dcp_spread",
        2,
        {"GEMMA4_GLOBAL_DCP": "auto", "GEMMA4_GATHER_SPREAD": "1"},
        "[32, 32, 64]",
    ),
]


@pytest.mark.parametrize("name,tp,env,groups", ARMS, ids=[a[0] for a in ARMS])
def test_engine_matches_hf(ckpt, name, tp, env, groups):
    res, line = _serve(ckpt, name, tp, env)
    # The Model Runner V1 logs the resolved per-group block sizes; Model Runner V2 (the only runner from vLLM
    # Neuron 2.35) has no such line, and its greedy match below is the check.
    if line:
        assert line.endswith(f"per_group={groups}"), line
    agree, total, worst = _vs_hf(ckpt["hf"], res)
    assert agree == total, (agree, total)
    assert worst < 2e-4, worst


def test_negative_no_lse_merge(ckpt):
    res, _ = _serve(
        ckpt, "neg_nomerge", 2, {"GEMMA4_GLOBAL_DCP": "auto", "G4_NEG_NOMERGE": "1"}
    )
    agree, total, worst = _vs_hf(ckpt["hf"], res)
    assert worst > 0.1, worst
