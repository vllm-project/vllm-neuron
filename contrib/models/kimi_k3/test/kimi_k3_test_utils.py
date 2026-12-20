# SPDX-License-Identifier: Apache-2.0
"""Streaming 93-layer CPU reference of Kimi-K3 and Kimi-K3.1 for the integration test.

This file travels with the model and does not use the code under ``src/``.

Reference model
---------------
The math is Moonshot's ``modeling_kimi_linear.py``, the ``trust_remote_code``
file of the pinned ``moonshotai/Kimi-K3`` revision (``KIMI_K3_HF_DIR``; the
Kimi-K3 checkpoint directory holds it). ``moonshotai/Kimi-K3.1-Pro`` ships no
modeling code at its pinned revision or on ``main`` (its ``config.json`` maps only
``AutoConfig``), and transformers (up to 5.27.1) has no Kimi-K3 or Kimi-K3.1
class, so Kimi-K3.1 runs the same Kimi-K3 file with its own ``config.json`` and
a DSA indexer written from upstream vLLM and SGLang (``ReferenceDSAIndexer``).
Kimi-K3.1 differs from Kimi-K3 only in the indexer: ``check_key_coverage``
maps every checkpoint key of either release onto this reference.

Patches to the HF file, none of which change the math:

- fla's Triton kernels (GPU only) are replaced with torch code:
  ``chunk_kda`` / ``fused_recurrent_kda`` with fla's own reference
  ``naive_recurrent_kda`` and ``naive_kda_lowerbound_gate``,
  ``ShortConvolution`` with ``_TorchShortConvolution`` (the semantics of
  ``fla/modules/causal_conv1d/ops.py``, including the decode cache), and
  ``FusedRMSNormGated`` with ``_TorchRMSNormGated``
  (``fla/modules/norm/fused_norm_gate.py``).
- transformers' ``create_causal_mask`` with an additive causal mask for one
  unpadded sequence, and ``check_model_inputs`` with the identity (transformers 5).
- Eager attention (the HF file forces ``flash_attention_2``).
- ``A_log`` is stored as ``[128]`` (``head_dim``) for 96 heads; the reference
  takes the first 96 values, as upstream vLLM
  (``vllm/models/kimi_k3/nvidia/kda.py:95-115``) and SGLang
  (``python/sglang/srt/models/kimi_k3.py:2386-2407``) load it.

Weights: the routed experts are compressed-tensors MXFP4 (``weight_packed`` +
``weight_scale``), dequantized with ``compressed_tensors``' own helpers. Every
other tensor is BF16 or F32 in the checkpoint. The FP32 reference holds every
tensor in FP32. The BF16 reference holds the BF16 tensors in BF16 and keeps
the tensors that the checkpoint stores in F32 (``A_log``, ``dt_bias``, the
short-convolution weights, ``o_norm.weight``, ``e_score_correction_bias``) in
FP32; the HF code uses each of them only elementwise.

Streaming
---------
A whole-model FP32 reference needs about 11 TB (the experts alone are 1.45 TB
as stored), so ``StreamingReference`` holds one decoder layer at a time: it
builds the HF ``KimiDecoderLayer`` on the meta device, loads its weights,
runs every pending call of every prompt through it, and frees it. The routed
experts of a layer are dequantized on first use (``_LazyExperts``), so a decode
step loads only the experts its tokens select. Hidden states, the AttnRes
block residuals and the per-layer ``KimiDynamicCache`` (MLA keys and values,
KDA convolution and recurrent states, DSA index keys) stay on the host.

Goldens (``compute_goldens``, the ``compute_fn`` of
``get_cached_reference_goldens``) follow ``generate_three_way_reference_logits``
of ``vllm_neuron.accuracy``: FP32 greedy decoding (prefill, then one token at a
time with the cache), then BF16 teacher-forced along the FP32 tokens. Greedy
decoding streams all layers once per step. The teacher-forced pass knows every
input token in advance, so it streams the layers once and runs the prefill and
the 15 one-token calls of each prompt through each layer in order; each call
sees the same inputs and cache as in step order. ``validate_streaming`` checks
both against an in-memory model run through the accuracy module's own
``generate_reference_logits`` / ``generate_teacher_forced_logits``.

Run ``python kimi_k3_test_utils.py --help`` for the precompute and validation
commands.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib
import json
import os
import re
import resource
import sys
import time
import types

import torch
import torch.nn.functional as F
from torch import nn

# =============================================================================
# Pinned releases
# =============================================================================

K3_MODEL_ID = "moonshotai/Kimi-K3"
K31_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISIONS = {
    K3_MODEL_ID: "f831ab66814297da540d832a5235f8e904f29d06",
    K31_MODEL_ID: "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
}
MODEL_TYPES = {"kimi_k3": K3_MODEL_ID, "kimi_k31": K31_MODEL_ID}
CHECKPOINT_ENV = "KIMI_K3_CHECKPOINT"  # Kimi-K3 or Kimi-K3.1-Pro checkpoint
K31_CHECKPOINT_ENV = "KIMI_K31_CHECKPOINT"  # Kimi-K3.1-Pro checkpoint
HF_DIR_ENV = "KIMI_K3_HF_DIR"  # Kimi-K3 repo files (modeling_kimi_linear.py)
# sha256 of the HF files of Kimi-K3 at REVISIONS[K3_MODEL_ID]. The reference
# refuses any other file, so a cached golden always comes from this code.
HF_FILE_SHA256 = {
    "modeling_kimi_linear.py": "9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a",
    "configuration_kimi_k3.py": "735eb9ebe593e17d231e08e1df7f7be9b5ee0e079f511aa201f9572077b416ae",
}
# Bump when the reference changes in a way that changes its numbers.
REFERENCE_VERSION = "stream-v1"
CKPT_PREFIX = "language_model."


def golden_variant(model_id: str) -> str:
    """The ``golden_variant`` of the golden cache key for ``model_id``."""
    return (
        f"rev-{REVISIONS[model_id][:12]}-hf-{HF_FILE_SHA256['modeling_kimi_linear.py'][:8]}"
        f"-mxfp4-dequant-eager-{REFERENCE_VERSION}"
    )


def model_id_of(checkpoint: str) -> str:
    """The model id of a checkpoint directory, from its ``config.json`` ``model_type``."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        return MODEL_TYPES[json.load(f)["model_type"]]


def resolve_hf_dir(checkpoint: str) -> str:
    """The directory with the Kimi-K3 HF code: ``KIMI_K3_HF_DIR``, else a Kimi-K3 ``checkpoint``."""
    path = os.environ.get(HF_DIR_ENV)
    if not path and model_id_of(checkpoint) == K3_MODEL_ID:
        path = checkpoint
    if not path or not os.path.isfile(os.path.join(path, "modeling_kimi_linear.py")):
        raise RuntimeError(
            f"Set {HF_DIR_ENV} to the files of {K3_MODEL_ID} at revision "
            f"{REVISIONS[K3_MODEL_ID]} (Kimi-K3.1 ships no modeling code)."
        )
    return path


# =============================================================================
# Prompts (the DeepSeek-V4 contrib prompt set)
# =============================================================================

PROMPTS = [
    "The color of the sky is",
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
]
OUTPUT_LENGTH = 16
# The long prompt of the 2,048-token cases (DSV4: 1,952-2,016 tokens).
LONG_PROMPT_TOKENS = (1952, 2016)
# The Kimi-K3.1 case whose prompt is longer than index_topk (2,048), so the
# indexer drops keys: at most 4,080 tokens, so that 16 decoded tokens fit in a
# 4,096-token model length.
K31_SPARSE_PROMPT_TOKENS = (3968, 4080)


def long_prompt(tokenizer, min_tokens: int, max_tokens: int) -> str:
    """The DSV4 long prompt: a log of numbered weather-station readings.

    The readings come from fixed word lists in a fixed pseudo-random order, so
    the text is the same on every run. The prompt has the most readings that
    keep it at ``max_tokens`` tokens or fewer.
    """
    stations = ["North Ridge", "Lake Shore", "Pine Valley", "River Bend", "Old Mill"]
    skies = ["clear", "overcast", "light rain", "fog", "scattered clouds", "snow"]
    winds = ["calm", "a light breeze", "a steady wind", "strong gusts"]
    head = "The following is a log of readings from a network of weather stations.\n\n"
    tail = "\nQuestion: Which station reported the lowest temperature?\nAnswer:"
    readings, x = [], 2026
    for i in range(1, 800):
        values = []
        for _ in range(4):
            x = (x * 1103515245 + 12345) % 2**31
            values.append(x >> 16)
        readings.append(
            f"Reading {i}: {stations[values[0] % len(stations)]} reported "
            f"{values[1] % 31 - 5} degrees, {skies[values[2] % len(skies)]} and "
            f"{winds[values[3] % len(winds)]}."
        )

    def text(n: int) -> str:
        return head + "\n".join(readings[:n]) + tail

    def count(n: int) -> int:
        return len(tokenizer(text(n))["input_ids"])

    assert count(len(readings)) > max_tokens
    lo, hi = 1, len(readings)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    n_tokens = count(lo)
    assert min_tokens <= n_tokens <= max_tokens, n_tokens
    return text(lo)


def load_tokenizer(checkpoint: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def short_case_prompts(tokenizer) -> list[str]:
    """The three prompts of the 2,048-token cases (6, 24 and about 2,000 tokens)."""
    return PROMPTS + [long_prompt(tokenizer, *LONG_PROMPT_TOKENS)]


def k31_sparse_case_prompts(tokenizer) -> list[str]:
    """The one prompt of the Kimi-K3.1 sparse case (about 4,000 tokens)."""
    return [long_prompt(tokenizer, *K31_SPARSE_PROMPT_TOKENS)]


# =============================================================================
# fla / transformers shims (torch code with the semantics of the GPU kernels)
# =============================================================================


class _TorchShortConvolution(nn.Conv1d):
    """fla ``ShortConvolution``: depthwise causal conv + SiLU, with its decode cache.

    ``fla/modules/causal_conv1d/ops.py`` (fla-core 0.6.2): the cache ``[B, D, W]``
    holds the last ``W`` inputs, newest last (``causal_conv1d_states_fwd_kernel``).
    A one-token call without autograd shifts the cache, appends the input and
    convolves (``ShortConvolution.step`` / ``causal_conv1d_update_kernel``). The
    kernels accumulate in FP32 and store in the input dtype.
    """

    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu", **kwargs):
        super().__init__(
            hidden_size, hidden_size, kernel_size, padding=kernel_size - 1,
            groups=hidden_size, bias=bias,
        )
        assert activation in ("silu", "swish") and not bias
        self.hidden_size = hidden_size

    def forward(self, x, residual=None, mask=None, cache=None, output_final_state=False,
                cu_seqlens=None, **kwargs):
        assert residual is None and mask is None and cu_seqlens is None
        b, t, d = x.shape
        w = self.kernel_size[0]
        weight = self.weight.view(d, w).float()
        if not torch.is_grad_enabled() and t == 1:
            if cache is None:
                cache = x.new_zeros(b, d, w)
            window = torch.cat([cache[..., 1:].float(), x.transpose(1, 2).float()], dim=-1)
            y = (window * weight).sum(-1)
            y = F.silu(y).unsqueeze(1).to(x.dtype)
            new_cache = window.to(cache.dtype)
            return y, (new_cache if output_final_state else None)
        if cache is not None:
            raise NotImplementedError("reference shim: a prefill starts with an empty cache")
        y = F.conv1d(x.float().transpose(1, 2), weight.unsqueeze(1), None,
                     padding=w - 1, groups=d)[..., :t]
        y = F.silu(y).transpose(1, 2).to(x.dtype)
        final = None
        if output_final_state:
            xt = x.transpose(1, 2)
            final = x.new_zeros(b, d, w)
            n = min(t, w)
            final[..., w - n:] = xt[..., t - n:]
        return y, final


class _TorchRMSNormGated(nn.Module):
    """fla ``FusedRMSNormGated`` (sigmoid gate): ``x * rstd * weight * sigmoid(g)``.

    ``layer_norm_gated_fwd_kernel`` in ``fla/modules/norm/fused_norm_gate.py``:
    FP32 math, output in the dtype of ``x``.
    """

    def __init__(self, hidden_size, elementwise_affine=True, eps=1e-5, activation="sigmoid", **kwargs):
        super().__init__()
        assert activation == "sigmoid" and elementwise_affine
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x, g, residual=None, **kwargs):
        assert residual is None
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return (y * torch.sigmoid(g.float())).to(x.dtype)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """fla ``l2norm_fwd``: ``x / sqrt(sum(x^2) + eps)`` in FP32."""
    xf = x.float()
    return xf / torch.sqrt(xf.pow(2).sum(-1, keepdim=True) + eps)


def _kda(q, k, v, g, beta, A_log=None, dt_bias=None, scale=None, initial_state=None,
         output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
         use_beta_sigmoid_in_kernel=True, safe_gate=False, lower_bound=None,
         transpose_state_layout=False, cu_seqlens=None, _chunk=True, **kwargs):
    """fla ``chunk_kda`` / ``fused_recurrent_kda`` through fla's torch references.

    Both kernels take the gate ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
    when ``lower_bound`` is set (``fla/ops/kda/chunk.py:276-297``,
    ``fla/ops/kda/fused_recurrent.py:170``), i.e. ``naive_kda_lowerbound_gate``.
    ``chunk_kda`` L2-normalizes q and k with ``l2norm_fwd`` into the input dtype
    (``chunk.py:57-59``); ``fused_recurrent_kda`` normalizes inside the kernel in
    FP32. The recurrence is ``naive_recurrent_kda`` (FP32 state). The state layout
    flag only transposes the state that this function hands back to itself, so the
    state stays in ``[B, H, K, V]``.
    """
    from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
    from fla.ops.kda.naive import naive_recurrent_kda

    assert cu_seqlens is None and use_gate_in_kernel and use_beta_sigmoid_in_kernel
    if use_qk_l2norm_in_kernel:
        q, k = _l2norm(q), _l2norm(k)
        if _chunk:
            q, k = q.to(v.dtype), k.to(v.dtype)
    if lower_bound is not None:
        g = naive_kda_lowerbound_gate(g, A_log, dt_bias, lower_bound)
    else:
        g = naive_kda_gate(g, A_log, dt_bias)
    beta = beta.float().sigmoid()
    return naive_recurrent_kda(q, k, v, g, beta, scale=scale, initial_state=initial_state,
                               output_final_state=True)


def _chunk_kda(*args, **kwargs):
    return _kda(*args, _chunk=True, **kwargs)


def _fused_recurrent_kda(*args, **kwargs):
    return _kda(*args, _chunk=False, **kwargs)


def causal_mask(dtype: torch.dtype, past: int, q_len: int) -> torch.Tensor:
    """Additive causal mask ``[1, 1, q_len, past + q_len]`` of one unpadded sequence."""
    pos = torch.arange(past, past + q_len)
    keep = torch.arange(past + q_len)[None, :] <= pos[:, None]
    mask = torch.zeros(q_len, past + q_len, dtype=dtype).masked_fill(~keep, torch.finfo(dtype).min)
    return mask[None, None]


def _create_causal_mask(config=None, input_embeds=None, attention_mask=None, cache_position=None,
                        past_key_values=None, position_ids=None, **kwargs):
    """transformers' ``create_causal_mask`` for one unpadded sequence (eager attention)."""
    x = input_embeds if input_embeds is not None else kwargs["inputs_embeds"]
    assert attention_mask is None or bool(torch.all(attention_mask == 1))
    assert x.shape[0] == 1
    past = int(cache_position[0])
    return causal_mask(x.dtype, past, x.shape[1])


_HF_PACKAGE = "kimi_k3_streaming_hf_reference"


def load_hf_modules(hf_dir: str):
    """Import ``configuration_kimi_k3`` and ``modeling_kimi_linear`` of Kimi-K3 with the shims."""
    if _HF_PACKAGE in sys.modules:
        pkg = sys.modules[_HF_PACKAGE]
        return pkg.configuration_kimi_k3, pkg.modeling_kimi_linear
    for name, digest in HF_FILE_SHA256.items():
        with open(os.path.join(hf_dir, name), "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        if got != digest:
            raise RuntimeError(f"{hf_dir}/{name} has sha256 {got}, expected {digest} "
                               f"({K3_MODEL_ID} at {REVISIONS[K3_MODEL_ID]}).")
    import transformers.utils.generic as generic

    if not hasattr(generic, "OutputRecorder"):  # transformers >= 5 moved it
        from transformers.utils.output_capturing import OutputRecorder

        generic.OutputRecorder = OutputRecorder
    saved = generic.check_model_inputs
    generic.check_model_inputs = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    try:
        pkg = types.ModuleType(_HF_PACKAGE)
        pkg.__path__ = [hf_dir]
        sys.modules[_HF_PACKAGE] = pkg
        conf = importlib.import_module(f"{_HF_PACKAGE}.configuration_kimi_k3")
        modeling = importlib.import_module(f"{_HF_PACKAGE}.modeling_kimi_linear")
    finally:
        generic.check_model_inputs = saved
    pkg.configuration_kimi_k3, pkg.modeling_kimi_linear = conf, modeling
    modeling.ShortConvolution = _TorchShortConvolution
    modeling.FusedRMSNormGated = _TorchRMSNormGated
    modeling.chunk_kda = _chunk_kda
    modeling.fused_recurrent_kda = _fused_recurrent_kda
    modeling.create_causal_mask = _create_causal_mask
    return conf, modeling


def text_config(checkpoint: str, hf_dir: str, num_layers: int | None = None,
                index_topk: int | None = None):
    """The ``KimiLinearConfig`` of ``checkpoint``'s ``text_config``, eager attention.

    ``num_layers`` truncates the model (validation runs); ``index_topk`` overrides
    the Kimi-K3.1 DSA top-k (validation of the sparse path on short prompts).
    """
    conf, _ = load_hf_modules(hf_dir)
    with open(os.path.join(checkpoint, "config.json")) as f:
        raw = json.load(f)["text_config"]
    # The reference loads and dequantizes the weights itself.
    drop = ("model_type", "auto_map", "architectures", "quantization_config")
    raw = {k: v for k, v in raw.items() if k not in drop}
    if num_layers is not None:
        raw["num_hidden_layers"] = num_layers
    if index_topk is not None:
        raw["dsa_config"] = {**raw["dsa_config"], "index_topk": index_topk}
    cfg = conf.KimiLinearConfig(**raw)
    cfg.dsa_config = raw.get("dsa_config")
    cfg._attn_implementation = "eager"
    return cfg


def _set_eager(model_or_cfg) -> None:
    for module in getattr(model_or_cfg, "modules", lambda: [])():
        if hasattr(module, "config"):
            module.config._attn_implementation = "eager"


# =============================================================================
# Kimi-K3.1 DSA indexer
# =============================================================================


class ReferenceDSAIndexer(nn.Module):
    """The Kimi-K3.1 DSA indexer of one MLA layer (checkpoint ``self_attn.indexer.*``).

    Formulas (vLLM 0.35.0 ``vllm/models/kimi_k3/nvidia/dsa.py``, SGLang
    ``75b1acbc`` ``python/sglang/srt/...``):

    - Query input ``q_lora = q_a_layernorm(q_a_proj(h))``: SGLang
      ``models/deepseek_common/attention_forward_methods/forward_mla.py:616-622``
      (``q_lora = q`` after ``q_a_layernorm``); vLLM ``dsa.py`` ``_fused_attention``
      (the prologue normalizes ``q_c`` before ``[q_b | wq_index]``).
    - ``index_q = wq_b(q_lora)`` as ``[T, 32, 128]``: SGLang
      ``layers/attention/dsa/dsa_indexer.py`` ``_get_q_k_bf16``; vLLM
      ``KimiK3DSAIndexer.forward``.
    - ``index_k = LayerNorm(wk(h))`` in FP32 with ``k_norm.{weight,bias}``,
      eps ``rms_norm_eps``, cast back to the input dtype: vLLM
      ``KimiK3DSAIndexerKNorm`` (``dsa.py:85-106``); SGLang
      ``configs/kimi_linear.py:170-171`` (eps, FP32).
    - No RoPE (``index_rope_dim`` 0) and no Hadamard rotation: SGLang
      ``configs/kimi_linear.py:144-148,172``; vLLM ``forward`` applies neither.
    - Head gates ``w = (weights_proj(h) * n_heads**-0.5).float() * head_dim**-0.5``,
      the first product in the weight dtype: SGLang ``_bf16_head_gate``
      (``dsa_indexer.py:817-822``) with ``index_bf16_head_gate`` true
      (``configs/kimi_linear.py:173``) and ``softmax_scale = head_dim**-0.5``
      (``dsa_indexer.py:510,844``); vLLM ``score()``
      (``weight_scale = index_head_dim**-0.5 * index_num_heads**-0.5``).
    - Logits ``L[m, n] = sum_h relu(index_q[m, h] . index_k[n]) * w[m, h]``:
      vLLM ``fp8_mqa_logits_torch`` (``vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:961-1010``,
      ``einsum("mhd,nd->hmn")``, ``relu``, weighted head sum). The GPU kernels
      quantize q and k to FP8 first; this reference does not (it keeps q and k in
      the reference dtype), so it is the unquantized indexer.
    - Causal mask: query at position ``p`` sees keys ``0..p``
      (``fp8_mqa_logits_torch``: ``ks <= n < ke``, ``ke = p + 1``).
    - Top-k: the ``index_topk`` largest logits among the visible keys; a row with
      at most ``index_topk`` visible keys selects all of them (SGLang
      ``_should_skip_logits_computation``, ``dsa_indexer.py:1129-1137``: "topk_transform
      selects every valid page slot when kv_len <= index_topk"). Ties at the
      boundary go to ``torch.topk``'s order (the GPU top-k kernels do not
      specify one either); FP32 logits make exact ties unlikely.
    - The MLA layer attends only to the selected keys (sparse MLA): the reference
      adds ``finfo.min`` to the scores of the other keys in the HF eager attention.
    """

    def __init__(self, hidden_size: int, q_lora_rank: int, n_heads: int, head_dim: int,
                 topk: int, eps: float):
        super().__init__()
        self.n_heads, self.head_dim, self.topk, self.eps = n_heads, head_dim, topk, eps
        self.wq_b = nn.Linear(q_lora_rank, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, n_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=eps)

    def project(self, h: torch.Tensor, q_lora: torch.Tensor):
        """``(index_q [T, H, D], index_k [T, D], head gates [T, H] FP32)`` of one sequence."""
        t = h.shape[0]
        q = self.wq_b(q_lora).view(t, self.n_heads, self.head_dim)
        k = F.layer_norm(self.wk(h).float(), (self.head_dim,), self.k_norm.weight.float(),
                         self.k_norm.bias.float(), self.eps).type_as(h)
        w = (self.weights_proj(h) * self.n_heads**-0.5).float() * self.head_dim**-0.5
        return q, k, w


def index_logits(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, past: int) -> torch.Tensor:
    """FP32 logits ``[M, N]`` of ``M`` queries at positions ``past..past+M-1`` over ``N`` keys."""
    m, n = q.shape[0], k.shape[0]
    score = torch.einsum("mhd,nd->hmn", q, k).float()
    logits = (score.relu() * w.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
    visible = torch.arange(n)[None, :] <= (past + torch.arange(m))[:, None]
    return logits.masked_fill(~visible, float("-inf"))


def index_select(logits: torch.Tensor, topk: int) -> torch.Tensor:
    """Boolean ``[M, N]`` selection: the top-``topk`` visible keys of each row (all if fewer)."""
    visible = torch.isfinite(logits)
    if logits.shape[1] <= topk:
        return visible
    sel = torch.zeros_like(visible)
    idx = torch.topk(logits, topk, dim=-1).indices
    sel.scatter_(1, idx, True)
    return sel & visible


class DSAStats:
    """Counts of the indexer selections, for the strictly-sparse assertion."""

    def __init__(self):
        self.rows = 0
        self.sparse_rows = 0  # rows with more visible keys than index_topk
        self.max_selected_sparse = 0
        self.min_dropped_sparse = None

    def add(self, sel: torch.Tensor, visible_counts: torch.Tensor, topk: int) -> None:
        selected = sel.sum(-1)
        self.rows += sel.shape[0]
        over = visible_counts > topk
        if bool(over.any()):
            self.sparse_rows += int(over.sum())
            self.max_selected_sparse = max(self.max_selected_sparse, int(selected[over].max()))
            dropped = int((visible_counts[over] - selected[over]).min())
            self.min_dropped_sparse = dropped if self.min_dropped_sparse is None else min(
                self.min_dropped_sparse, dropped)
        if not bool(torch.all(selected == torch.clamp(visible_counts, max=topk))):
            raise RuntimeError("DSA selection does not hold min(topk, visible) keys per row.")

    def as_dict(self) -> dict:
        return dict(rows=self.rows, sparse_rows=self.sparse_rows,
                    max_selected_sparse=self.max_selected_sparse,
                    min_dropped_sparse=self.min_dropped_sparse)


def attach_indexer(attn: nn.Module, cfg, stats: DSAStats | None = None) -> None:
    """Add ``attn.indexer`` (meta weights) and mask the MLA attention to its selection.

    The index keys of earlier calls live in the call's ``KimiDynamicCache``
    (attribute ``dsa_index_k``), next to the MLA keys and values.
    """
    dsa = cfg.dsa_config
    if dsa.get("index_rope_dim", 0) != 0 or dsa.get("index_k_norm_type") != "layernorm" \
            or dsa.get("index_topk_freq", 1) != 1:
        raise NotImplementedError(f"reference indexer: unsupported dsa_config {dsa}")
    attn.indexer = ReferenceDSAIndexer(cfg.hidden_size, cfg.q_lora_rank, dsa["index_num_heads"],
                                       dsa["index_head_dim"], dsa["index_topk"], cfg.rms_norm_eps)

    def hook(module, args, kwargs):
        h = kwargs["hidden_states"]
        assert h.shape[0] == 1 and not args
        cache = kwargs.get("past_key_values")
        pos = kwargs["cache_position"]
        past = int(pos[0])
        q_lora = module.q_a_layernorm(module.q_a_proj(h))[0]
        q, k, w = module.indexer.project(h[0], q_lora)
        if cache is not None:
            store = cache.__dict__.setdefault("dsa_index_k", {})
            prev = store.get(module.layer_idx)
            assert (0 if prev is None else prev.shape[0]) == past
            k = k if prev is None else torch.cat([prev, k], dim=0)
            store[module.layer_idx] = k
        else:
            assert past == 0
        logits = index_logits(q, k, w, past)
        sel = index_select(logits, module.indexer.topk)
        visible = past + 1 + torch.arange(q.shape[0])
        if stats is not None:
            stats.add(sel, visible, module.indexer.topk)
        if cache is not None:  # per-sequence statistics
            cache.__dict__.setdefault("dsa_stats", DSAStats()).add(sel, visible, module.indexer.topk)
        mask = kwargs["attention_mask"]
        if mask is None:
            mask = causal_mask(h.dtype, past, h.shape[1])
        kwargs["attention_mask"] = mask.masked_fill(~sel[None, None], torch.finfo(mask.dtype).min)
        return args, kwargs

    attn.register_forward_pre_hook(hook, with_kwargs=True)


# =============================================================================
# Checkpoint reading
# =============================================================================

def mxfp4_dequant_compressed_tensors(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """compressed-tensors' MXFP4 dequant (``unpack_fp4_from_uint8`` x ``decompress_mx_scale``), FP32."""
    from compressed_tensors.compressors.mx_utils import decompress_mx_scale
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8

    n, half = packed.shape
    values = unpack_fp4_from_uint8(packed, n, 2 * half, dtype=torch.float32)
    values = values.view(n, scale.shape[1], -1) * decompress_mx_scale(scale).float()[..., None]
    return values.view(n, 2 * half)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
# Each byte to its two e2m1 values, low nibble first (compressed_tensors' packing).
_E2M1_PAIRS = torch.stack([_E2M1[torch.arange(256) & 0x0F], _E2M1[torch.arange(256) >> 4]], dim=-1)


def mxfp4_dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The same values as ``mxfp4_dequant_compressed_tensors``, with one table lookup."""
    from compressed_tensors.compressors.mx_utils import decompress_mx_scale

    n, half = packed.shape
    values = _E2M1_PAIRS[packed.view(torch.uint8).to(torch.int64)].view(n, scale.shape[1], -1)
    return (values * decompress_mx_scale(scale).float()[..., None]).view(n, 2 * half)


_EXPERT = re.compile(r"^(model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.w[123])\.weight$")


class CheckpointReader:
    """Read reference parameters (HF names) from the release safetensors."""

    def __init__(self, checkpoint: str):
        from safetensors import safe_open

        self._open = safe_open
        self.checkpoint = checkpoint
        with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._handles: dict = {}
        self._dequant_checked = False

    def _raw(self, key: str) -> torch.Tensor:
        name = self.weight_map[key]
        if name not in self._handles:
            self._handles[name] = self._open(os.path.join(self.checkpoint, name), framework="pt")
        return self._handles[name].get_tensor(key)

    @staticmethod
    def checkpoint_keys(hf_name: str) -> list[str]:
        """The checkpoint keys that give the HF parameter ``hf_name``."""
        m = _EXPERT.match(hf_name)
        if m:
            base = CKPT_PREFIX + m.group(1)
            return [base + ".weight_packed", base + ".weight_scale"]
        return [CKPT_PREFIX + hf_name]

    def read(self, hf_name: str, shape, dtype: torch.dtype) -> torch.Tensor:
        """The parameter ``hf_name`` with ``shape``, in ``dtype`` (F32 tensors of a BF16 run stay F32)."""
        m = _EXPERT.match(hf_name)
        if m:
            packed_key, scale_key = self.checkpoint_keys(hf_name)
            t = mxfp4_dequant(self._raw(packed_key), self._raw(scale_key))
            if not self._dequant_checked:
                # The fast table lookup against compressed_tensors' own dequant,
                # once per reader (both are exact, so they must be equal).
                if not torch.equal(t, mxfp4_dequant_compressed_tensors(
                        self._raw(packed_key), self._raw(scale_key))):
                    raise RuntimeError(f"{hf_name}: MXFP4 dequant differs from compressed_tensors")
                self._dequant_checked = True
        else:
            t = self._raw(CKPT_PREFIX + hf_name)
            if hf_name.endswith(".self_attn.A_log") and t.numel() != shape.numel():
                # [head_dim] storage for num_heads heads (module docstring).
                assert t.dim() == 1 and t.numel() > shape.numel(), t.shape
                t = t[: shape.numel()]
        if tuple(t.shape) != tuple(shape):
            raise RuntimeError(f"{hf_name}: checkpoint shape {tuple(t.shape)}, reference {tuple(shape)}")
        if dtype == torch.bfloat16 and t.dtype == torch.float32 and not m:
            return t.contiguous()
        return t.to(dtype).contiguous()


def _fill(module: nn.Module, prefix: str, reader: CheckpointReader, dtype: torch.dtype,
          used: set | None = None) -> None:
    """Load every parameter of ``module`` (HF names under ``prefix``) from the checkpoint."""
    for name, param in list(module.named_parameters(recurse=True)):
        full = prefix + name
        owner = module
        *path, leaf = name.split(".")
        for p in path:
            owner = getattr(owner, p) if not p.isdigit() else owner[int(p)]
        t = reader.read(full, param.shape, dtype)
        owner._parameters[leaf] = nn.Parameter(t, requires_grad=False)
        if used is not None:
            used.update(reader.checkpoint_keys(full))
    for name, buf in module.named_buffers():
        if buf.is_meta:
            raise RuntimeError(f"{prefix}{name}: meta buffer")


def check_key_coverage(checkpoint: str, hf_dir: str) -> dict:
    """Map every text-model key of ``checkpoint`` to a reference parameter, and back.

    Builds the full reference on the meta device (with the indexer for Kimi-K3.1)
    and checks that each checkpoint key under ``language_model.`` is consumed by
    exactly one reference parameter and each reference parameter has its keys.
    Returns the counts; raises on any key left over or missing.
    """
    cfg = text_config(checkpoint, hf_dir)
    _, modeling = load_hf_modules(hf_dir)
    with torch.device("meta"):
        model = modeling.KimiLinearForCausalLM(cfg)
        if cfg.dsa_config is not None:
            for i in range(cfg.num_hidden_layers):
                if not cfg.is_kda_layer(i):
                    attach_indexer(model.model.layers[i].self_attn, cfg)
    reader = CheckpointReader(checkpoint)
    ckpt = {k for k in reader.weight_map if k.startswith(CKPT_PREFIX)}
    other = sorted(k for k in reader.weight_map if not k.startswith(CKPT_PREFIX))
    wanted: dict[str, str] = {}
    for name, _ in model.named_parameters():
        for key in reader.checkpoint_keys(name):
            if key in wanted:
                raise RuntimeError(f"{key} wanted twice")
            wanted[key] = name
    missing = sorted(set(wanted) - ckpt)
    unused = sorted(ckpt - set(wanted))
    if missing or unused:
        raise RuntimeError(f"key coverage: {len(missing)} missing (e.g. {missing[:5]}), "
                           f"{len(unused)} unused (e.g. {unused[:5]})")
    indexer = sum(1 for k in ckpt if ".self_attn.indexer." in k)
    return dict(text_keys=len(ckpt), reference_params=len(set(wanted.values())),
                indexer_keys=indexer, non_text_keys=len(other),
                non_text_prefixes=sorted({k.split(".")[0] for k in other}))


# =============================================================================
# Streaming reference
# =============================================================================


def host_memory_used_gb() -> float:
    """Host memory in use (``MemTotal - MemAvailable``), GB."""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            info[k] = int(v.split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / 2**20


class _LazyExperts(nn.Module):
    """The routed experts of one layer, dequantized on first use and kept for the layer's lifetime."""

    def __init__(self, n: int, factory):
        super().__init__()
        self._n, self._factory, self._memo = n, factory, {}

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int):
        if i not in self._memo:
            self._memo[i] = self._factory(i)
        return self._memo[i]

    def prefetch(self, workers: int) -> None:
        """Dequantize every expert now, ``workers`` at a time (a prefill uses them all)."""
        from concurrent.futures import ThreadPoolExecutor

        todo = [i for i in range(self._n) if i not in self._memo]
        with ThreadPoolExecutor(workers) as pool:
            for i, mod in zip(todo, pool.map(self._factory, todo)):
                self._memo[i] = mod


class _Call:
    """One model call of one prompt: the input tokens and the hidden state between layers."""

    def __init__(self, ids: torch.Tensor, past: int):
        self.ids, self.past = ids, past
        self.hidden = None
        self.block_residual = None


class StreamingReference:
    """Kimi-K3 / Kimi-K3.1 HF reference with one decoder layer in memory at a time.

    Args:
        checkpoint: The release checkpoint directory.
        dtype: ``torch.float32`` or ``torch.bfloat16``.
        hf_dir: The Kimi-K3 HF code (``resolve_hf_dir``).
        num_layers / index_topk: overrides for validation runs (``text_config``).
        mem_limit_gb: abort when the host's memory use exceeds this (default
            ``KIMI_REF_MEM_LIMIT_GB`` or 1,450).
    """

    def __init__(self, checkpoint: str, dtype: torch.dtype, hf_dir: str | None = None,
                 num_layers: int | None = None, index_topk: int | None = None,
                 mem_limit_gb: float | None = None, log=print):
        self.hf_dir = hf_dir or resolve_hf_dir(checkpoint)
        self.cfg = text_config(checkpoint, self.hf_dir, num_layers, index_topk)
        _, self.modeling = load_hf_modules(self.hf_dir)
        self.dtype = dtype
        self.reader = CheckpointReader(checkpoint)
        self.mem_limit_gb = mem_limit_gb or float(os.environ.get("KIMI_REF_MEM_LIMIT_GB", "1450"))
        self.log = log
        self.stats = DSAStats()
        self.prefetch_workers = int(os.environ.get("KIMI_REF_PREFETCH_WORKERS", "16"))
        self.peak_host_gb = 0.0
        self.used_keys: set = set()
        # The embedding, final norms and head; the decoder layers are built one
        # at a time (build_layer), so the skeleton has none.
        top_cfg = copy.deepcopy(self.cfg)
        top_cfg.num_hidden_layers = 0
        with torch.device("meta"):
            top = self.modeling.KimiLinearForCausalLM(top_cfg)
        _set_eager(top)
        _fill(top, "", self.reader, dtype, self.used_keys)
        self.top = top.eval()

    def _check_memory(self, where: str) -> None:
        used = host_memory_used_gb()
        self.peak_host_gb = max(self.peak_host_gb, used)
        if used > self.mem_limit_gb:
            raise RuntimeError(f"host memory {used:.0f} GB > {self.mem_limit_gb:.0f} GB at {where}")

    def build_layer(self, i: int, lazy_experts: bool = True) -> nn.Module:
        """The HF ``KimiDecoderLayer`` ``i`` with its weights (experts lazy)."""
        cfg = self.cfg
        with torch.device("meta"):
            layer = self.modeling.KimiDecoderLayer(cfg, i)
            if cfg.dsa_config is not None and not cfg.is_kda_layer(i):
                attach_indexer(layer.self_attn, cfg, self.stats)
        prefix = f"model.layers.{i}."
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is not None and lazy_experts:
            def expert(e, moe=moe):
                with torch.device("meta"):
                    mlp = self.modeling.KimiBlockSparseMLP(
                        cfg, hidden_size=moe.moe_hidden_size, intermediate_size=cfg.moe_intermediate_size)
                _fill(mlp, f"{prefix}block_sparse_moe.experts.{e}.", self.reader, self.dtype, self.used_keys)
                return mlp.eval()

            moe.experts = _LazyExperts(len(moe.experts), expert)
        _fill(layer, prefix, self.reader, self.dtype, self.used_keys)
        _set_eager(layer)
        return layer.eval()

    def _new_cache(self):
        return self.modeling.KimiDynamicCache(config=self.cfg)

    @torch.inference_mode()
    def run_calls(self, prompts: list[list[_Call]], caches: list) -> list[list[torch.Tensor]]:
        """Run every call of every prompt through all layers, layer by layer.

        ``prompts[p]`` are the calls of prompt ``p`` in order (each call's cache
        position follows the previous one); ``caches[p]`` is its
        ``KimiDynamicCache``. Mirrors ``KimiLinearModel.forward`` and
        ``KimiLinearForCausalLM.forward`` of the HF file. Returns the logits
        (``[1, T, vocab]``) of each call.
        """
        model = self.top.model
        for calls in prompts:
            for c in calls:
                c.hidden = model.embed_tokens(c.ids)
                c.block_residual = c.hidden.new_zeros(c.hidden.shape[0] * c.hidden.shape[1], 0,
                                                      c.hidden.shape[2])
        for i in range(self.cfg.num_hidden_layers):
            t0 = time.time()
            layer = self.build_layer(i)
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None and any(c.ids.shape[1] > 1 for calls in prompts for c in calls):
                moe.experts.prefetch(self.prefetch_workers)
            t1 = time.time()
            self._check_memory(f"layer {i} loaded")
            for calls, cache in zip(prompts, caches):
                for c in calls:
                    q = c.ids.shape[1]
                    pos = torch.arange(c.past, c.past + q)
                    mask = None if layer.is_linear_attn else causal_mask(c.hidden.dtype, c.past, q)
                    c.hidden, c.block_residual = layer(
                        c.hidden, attention_mask=mask, past_key_values=cache,
                        cache_position=pos, block_residual=c.block_residual)
            n_exp = len(moe.experts._memo) if moe is not None else 0
            self._check_memory(f"layer {i} done")
            del layer, moe
            gc.collect()
            self.log(f"[KimiRef] layer {i + 1}/{self.cfg.num_hidden_layers} load {t1 - t0:.1f}s "
                     f"run {time.time() - t1:.1f}s experts {n_exp} host {host_memory_used_gb():.0f}GB "
                     f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f}GB")
        out = []
        for calls in prompts:
            logits = []
            for c in calls:
                h = model._apply_output_attn_res(c.hidden, c.block_residual)
                h = model.norm(h)
                logits.append(self.top.lm_head(h))
                c.hidden = c.block_residual = None
            out.append(logits)
        return out

    def greedy(self, prompts_ids: list[torch.Tensor], output_length: int) -> list[torch.Tensor]:
        """``generate_reference_logits`` for each prompt: ``[output_length, 1, vocab]`` per prompt."""
        caches = [self._new_cache() for _ in prompts_ids]
        calls = [[_Call(ids, 0)] for ids in prompts_ids]
        logits = [[] for _ in prompts_ids]
        for step in range(output_length):
            t0 = time.time()
            res = self.run_calls(calls, caches)
            nxt = []
            for p, (r, ids) in enumerate(zip(res, prompts_ids)):
                row = r[0][:, -1, :]
                logits[p].append(row)
                nxt.append(_Call(torch.argmax(row, dim=-1, keepdim=True), ids.shape[1] + step))
            calls = [[c] for c in nxt]
            self.log(f"[KimiRef] greedy step {step + 1}/{output_length} {time.time() - t0:.0f}s")
        self._keep_stats(caches)
        return [torch.stack(l, dim=0) for l in logits]

    def _keep_stats(self, caches) -> None:
        self.last_dsa_stats = [c.__dict__["dsa_stats"].as_dict() if "dsa_stats" in c.__dict__ else None
                               for c in caches]

    def teacher_forced(self, prompts_ids: list[torch.Tensor], teachers: list[torch.Tensor]) -> list[torch.Tensor]:
        """``generate_teacher_forced_logits`` for each prompt (FP32 logits), in one layer pass."""
        caches = [self._new_cache() for _ in prompts_ids]
        prompts = []
        for ids, teacher in zip(prompts_ids, teachers):
            t = ids.shape[1]
            calls = [_Call(ids, 0)]
            for step in range(1, teacher.shape[0]):
                calls.append(_Call(teacher[step - 1].view(1, 1), t + step - 1))
            prompts.append(calls)
        res = self.run_calls(prompts, caches)
        self._keep_stats(caches)
        del caches
        return [torch.stack([r[:, -1, :].float() for r in calls], dim=0) for calls in res]


def load_in_memory_reference(checkpoint: str, dtype: torch.dtype, num_layers: int,
                             index_topk: int | None = None, hf_dir: str | None = None):
    """The same reference as a whole ``KimiLinearForCausalLM`` in memory (validation only).

    Every weight, including all routed experts, is loaded; at ``num_layers`` 4 the
    FP32 model takes about 0.5 TB.
    """
    ref = StreamingReference(checkpoint, dtype, hf_dir, num_layers, index_topk)
    layers = nn.ModuleList([ref.build_layer(i, lazy_experts=False) for i in range(num_layers)])
    ref.top.model.layers = layers
    # The skeleton was built without layers; the forward and its KimiDynamicCache
    # read the layer count from the config.
    ref.top.config = ref.top.model.config = ref.cfg
    ref._check_memory("in-memory model loaded")
    return ref.top, ref


# =============================================================================
# Goldens
# =============================================================================


def tokenize(tokenizer, prompt: str) -> torch.Tensor:
    """As ``generate_three_way_reference_logits`` tokenizes a prompt."""
    return tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)["input_ids"]


def compute_goldens(checkpoint: str, dtype: torch.dtype, output_length: int, prompts: list[str],
                    tokenizer, hf_dir: str | None = None, log=print) -> dict:
    """The goldens of ``generate_three_way_reference_logits``, from the streaming reference.

    FP32 greedy decoding, then ``dtype`` teacher-forced along the FP32 tokens.
    Also returns the generated tokens and, for Kimi-K3.1, the indexer statistics
    of the ``dtype`` pass (``dsa_stats``) and of the FP32 pass (``dsa_stats_fp32``).
    """
    ids = [tokenize(tokenizer, p) for p in prompts]
    timings = {}
    t0 = time.time()
    fp32 = StreamingReference(checkpoint, torch.float32, hf_dir, log=log)
    fp32_logits = fp32.greedy(ids, output_length)
    timings["fp32_s"] = time.time() - t0
    teachers = [l.argmax(dim=2) for l in fp32_logits]
    for p, t in zip(prompts, teachers):
        tokens = t.squeeze(1).tolist()
        log(f"[KimiRef] FP32 tokens for {p[:40]!r}: {tokens} -> {tokenizer.decode(tokens)!r}")
    fp32_stats, fp32_peak = fp32.last_dsa_stats, fp32.peak_host_gb
    del fp32
    gc.collect()
    t1 = time.time()
    low = StreamingReference(checkpoint, dtype, hf_dir, log=log)
    dtype_logits = low.teacher_forced(ids, teachers)
    timings["dtype_s"] = time.time() - t1
    out = {
        "input_ids": [i.tolist() for i in ids],
        "fp32_logits": fp32_logits,
        "dtype_logits": dtype_logits,
        "fp32_tokens": [t.squeeze(1).tolist() for t in teachers],
        "reference": dict(golden_variant=golden_variant(model_id_of(checkpoint)), timings=timings,
                          peak_host_gb=max(fp32_peak, low.peak_host_gb)),
    }
    if low.cfg.dsa_config is not None:  # one entry per prompt
        out["dsa_stats"] = low.last_dsa_stats
        out["dsa_stats_fp32"] = fp32_stats
    return out


def cached_goldens(checkpoint: str, prompts: list[str], tokenizer, output_length: int = OUTPUT_LENGTH,
                   precomputed: dict | None = None) -> dict:
    """``get_cached_reference_goldens`` with the streaming reference as ``compute_fn``.

    The cache is ``VLLM_NEURON_GOLDEN_CACHE_DIR``; the key holds the model id,
    BF16, the output length, the prompts and ``golden_variant``. ``precomputed``
    fills a cache miss with goldens computed already (the precompute command
    runs all prompts of a model in one pass and stores each case).
    """
    from types import SimpleNamespace

    from vllm_neuron.accuracy import get_cached_reference_goldens

    model_id = model_id_of(checkpoint)

    def compute_fn(model_checkpoint, dtype, length, prompts_, tokenizer_):
        if precomputed is not None:
            return precomputed
        return compute_goldens(model_checkpoint, dtype, length, prompts_, tokenizer_)

    return get_cached_reference_goldens(
        model_id=model_id,
        model_checkpoint=checkpoint,
        model_config=SimpleNamespace(torch_dtype=torch.bfloat16),
        tokenizer=tokenizer,
        prompts=prompts,
        output_length=output_length,
        golden_variant=golden_variant(model_id),
        compute_fn=compute_fn,
    )


def _slice_goldens(goldens: dict, idx: list[int]) -> dict:
    out = {}
    for k, v in goldens.items():
        out[k] = [v[i] for i in idx] if isinstance(v, list) else v
    return out


# =============================================================================
# vLLM generate_fn
# =============================================================================


def full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """A ``generate_fn`` with ``output_length`` dense rows of width ``vocab_size`` per prompt.

    Greedy with ``ignore_eos``, so each prompt gives ``output_length`` tokens, as
    the reference does. Needs an ``LLM`` with ``max_logprobs=-1`` and
    ``logprobs_mode="raw_logits"``.

    After a divergence, ``multi_prompt_logit_validation`` calls ``generate_fn``
    again with the prompt plus the expected tokens so far. That input can leave
    fewer than ``output_length`` positions of the model length, so a call asks
    for ``min(output_length, max_model_len - longest input)`` tokens and must
    get exactly that many (the validation reads only the rows up to the next
    divergence).
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    max_model_len = llm.llm_engine.model_config.max_model_len

    def generate_fn(input_ids):
        prompts = [TokensPrompt(prompt_token_ids=list(ids)) for ids in input_ids]
        n_steps = min(output_length, max_model_len - max(len(ids) for ids in input_ids))
        if n_steps < 1:
            raise RuntimeError(f"An input of {max(len(ids) for ids in input_ids)} tokens leaves no "
                               f"position of max_model_len {max_model_len}.")
        params = SamplingParams(temperature=0, max_tokens=n_steps, logprobs=vocab_size,
                                ignore_eos=True, detokenize=False)
        outputs = llm.generate(prompts, params)
        batch_logits, batch_tokens = [], []
        for output in outputs:
            completion = output.outputs[0]
            if len(completion.logprobs) != n_steps:
                raise RuntimeError(f"vLLM returned {len(completion.logprobs)} logprob steps, "
                                   f"expected {n_steps}.")
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                if len(logprob_dict) < vocab_size:
                    raise RuntimeError(f"Step {step} returned {len(logprob_dict)} logprobs, "
                                       f"expected all {vocab_size}. Check max_logprobs=-1.")
                row = torch.full((vocab_size,), -float("inf"))
                ids = torch.tensor(list(logprob_dict.keys()))
                row[ids] = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(torch.tensor(completion.token_ids[:n_steps], dtype=torch.long))
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# =============================================================================
# Command line: key coverage, streaming validation, golden precompute
# =============================================================================


def validate_streaming(checkpoint: str, num_layers: int, dtype: torch.dtype, prompts: list[str],
                       tokenizer, output_length: int = OUTPUT_LENGTH, index_topk: int | None = None,
                       log=print) -> dict:
    """Streaming vs in-memory, bit for bit, at ``num_layers`` layers.

    The in-memory model runs through ``vllm_neuron.accuracy``'s
    ``generate_reference_logits`` (greedy) and ``generate_teacher_forced_logits``
    (along the in-memory greedy tokens); the streaming reference runs ``greedy``
    and ``teacher_forced``. Every logit must be equal (``torch.equal``).
    """
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
        generate_teacher_forced_logits,
    )

    ids = [tokenize(tokenizer, p) for p in prompts]
    t0 = time.time()
    model, mem_ref = load_in_memory_reference(checkpoint, dtype, num_layers, index_topk)
    t_load = time.time() - t0
    mem_greedy = [generate_reference_logits(model, i, output_length) for i in ids]
    teachers = [l.argmax(dim=2) for l in mem_greedy]
    mem_tf = [generate_teacher_forced_logits(model, i, t) for i, t in zip(ids, teachers)]
    t_mem = time.time() - t0
    mem_stats, mem_peak = mem_ref.stats.as_dict(), mem_ref.peak_host_gb
    del model, mem_ref
    gc.collect()
    t1 = time.time()
    ref = StreamingReference(checkpoint, dtype, num_layers=num_layers, index_topk=index_topk, log=log)
    st_greedy = ref.greedy(ids, output_length)
    st_tf = ref.teacher_forced(ids, teachers)
    t_stream = time.time() - t1
    result = dict(layers=num_layers, dtype=str(dtype), index_topk=index_topk,
                  prompt_tokens=[i.shape[1] for i in ids], load_s=t_load, in_memory_s=t_mem,
                  streaming_s=t_stream, in_memory_peak_host_gb=mem_peak,
                  streaming_peak_host_gb=ref.peak_host_gb, dsa_stats_in_memory=mem_stats,
                  dsa_stats_streaming=ref.stats.as_dict(), greedy_equal=[], teacher_forced_equal=[],
                  greedy_max_abs_diff=[], teacher_forced_max_abs_diff=[],
                  tokens=[t.squeeze(1).tolist() for t in teachers])
    for a, b in zip(mem_greedy, st_greedy):
        result["greedy_equal"].append(bool(a.dtype == b.dtype and torch.equal(a, b)))
        result["greedy_max_abs_diff"].append(float((a.float() - b.float()).abs().max()))
    for a, b in zip(mem_tf, st_tf):
        result["teacher_forced_equal"].append(bool(a.dtype == b.dtype and torch.equal(a, b)))
        result["teacher_forced_max_abs_diff"].append(float((a.float() - b.float()).abs().max()))
    result["passed"] = all(result["greedy_equal"]) and all(result["teacher_forced_equal"])
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage", help="checkpoint key coverage of the reference")
    c.add_argument("--checkpoint", required=True)
    v = sub.add_parser("validate", help="streaming vs in-memory, bit for bit")
    v.add_argument("--checkpoint", required=True)
    v.add_argument("--layers", type=int, default=4)
    v.add_argument("--dtype", choices=["float32", "bfloat16"], required=True)
    v.add_argument("--index-topk", type=int, default=None)
    v.add_argument("--short-prompts-only", action="store_true")
    v.add_argument("--out", required=True)
    g = sub.add_parser("goldens", help="compute and cache the goldens of every test case of a model")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--out", required=True, help="also torch.save the raw result here")
    for q in (c, v, g):
        q.add_argument("--threads", type=int, default=0)
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    hf_dir = resolve_hf_dir(args.checkpoint)
    if args.cmd == "coverage":
        print(json.dumps(check_key_coverage(args.checkpoint, hf_dir), indent=1))
        return
    tokenizer = load_tokenizer(args.checkpoint)
    if args.cmd == "validate":
        prompts = PROMPTS if args.short_prompts_only else short_case_prompts(tokenizer)
        res = validate_streaming(args.checkpoint, args.layers, getattr(torch, args.dtype), prompts,
                                 tokenizer, index_topk=args.index_topk)
        print(json.dumps(res, indent=1))
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        if not res["passed"]:
            sys.exit(1)
        return
    # goldens: one pass over all prompts of the model's cases, then one cache
    # entry per case (each prompt runs alone, so its numbers do not depend on
    # the other prompts of the pass).
    model_id = model_id_of(args.checkpoint)
    cases = {"short": short_case_prompts(tokenizer)}
    if model_id == K31_MODEL_ID:
        cases["k31_sparse"] = k31_sparse_case_prompts(tokenizer)
    allp = [x for ps in cases.values() for x in ps]
    print(f"[KimiRef] {model_id}: prompt tokens {[tokenize(tokenizer, x).shape[1] for x in allp]}")
    t0 = time.time()
    res = compute_goldens(args.checkpoint, torch.bfloat16, OUTPUT_LENGTH, allp, tokenizer, hf_dir)
    res["reference"]["wall_s"] = time.time() - t0
    torch.save(res, args.out)
    start = 0
    for name, ps in cases.items():
        idx = list(range(start, start + len(ps)))
        start += len(ps)
        part = _slice_goldens(res, idx)
        got = cached_goldens(args.checkpoint, ps, tokenizer, precomputed=part)
        assert all(torch.equal(a, b) for a, b in zip(got["fp32_logits"], part["fp32_logits"]))
        print(f"[KimiRef] cached {name}: {len(ps)} prompts")
    print(json.dumps(res["reference"], indent=1, default=str))


if __name__ == "__main__":
    main()
