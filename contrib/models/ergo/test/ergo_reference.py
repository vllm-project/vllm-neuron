# SPDX-License-Identifier: Apache-2.0
"""Independent pure-torch reference of the Ergo text model for the tests.

transformers 5.17 has no class for ``model_type`` ``ergo``, and an FP32 copy
of the 1.1T parameters would need about 4.4 TB of host memory. This module
implements the Ergo forward in plain torch, with no import of the Neuron
model:

- 64 layers. Layer ``i`` is global (no RoPE, full causal attention) when
  ``(i + 1) % global_attention_every_n_layers == 0``, otherwise local
  (interleaved RoPE, ``local_attention_window``-token sliding window);
- QK RMSNorm before RoPE, 64 Q heads and 8 KV heads of ``head_dim`` 128;
- sandwich norms and a learned residual mix
  ``sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual``, with the
  residual stream in FP32;
- layer 0: a dense ReLU^2 FFN. Layers 1..63: a sigmoid router with a
  selection bias over 256 experts, top-8, renormalized and scaled; non-gated
  ReLU^2 experts with a per-expert output RMSNorm before the weighted sum;
  a ReLU^2 shared expert whose output is RMS-normed before it is added;
- a separate LM head.

Memory: weights are read from the safetensors files on use (memory-mapped),
and the MXFP8 experts are dequantized only for the experts that the tokens
select. One pass over a prompt therefore never holds a dequantized copy of
the checkpoint. With a KV cache, a decode step reads 8 experts per layer.

Precision: ``dtype`` is the compute dtype of the matmuls and of the values
between them. The router, the norms and the residual stream stay in FP32,
and the softmax of the attention is in FP32.

FP8 KV cache: with ``kv_fp8=True`` the target-dtype pass stores K and V the
way the Neuron model does (scale 1, clamped to the Trn2 e4m3 range of
+-240, cast to ``float8_e4m3fn``). As in the engine: a prefill step writes
the cache first and its segmented attention reads every K and V from the
cache (quantized); a decode step attends to the cached tokens quantized and
to its own token unquantized.
"""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F

ARCHITECTURE = "ErgoForCausalLM"
MODEL_ID = "Amazon-FMR/Ergo-mxfp8"
#: The HF revision that the tests and the README pin.
REVISION = "b6194d88041d5270a533cafe46c3855cdc378edb"
#: A local snapshot of REVISION. When unset, the tests download REVISION.
CHECKPOINT_ENV = "ERGO_CHECKPOINT_DIR"
#: Largest finite e4m3 value on Trn2 (``vllm_neuron.utils.dtype_utils``).
TRN2_FP8_MAX = 240.0


class CheckpointWeights:
    """Read tensors of a safetensors checkpoint by name, on use."""

    def __init__(self, path: str):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.index = json.load(f)["weight_map"]
        self._files = {}

    def __call__(self, key: str) -> torch.Tensor:
        name = self.index[key]
        if name not in self._files:
            self._files[name] = self._safe_open(os.path.join(self.path, name), "pt")
        return self._files[name].get_tensor(key)


def dequant_mx(w8: torch.Tensor, s8: torch.Tensor) -> torch.Tensor:
    """MXFP8 to FP32: e4m3fn weight ``[..., K]``, UE8M0 scale per 32 along K."""
    scale = torch.exp2(s8.float() - 127.0)
    return (w8.float().unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2)


class ErgoReference:
    """Ergo forward with a per-sequence KV cache.

    Example:
        ref = ErgoReference(cfg, CheckpointWeights(path), torch.float32)
        cache = ref.new_cache()
        logits = ref.forward(prompt_ids, cache)  # [T, V] fp32
    """

    def __init__(
        self,
        cfg: dict,
        weights: CheckpointWeights,
        dtype: torch.dtype,
        kv_fp8: bool = False,
    ):
        self.cfg, self.W, self.dt, self.kv_fp8 = cfg, weights, dtype, kv_fp8
        self.H = cfg["hidden_size"]
        self.NH, self.NKV, self.HD = (
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
        )
        self.eps = cfg["rms_norm_eps"]
        self.top_k = cfg["num_experts_per_tok"]
        self.rsf = cfg["moe_routed_scaling_factor"] or 1.0
        self.win = cfg["local_attention_window"]
        self.g_every = cfg["global_attention_every_n_layers"]
        self.theta = cfg["rope_theta"]
        self.n_layers = cfg["num_hidden_layers"]
        self.n_dense = cfg["num_dense_blocks"]

    def new_cache(self) -> dict:
        return {"pos": 0, "k": [None] * self.n_layers, "v": [None] * self.n_layers}

    # -- helpers ------------------------------------------------------------
    def _w(self, key: str) -> torch.Tensor:
        return self.W(key).to(self.dt)

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), w.shape, w.float(), self.eps)

    def _relu2(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x.float()).square().to(self.dt)

    def _is_local(self, i: int) -> bool:
        return (i + 1) % self.g_every != 0

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Interleaved RoPE on ``x`` ``[T, heads, HD]`` (FP32)."""
        half = self.HD // 2
        inv = 1.0 / (
            self.theta ** (torch.arange(0, half, dtype=torch.float32) * 2 / self.HD)
        )
        ang = pos.float()[:, None] * inv[None, :]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x1 * cos + x0 * sin
        return out

    @staticmethod
    def _fp8(x: torch.Tensor) -> torch.Tensor:
        """Round-trip through the FP8 KV cache format of the Neuron model."""
        return x.clamp(-TRN2_FP8_MAX, TRN2_FP8_MAX).to(torch.float8_e4m3fn).float()

    @staticmethod
    def _res_coefs(s: torch.Tensor):
        s = s.float()
        sig = torch.sigmoid(s)
        rc = torch.where(
            s < 1.0,
            torch.sqrt(torch.clamp(1.0 - sig * sig, min=0.0)),
            sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
        )
        return sig, rc

    # -- blocks -------------------------------------------------------------
    def _attention(
        self, i: int, x: torch.Tensor, pos: torch.Tensor, cache: dict
    ) -> torch.Tensor:
        p = f"layers.{i}.attention."
        T, NH, NKV, HD = x.shape[0], self.NH, self.NKV, self.HD
        qkv = (x @ self._w(p + "wqkv.weight").t()).float()
        q, k, v = qkv.split([NH * HD, NKV * HD, NKV * HD], -1)
        q = (
            self._rms(q.view(T, NH, HD), self.W(p + "q_norm.weight"))
            .to(self.dt)
            .float()
        )
        k = (
            self._rms(k.view(T, NKV, HD), self.W(p + "k_norm.weight"))
            .to(self.dt)
            .float()
        )
        v = v.view(T, NKV, HD).to(self.dt).float()
        if self._is_local(i):
            q, k = self._rope(q, pos), self._rope(k, pos)
        q, k = q.to(self.dt).float(), k.to(self.dt).float()
        k_store, v_store = (self._fp8(k), self._fp8(v)) if self.kv_fp8 else (k, v)
        if cache["k"][i] is not None:
            k = torch.cat([cache["k"][i], k], 0)
            v = torch.cat([cache["v"][i], v], 0)
            k_store = torch.cat([cache["k"][i], k_store], 0)
            v_store = torch.cat([cache["v"][i], v_store], 0)
        cache["k"][i], cache["v"][i] = k_store, v_store
        if self.kv_fp8 and T > 1:  # prefill reads its own K/V back from the cache
            k, v = k_store, v_store
        kpos = torch.arange(k.shape[0])
        rep = NH // NKV
        kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = torch.einsum("thd,shd->hts", q, kk) * HD**-0.5
        mask = kpos[None, :] <= pos[:, None]
        if self._is_local(i):
            mask &= (pos[:, None] - kpos[None, :]) < self.win
        s = s.masked_fill(~mask[None], float("-inf"))
        o = (
            torch.einsum("hts,shd->thd", s.softmax(-1), vv)
            .to(self.dt)
            .reshape(T, NH * HD)
        )
        return o @ self._w(p + "wo.weight").t()

    def _dense(self, i: int, x: torch.Tensor) -> torch.Tensor:
        p = f"layers.{i}.feed_forward."
        return (
            self._relu2(x @ self._w(p + "up.weight").t())
            @ self._w(p + "down.weight").t()
        )

    def _moe(self, i: int, x: torch.Tensor):
        p = f"layers.{i}.feed_forward."
        scores = torch.sigmoid(x.float() @ self.W(p + "gate_kernel").float())
        sel = torch.topk(
            scores + self.W(p + "router_bias").float(), self.top_k, -1
        ).indices
        wts = scores.gather(-1, sel)
        wts = wts / wts.sum(-1, keepdim=True) * self.rsf
        up8, ups = self.W(p + "up_proj"), self.W(p + "up_proj_scale")
        dn8, dns = self.W(p + "down_proj"), self.W(p + "down_proj_scale")
        onorm = self.W(p + "expert_output_norm.scale").float()
        out = torch.zeros(x.shape[0], self.H, dtype=torch.float32)
        for e in sel.unique().tolist():
            rows, slot = (sel == e).nonzero(as_tuple=True)
            wu = dequant_mx(up8[e], ups[e]).to(self.dt)
            wd = dequant_mx(dn8[e], dns[e]).to(self.dt)
            y = (self._relu2(x[rows] @ wu.t()) @ wd.t()).float()
            y = (
                y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps) * onorm[e]
            ).to(self.dt)
            out.index_add_(0, rows, y.float() * wts[rows, slot][:, None])
        routed = out.to(self.dt)
        shared = self._relu2(x @ self._w(p + "shared_up_proj")) @ self._w(
            p + "shared_down_proj"
        )
        return routed, shared

    def _mix(self, branch, residual, i: int, which: str):
        p = f"layers.{i}."
        branch = self._rms(branch.float(), self.W(p + f"post_{which}_norm.weight"))
        bc, rc = self._res_coefs(self.W(p + f"post_{which}_residual.scale"))
        return bc * branch + rc * residual

    # -- forward ------------------------------------------------------------
    @torch.no_grad()
    def forward(self, ids: list[int], cache: dict) -> torch.Tensor:
        """Run ``ids`` after the cached tokens. Return FP32 logits ``[T, V]``."""
        start = cache["pos"]
        pos = torch.arange(start, start + len(ids))
        residual = self.W("tok_embeddings.weight")[torch.tensor(ids)].float()
        for i in range(self.n_layers):
            x = self._rms(residual, self.W(f"layers.{i}.attention_norm.weight")).to(
                self.dt
            )
            residual = self._mix(
                self._attention(i, x, pos, cache), residual, i, "attention"
            )
            f_in = self._rms(residual, self.W(f"layers.{i}.ffn_norm.weight")).to(
                self.dt
            )
            if i < self.n_dense:
                branch = self._dense(i, f_in)
            else:
                routed, shared = self._moe(i, f_in)
                s = shared.float()
                scale = self.W(
                    f"layers.{i}.feed_forward.shared_expert_output_norm.scale"
                ).float()
                s = (
                    s
                    * torch.rsqrt(s.square().mean(-1, keepdim=True) + self.eps)
                    * scale
                )
                branch = (routed.float() + s.to(self.dt).float()).to(self.dt)
            residual = self._mix(branch, residual, i, "ffn")
        cache["pos"] = start + len(ids)
        h = self._rms(residual, self.W("norm.weight")).to(self.dt)
        return (h @ self._w("output.weight").t()).float()


def greedy_logits(ref: ErgoReference, prompt: list[int], steps: int) -> torch.Tensor:
    """Run greedy generation. Return the logits as ``[steps, 1, V]``."""
    cache = ref.new_cache()
    out = []
    logits = ref.forward(prompt, cache)[-1]
    for step in range(steps):
        out.append(logits)
        if step + 1 < steps:
            logits = ref.forward([int(logits.argmax())], cache)[-1]
    return torch.stack(out).unsqueeze(1)


def teacher_forced_logits(
    ref: ErgoReference, prompt: list[int], teacher: list[int]
) -> torch.Tensor:
    """Feed the teacher tokens. Return the logits as ``[len(teacher), 1, V]``."""
    cache = ref.new_cache()
    out = [ref.forward(prompt, cache)[-1]]
    for tok in teacher[:-1]:
        out.append(ref.forward([int(tok)], cache)[-1])
    return torch.stack(out).unsqueeze(1)


def load_config(model_checkpoint: str, num_hidden_layers: int | None = None) -> dict:
    with open(os.path.join(model_checkpoint, "config.json")) as f:
        cfg = json.load(f)
    if num_hidden_layers is not None:
        cfg["num_hidden_layers"] = num_hidden_layers
    return cfg


def compute_ergo_goldens(
    model_checkpoint: str,
    dtype: torch.dtype,
    output_length: int,
    prompts: list[str],
    tokenizer,
    num_hidden_layers: int | None = None,
    kv_fp8: bool = False,
) -> dict:
    """Compute the FP32 baseline and the teacher-forced target-dtype logits.

    A ``compute_fn`` for ``get_cached_reference_goldens``. The return value
    has the format of ``generate_three_way_reference_logits``: ``input_ids``
    (a list of ``[[ids]]``), ``fp32_logits`` and ``dtype_logits`` (each
    ``[output_length, 1, V]``). The target-dtype pass is teacher-forced along
    the FP32 greedy sequence. With ``kv_fp8`` the target-dtype pass uses the
    FP8 KV cache of the engine; the FP32 baseline does not.
    """
    cfg = load_config(model_checkpoint, num_hidden_layers)
    weights = CheckpointWeights(model_checkpoint)
    fp32_ref = ErgoReference(cfg, weights, torch.float32)
    dtype_ref = ErgoReference(cfg, weights, dtype, kv_fp8=kv_fp8)
    input_ids, fp32_logits, dtype_logits = [], [], []
    for idx, prompt in enumerate(prompts):
        ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)[
            "input_ids"
        ].tolist()
        input_ids.append(ids)
        start = time.time()
        base = greedy_logits(fp32_ref, ids[0], output_length)
        teacher = base.argmax(dim=-1)[:, 0].tolist()
        print(
            f"[ErgoRef] Prompt {idx}: FP32 tokens {teacher} ({time.time() - start:.0f} s).",
            flush=True,
        )
        start = time.time()
        forced = teacher_forced_logits(dtype_ref, ids[0], teacher)
        print(
            f"[ErgoRef] Prompt {idx}: {dtype} teacher-forced pass ({time.time() - start:.0f} s).",
            flush=True,
        )
        fp32_logits.append(base)
        dtype_logits.append(forced)
    return {
        "input_ids": input_ids,
        "fp32_logits": fp32_logits,
        "dtype_logits": dtype_logits,
    }
