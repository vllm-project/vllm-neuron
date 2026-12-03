# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent torch reference of BailingMoeV3 for the golden logits.

The HF ``modeling_bailing_moe_v3.py`` remote code imports the ``fla``
(flash-linear-attention) package, which needs CUDA and Triton, so it does not
run on a CPU host. This module is a transcription of the HF math in plain
torch with the call interface of an HF causal LM, so
``get_cached_reference_goldens`` can load it as a ``model_loader``. It does
not import the model code in ``src/``. It reads ``config.json`` and the
safetensors files directly.

The transcription follows the HF path with a cache, the path that HF
``generate`` runs:

- RMSNorm computes the statistics in FP32, casts to the input dtype, then
  multiplies by the weight.
- MLA: ``q_b(q_a_norm(q_a(x)))``, the latent ``kv_a_norm(c_kv)`` through
  ``kv_b`` for the no-RoPE keys and the values, default RoPE on the 64 rotary
  channels with the interleaved weight layout, eager attention (the scores in
  the activation dtype, the softmax in FP32), and the sigmoid gate of each
  head before ``dense``.
- KDA: the short causal convolutions with SiLU on q, k and v, the gate
  ``lower_bound * sigmoid(exp(A_log) * (f + dt_bias))``, and the delta rule of
  the fla kernels one token at a time in FP32 (L2-normed q and k, query scale
  ``head_dim ** -0.5``), then ``rmsnorm(o) * w * sigmoid(g)`` and ``o_proj``.
- MoE: the sigmoid router in FP32 with the expert bias and group-limited
  top-k (``topk`` and ``scatter``, as in HF), the selected experts, the
  weighted sum in FP32, and the shared expert.

``dtype`` selects the parameter and activation dtype. ``torch.float32`` gives
the FP32 baseline. ``torch.bfloat16`` casts the checkpoint tensors to
bfloat16 and rounds at the same points as the HF code. ``A_log`` and
``dt_bias`` stay FP32: the HF KDA module creates them as FP32 parameters, and
``from_pretrained`` keeps the dtype of each parameter that the module
creates. The router weight and the expert bias are created in the model dtype,
so they are bfloat16 here.
"""

import json
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

L2NORM_EPS = 1e-6
# Checkpoint tensors that the HF modules create in FP32 in every model dtype.
FP32_TENSOR_SUFFIXES = (".A_log", ".dt_bias")


def load_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def is_mla_layer(cfg: dict, i: int) -> bool:
    """HF ``BailingMoeV3DecoderLayer.attention_layer_type == "attention"``."""
    group = cfg["layer_group_size"]
    n = cfg["num_hidden_layers"]
    return (i + 1) % group == 0 or i >= n // group * group


def is_moe_layer(cfg: dict, i: int) -> bool:
    return cfg.get("num_experts") is not None and i >= cfg["first_k_dense_replace"]


def read_tensors(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    """Read every tensor of the checkpoint with ``safe_open``."""
    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    out = {}
    for name in files:
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                out[key] = f.get_tensor(key)
    return out


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """HF ``BailingMoeV3RMSNorm``."""
    dtype = x.dtype
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rope_cos_sin(
    positions: torch.Tensor, dim: int, base: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF ``BailingMoeV3RotaryEmbedding`` (default RoPE): FP32 tables, cast to dtype."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim)
    )
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rope_interleave(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """HF ``apply_rotary_pos_emb_interleave`` for ``x [H, T, d]``."""
    h, t, d = x.shape
    x = x.view(h, t, d // 2, 2).transpose(3, 2).reshape(h, t, d)
    return x * cos[None] + rotate_half(x) * sin[None]


class BailingMoeV3Reference(torch.nn.Module):
    """Pure-torch BailingMoeV3 with the call interface of an HF causal LM.

    ``forward(input_ids, past_key_values=..., ...)`` takes ``[1, T]`` token ids
    and returns an object with ``logits`` (``[1, T, vocab]``, FP32) and
    ``past_key_values`` (the cache to pass to the next call).

    Args:
        checkpoint_dir: Directory with ``config.json`` and the safetensors.
        dtype: Parameter and activation dtype.
    """

    def __init__(self, checkpoint_dir: str, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = load_config(checkpoint_dir)
        self.config = SimpleNamespace(**self.cfg)
        self.dtype = dtype
        cfg = self.cfg
        self.num_layers = cfg["num_hidden_layers"]
        self.eps = cfg["rms_norm_eps"]
        self.heads = cfg["num_attention_heads"]
        self.head_dim = cfg["head_dim"]
        self.conv_size = cfg["short_conv_kernel_size"]
        self.lower_bound = float(cfg["kda_lower_bound"])
        self.q_nope = cfg["qk_nope_head_dim"]
        self.q_rope = cfg["qk_rope_head_dim"]
        self.v_dim = cfg["v_head_dim"]
        self.kv_rank = cfg["kv_lora_rank"]
        self.scaling = (self.q_nope + self.q_rope) ** -0.5
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        self.rope_theta = float(rope.get("rope_theta", cfg.get("rope_theta")))
        self.vocab = cfg["vocab_size"]
        self.w = {
            k: v.to(torch.float32 if k.endswith(FP32_TENSOR_SUFFIXES) else dtype)
            for k, v in read_tensors(checkpoint_dir).items()
        }

    def _p(self, i: int, name: str) -> torch.Tensor:
        return self.w[f"model.layers.{i}.{name}"]

    # -- Mixers -------------------------------------------------------------

    def mla(self, i: int, h: torch.Tensor, cache: dict, start: int) -> torch.Tensor:
        """h: [T, hidden]. The cache keeps the keys (after RoPE) and the values."""
        t, nh = h.shape[0], self.heads
        p = "attention."
        q = F.linear(
            rms_norm(
                F.linear(h, self._p(i, p + "q_a_proj.weight")),
                self._p(i, p + "q_a_layernorm.weight"),
                self.eps,
            ),
            self._p(i, p + "q_b_proj.weight"),
        )
        q = q.view(t, nh, self.q_nope + self.q_rope).transpose(0, 1)  # [H, T, qk]
        q_pass, q_rot = torch.split(q, [self.q_nope, self.q_rope], dim=-1)
        ckv = F.linear(h, self._p(i, p + "kv_a_proj_with_mqa.weight"))
        k_pass, k_rot = torch.split(ckv, [self.kv_rank, self.q_rope], dim=-1)
        kv = F.linear(
            rms_norm(k_pass, self._p(i, p + "kv_a_layernorm.weight"), self.eps),
            self._p(i, p + "kv_b_proj.weight"),
        )
        kv = kv.view(t, nh, self.q_nope + self.v_dim).transpose(0, 1)
        k_pass, v = torch.split(kv, [self.q_nope, self.v_dim], dim=-1)

        positions = torch.arange(start, start + t)
        cos, sin = rope_cos_sin(positions, self.q_rope, self.rope_theta, h.dtype)
        q_rot = rope_interleave(q_rot, cos, sin)
        k_rot = rope_interleave(k_rot[None], cos, sin).expand(nh, t, self.q_rope)
        q = torch.cat((q_pass, q_rot), dim=-1)
        k = torch.cat((k_pass, k_rot), dim=-1)

        key = ("mla", i)
        if key in cache:
            k = torch.cat([cache[key][0], k], dim=1)
            v = torch.cat([cache[key][1], v], dim=1)
        cache[key] = (k, v)

        s = k.shape[1]
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scaling
        allowed = torch.arange(s)[None, :] <= positions[:, None]
        mask = torch.zeros(t, s, dtype=scores.dtype).masked_fill(
            ~allowed, torch.finfo(scores.dtype).min
        )
        probs = torch.softmax(scores + mask, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v).transpose(0, 1)  # [T, H, v]
        gate = torch.sigmoid(F.linear(h, self._p(i, p + "g_proj.weight")).float())
        out = out * gate.to(h.dtype)[:, :, None]
        return F.linear(out.reshape(t, nh * self.v_dim), self._p(i, p + "dense.weight"))

    def _conv(self, i: int, name: str, x: torch.Tensor, cache: dict) -> torch.Tensor:
        """fla ``ShortConvolution`` with SiLU. x: [T, D]. Keeps the last W - 1 inputs."""
        w = self._p(i, f"attention.{name}.weight")  # [D, 1, W]
        key = ("conv", i, name)
        prev = cache.get(key)
        if prev is None:
            prev = torch.zeros(self.conv_size - 1, x.shape[1], dtype=x.dtype)
        xs = torch.cat([prev, x], dim=0)  # [W - 1 + T, D]
        cache[key] = xs[-(self.conv_size - 1) :].clone()
        y = F.conv1d(xs.T[None].float(), w.float(), groups=x.shape[1])[0]
        return F.silu(y).to(x.dtype).T

    def kda(self, i: int, h: torch.Tensor, cache: dict) -> torch.Tensor:
        """h: [T, hidden]. The cache keeps the conv inputs and the FP32 state."""
        t, nh, d = h.shape[0], self.heads, self.head_dim
        p = "attention."
        q = self._conv(
            i, "q_conv1d", F.linear(h, self._p(i, p + "q_proj.weight")), cache
        )
        k = self._conv(
            i, "k_conv1d", F.linear(h, self._p(i, p + "k_proj.weight")), cache
        )
        v = self._conv(
            i, "v_conv1d", F.linear(h, self._p(i, p + "v_proj.weight")), cache
        )
        g = F.linear(h, self._p(i, p + "f_proj.weight")).view(t, nh, d)
        beta = torch.sigmoid(F.linear(h, self._p(i, p + "b_proj.weight")).float())

        a = torch.exp(self._p(i, p + "A_log").float()).view(nh, 1)
        dt_bias = self._p(i, p + "dt_bias").float().view(nh, d)
        gk = self.lower_bound * torch.sigmoid(a * (g.float() + dt_bias))
        qf = q.view(t, nh, d).float()
        kf = k.view(t, nh, d).float()
        qf = qf / torch.sqrt(qf.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
        kf = kf / torch.sqrt(kf.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
        qf = qf * d**-0.5
        vf = v.view(t, nh, d).float()

        key = ("state", i)
        state = cache.get(key)
        if state is None:
            state = torch.zeros(nh, d, d, dtype=torch.float32)
        outs = []
        for s in range(t):
            state = state * torch.exp(gk[s])[:, :, None]
            u = beta[s][:, None] * (vf[s] - torch.einsum("hkv,hk->hv", state, kf[s]))
            state = state + kf[s][:, :, None] * u[:, None, :]
            outs.append(torch.einsum("hkv,hk->hv", state, qf[s]))
        cache[key] = state
        o = torch.stack(outs, dim=0).to(v.dtype)  # [T, H, d]

        gate = F.linear(h, self._p(i, p + "g_proj.weight")).view(t, nh, d)
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)
        of = of * self._p(i, p + "o_norm.weight").float() * torch.sigmoid(gate.float())
        o = of.to(o.dtype).reshape(t, nh * d)
        return F.linear(o, self._p(i, p + "o_proj.weight"))

    # -- MLP and MoE ----------------------------------------------------------

    def mlp(self, prefix: str, h: torch.Tensor) -> torch.Tensor:
        gate = F.linear(h, self.w[prefix + "gate_proj.weight"])
        up = F.linear(h, self.w[prefix + "up_proj.weight"])
        return F.linear(F.silu(gate) * up, self.w[prefix + "down_proj.weight"])

    def route(self, i: int, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """HF ``BailingMoeV3Gate``: return ``(topk_idx, topk_weight)``."""
        cfg = self.cfg
        t = h.shape[0]
        n_group, topk_group = cfg["n_group"], cfg["topk_group"]
        logits = F.linear(h.float(), self._p(i, "mlp.gate.weight").float())
        scores = torch.sigmoid(logits)
        routing = scores + self._p(i, "mlp.gate.expert_bias")
        group_scores = routing.view(t, n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(t, n_group, cfg["num_experts"] // n_group)
            .reshape(t, -1)
        )
        masked = routing.masked_fill(~score_mask.bool(), float("-inf"))
        topk_idx = torch.topk(masked, k=cfg["num_experts_per_tok"], dim=-1)[1]
        weight = torch.gather(scores, 1, topk_idx)
        if cfg["num_experts_per_tok"] > 1:
            weight = weight / (weight.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx, weight * cfg["routed_scaling_factor"]

    def moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        topk_idx, topk_weight = self.route(i, h)
        out = torch.zeros(h.shape, dtype=torch.float32)
        for e in torch.unique(topk_idx).tolist():
            rows, slots = torch.nonzero(topk_idx == e, as_tuple=True)
            y = self.mlp(f"model.layers.{i}.mlp.experts.{e}.", h[rows])
            out.index_add_(0, rows, y.float() * topk_weight[rows, slots][:, None])
        out = out.to(h.dtype)
        if self.cfg.get("num_shared_experts"):
            out = out + self.mlp(f"model.layers.{i}.mlp.shared_experts.", h)
        return out

    # -- Layers and model -----------------------------------------------------

    def layer(self, i: int, h: torch.Tensor, cache: dict, start: int) -> torch.Tensor:
        r = h
        x = rms_norm(h, self._p(i, "input_layernorm.weight"), self.eps)
        if is_mla_layer(self.cfg, i):
            x = self.mla(i, x, cache, start)
        else:
            x = self.kda(i, x, cache)
        h = r + x
        r = h
        x = rms_norm(h, self._p(i, "post_attention_layernorm.weight"), self.eps)
        if is_moe_layer(self.cfg, i):
            x = self.moe(i, x)
        else:
            x = self.mlp(f"model.layers.{i}.mlp.", x)
        return r + x

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: dict | None = None,
        cache_position=None,
        return_dict: bool = True,
        use_cache: bool = True,
        **kwargs,
    ) -> SimpleNamespace:
        """Run ``[1, T]`` new tokens after the cached ones."""
        del cache_position, return_dict, use_cache, kwargs
        if input_ids.shape[0] != 1:
            raise ValueError("The reference runs one sequence at a time.")
        cache = {"len": 0} if past_key_values is None else past_key_values
        start = cache["len"]
        h = self.w["model.word_embeddings.weight"][input_ids[0].to(torch.long)]
        for i in range(self.num_layers):
            h = self.layer(i, h, cache, start)
        h = rms_norm(h, self.w["model.norm.weight"], self.eps)
        logits = F.linear(h, self.w["lm_head.weight"]).float()[None]
        cache["len"] = start + input_ids.shape[1]
        return SimpleNamespace(logits=logits, past_key_values=cache)


def load_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """``model_loader`` for ``get_cached_reference_goldens``."""
    del config
    return BailingMoeV3Reference(model_checkpoint, dtype).eval()
