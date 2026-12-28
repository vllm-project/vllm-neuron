# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Plain torch transcription of the HF AliceAI model, for the CPU tests.

The HF model of ``yandex/AliceAI-Foundation-80B-A3B-Base`` is remote code
(``modeling_alice_ai.py``). This module repeats its math with the same dtype
at each step, so the CPU tests need no network access and no remote code:

  - RMSNorm in float32, rounded to the input dtype. The zero-centered norms
    scale by ``1 + weight``.
  - Full attention: q_proj gives ``[query | gate]`` per head, zero-centered
    Q/K norms, rotate-half partial RoPE, eager attention with float32 scores
    and softmax, then ``output * sigmoid(gate)`` and o_proj.
  - KDA: depthwise causal convs and SiLU, an L2 norm of q and k, the per-dim
    decay ``-exp(a_log_bias) * softplus(alpha + dt_bias)``, the delta rule
    one token at a time in float32, o_norm and the sigmoid output gate.
  - MoE: a float32 sigmoid router with the correction bias for selection,
    normalized top-k weights in the model dtype, each expert output weighted
    and added to a model-dtype sum, and a shared expert with a sigmoid gate.
  - The block attention residual: a softmax over depth of the completed
    blocks and the current partial block.

``AliceAIReference.forward`` runs one full sequence (no cache) and returns
the logits of every position.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def _rms_norm(x, weight, eps, zero_centered=False):
    dtype = x.dtype
    xf = x.float()
    normalized = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    scale = 1.0 + weight.float() if zero_centered else weight.float()
    return (normalized * scale).to(dtype)


def _mix(sources, query_weight, norm_weight, eps):
    stacked = torch.stack(sources, dim=0)
    keys = _rms_norm(stacked, norm_weight, eps)
    scores = F.linear(keys.float(), query_weight.float()).squeeze(-1)
    weights = scores.softmax(dim=0).to(stacked.dtype).unsqueeze(-1)
    return (stacked * weights).sum(dim=0)


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rotary(x, cos, sin):
    rotary_dim = cos.shape[-1]
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rot = rot * cos + _rotate_half(rot) * sin
    return torch.cat((rot, rest), dim=-1)


class AliceAIReference(torch.nn.Module):
    """The HF AliceAI math over one full sequence, in ``dtype``."""

    def __init__(self, config: dict, weights: dict[str, torch.Tensor], dtype):
        super().__init__()
        self.cfg = config
        self.dtype = dtype
        self.w = {k: v.to(dtype) for k, v in weights.items()}
        c = config
        self.layer_types = c.get("layer_types") or [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(c["num_hidden_layers"])
        ]
        self.eps = c.get("rms_norm_eps", 1e-6)
        rotary_dim = int(c["head_dim"] * c.get("partial_rotary_factor", 0.25))
        self.inv_freq = 1.0 / (
            c.get("rope_theta", 1000000.0)
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )

    @classmethod
    def from_checkpoint(cls, path: str, dtype) -> AliceAIReference:
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        weights = {}
        for name in sorted(os.listdir(path)):
            if name.endswith(".safetensors"):
                weights.update(load_file(os.path.join(path, name)))
        return cls(config, weights, dtype)

    # -- Sublayers ------------------------------------------------------------

    def attention(self, p, x, cos, sin):
        c, w = self.cfg, self.w
        b, s, _ = x.shape
        nh, nkv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q, gate = (
            F.linear(x, w[f"{p}.q_proj.weight"]).view(b, s, nh, 2 * d).chunk(2, dim=-1)
        )
        gate = gate.reshape(b, s, nh * d)
        k = F.linear(x, w[f"{p}.k_proj.weight"]).view(b, s, nkv, d)
        v = F.linear(x, w[f"{p}.v_proj.weight"]).view(b, s, nkv, d)
        q = _rms_norm(q, w[f"{p}.q_norm.weight"], self.eps, True).transpose(1, 2)
        k = _rms_norm(k, w[f"{p}.k_norm.weight"], self.eps, True).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * d**-0.5
        mask = torch.ones(s, s, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probs = scores.softmax(dim=-1).to(q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(b, s, nh * d)
        out = out * torch.sigmoid(gate)
        return F.linear(out, w[f"{p}.o_proj.weight"])

    def kda(self, p, x):
        c, w = self.cfg, self.w
        b, s, _ = x.shape
        nh, kd, vd = (
            c["linear_num_key_heads"],
            c["linear_key_head_dim"],
            c["linear_value_head_dim"],
        )
        kernel = c["linear_conv_kernel_dim"]

        def conv(h, name):
            weight = w[f"{p}.{name}.weight"]
            out = F.conv1d(
                h.transpose(1, 2), weight, padding=kernel - 1, groups=weight.shape[0]
            )
            return F.silu(out[..., :s]).transpose(1, 2)

        q = conv(F.linear(x, w[f"{p}.q_proj.weight"]), "q_conv1d").view(b, s, nh, kd)
        k = conv(F.linear(x, w[f"{p}.k_proj.weight"]), "k_conv1d").view(b, s, nh, kd)
        v = conv(F.linear(x, w[f"{p}.v_proj.weight"]), "v_conv1d").view(b, s, nh, vd)
        gate = F.linear(
            F.linear(x, w[f"{p}.g_a_proj.weight"]), w[f"{p}.g_b_proj.weight"]
        )
        alpha = F.linear(
            F.linear(x, w[f"{p}.f_a_proj.weight"]), w[f"{p}.f_b_proj.weight"]
        ).view(b, s, nh, kd)
        beta = F.linear(x, w[f"{p}.b_proj.weight"])

        qf = F.normalize(q.float(), dim=-1) * kd**-0.5
        kf = F.normalize(k.float(), dim=-1)
        g = -w[f"{p}.a_log_bias"].float().exp().view(1, 1, nh, 1) * F.softplus(
            alpha.float() + w[f"{p}.dt_bias"].float().view(1, 1, nh, kd)
        )
        beta = beta.float().sigmoid()
        if c.get("kda_allow_negative_eigenvalues", False):
            beta = beta * 2.0
        state = qf.new_zeros(b, nh, kd, vd)
        outputs = []
        for t in range(s):
            state = state * g[:, t].exp().unsqueeze(-1)
            pred = torch.einsum("bhk,bhkv->bhv", kf[:, t], state)
            delta = (v[:, t].float() - pred) * beta[:, t].unsqueeze(-1)
            state = state + torch.einsum("bhk,bhv->bhkv", kf[:, t], delta)
            outputs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
        out = torch.stack(outputs, dim=1).to(v.dtype)
        out = _rms_norm(out, w[f"{p}.o_norm.weight"], self.eps)
        out = out * torch.sigmoid(gate.view_as(out))
        return F.linear(out.flatten(-2), w[f"{p}.o_proj.weight"])

    def moe(self, p, x):
        c, w = self.cfg, self.w
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        logits = F.linear(flat.float(), w[f"{p}.gate.weight"].float())
        scores = logits.sigmoid()
        bias = w.get(f"{p}.gate.e_score_correction_bias")
        selection = scores if bias is None else scores + bias
        indices = selection.topk(c["num_experts_per_tok"], dim=-1).indices
        weights = scores.gather(-1, indices)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(flat.dtype)
        gate_up = w[f"{p}.experts.gate_up_proj"]
        down = w[f"{p}.experts.down_proj"]
        routed = torch.zeros_like(flat)
        for e in range(c["num_experts"]):
            tokens, slots = torch.where(indices == e)
            if tokens.numel() == 0:
                continue
            g, u = F.linear(flat[tokens], gate_up[e]).chunk(2, dim=-1)
            out = F.linear(F.silu(g) * u, down[e])
            out = out * weights[tokens, slots, None]
            routed.index_add_(0, tokens, out.to(routed.dtype))
        shared = F.linear(
            F.silu(F.linear(flat, w[f"{p}.shared_expert.gate_proj.weight"]))
            * F.linear(flat, w[f"{p}.shared_expert.up_proj.weight"]),
            w[f"{p}.shared_expert.down_proj.weight"],
        )
        shared = shared * torch.sigmoid(
            F.linear(flat, w[f"{p}.shared_expert_gate.weight"])
        )
        return (routed + shared).reshape(shape)

    # -- Model ----------------------------------------------------------------

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return the ``[B, T, vocab]`` logits of the ``[B, T]`` token ids."""
        c, w, eps = self.cfg, self.w, self.eps
        embeds = F.embedding(input_ids, w["model.embed_tokens.weight"])
        positions = torch.arange(input_ids.shape[1]).unsqueeze(0).float()
        freqs = torch.einsum("bi,j->bij", positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)

        block = c.get("block_attn_res_block_size", 4)
        completed = [embeds]
        partial = None
        for i, layer_type in enumerate(self.layer_types):
            p = f"model.layers.{i}"
            if i > 0 and i % block == 0:
                completed.append(partial)
                partial = None
            if i == 0:
                mixed = embeds
            else:
                sources = completed if partial is None else [*completed, partial]
                mixed = _mix(
                    sources,
                    w[f"{p}.attn_res_proj.weight"],
                    w[f"{p}.attn_res_norm_weight"],
                    eps,
                )
            mixed = _rms_norm(mixed, w[f"{p}.input_layernorm.weight"], eps, True)
            if layer_type == "linear_attention":
                out = self.kda(f"{p}.linear_attn", mixed)
            else:
                out = self.attention(f"{p}.self_attn", mixed, cos, sin)
            partial = out if partial is None else partial + out
            mixed = _mix(
                [*completed, partial],
                w[f"{p}.mlp_res_proj.weight"],
                w[f"{p}.mlp_res_norm_weight"],
                eps,
            )
            mixed = _rms_norm(
                mixed, w[f"{p}.post_attention_layernorm.weight"], eps, True
            )
            partial = partial + self.moe(f"{p}.mlp", mixed)
        sources = completed if partial is None else [*completed, partial]
        hidden = _mix(
            sources,
            w["model.attnres_final.res_proj.weight"],
            w["model.attnres_final.res_norm_weight"],
            eps,
        )
        hidden = _rms_norm(hidden, w["model.norm.weight"], eps, True)
        return F.linear(hidden, w["lm_head.weight"])
