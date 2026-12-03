# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent torch reference of PLaMo-2 for the golden logits.

The HF ``modeling_plamo.py`` remote code needs the ``mamba_ssm`` and
``causal_conv1d`` packages, even on CPU, and its ``forward`` refuses the
``cache_position`` argument that the golden generator passes. This module is a
transcription of the HF math in plain torch with the call interface of an HF
causal LM, so ``get_cached_reference_goldens`` can load it as a
``model_loader``. It does not import the model code in ``src/``. It reads
``config.json`` and the safetensors files directly.

The transcription follows the HF path with a cache, the path that HF
``generate`` runs:

- ``_rms_norm`` computes the statistics in float32, casts to the input dtype,
  then multiplies by ``offset + weight``.
- Attention applies a weightless RMS norm to Q and K, multiplies by the
  per-head ``q_weight`` and ``k_weight``, applies RoPE with
  ``rope_local_theta`` and runs causal SDPA.
- Mamba runs the depthwise causal conv with SiLU (``causal_conv1d_ref``), the
  B/C/dt projection with weightless RMS norms, and one selective state update
  for each token (``selective_state_update_ref``): the SSM state is float32,
  and the output is ``(state . C + D * x) * silu(z)``.
- The MLP is ``down(silu(gate) * up)``. The LM head is tied to the embedding.

``dtype`` selects the parameter and activation dtype. ``torch.float32`` gives
the FP32 baseline. ``torch.bfloat16`` casts every parameter to bfloat16, as HF
does when it loads the model in bfloat16, and rounds at the same points as
the HF code.
"""

import json
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

PRE_OFFSET = 1.0
POST_MIXER_OFFSET = 1.0 / 5
POST_MLP_OFFSET = 1.0 / (5**1.5)
QK_NORM_EPS = 1e-6


def load_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def is_mamba_layer(cfg: dict, i: int) -> bool:
    """HF ``is_mamba``."""
    if not cfg.get("mamba_enabled", True):
        return False
    step = cfg["mamba_step"]
    n = cfg["num_hidden_layers"]
    if n <= step // 2:
        return i != n - 1
    return (i % step) != (step // 2)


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


def rms_norm(x: torch.Tensor, weight, eps: float, offset: float = 1.0) -> torch.Tensor:
    """HF ``_rms_norm``."""
    dtype = x.dtype
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    x = xf.to(dtype)
    if weight is not None:
        x = (offset + weight) * x
    return x


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rope_cos_sin(
    seq_len: int, head_dim: int, base: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF ``RotaryEmbedding``: float32 tables, cast to the activation dtype."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len, dtype=inv_freq.dtype)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class Plamo2Reference(torch.nn.Module):
    """Pure-torch PLaMo-2 with the call interface of an HF causal LM.

    ``forward(input_ids, past_key_values=..., ...)`` takes ``[1, T]`` token ids
    and returns an object with ``logits`` (``[1, T, vocab]``) and
    ``past_key_values`` (the cache to pass to the next call).

    Args:
        checkpoint_dir: Directory with ``config.json`` and the safetensors.
        dtype: Parameter and activation dtype.
    """

    def __init__(self, checkpoint_dir: str, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = load_config(checkpoint_dir)
        cfg = self.cfg
        self.config = SimpleNamespace(**cfg)
        self.dtype = dtype
        self.num_layers = cfg["num_hidden_layers"]
        self.hidden = cfg["hidden_size"]
        self.head_dim = cfg["hidden_size_per_head"]
        self.eps = cfg["rms_norm_eps"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.m_heads = cfg["mamba_num_heads"]
        self.d_state = cfg["mamba_d_state"]
        self.d_conv = cfg["mamba_d_conv"]
        self.dt_dim = max(64, self.hidden // 16)
        self.rope_base = cfg.get("rope_local_theta", 10000)
        self.vocab = cfg["vocab_size"]
        self.w = {k: v.to(dtype) for k, v in read_tensors(checkpoint_dir).items()}

    def _p(self, i: int, name: str) -> torch.Tensor:
        return self.w[f"model.layers.layers.{i}.{name}"]

    # -- Mixers -------------------------------------------------------------

    def attention(self, i: int, h: torch.Tensor, cache: dict, start: int):
        """h: [T, H]. The cache keeps K (after the norm, before RoPE) and V."""
        T, Dh = h.shape[0], self.head_dim
        qkv = F.linear(h, self._p(i, "mixer.qkv_proj.weight"))
        q, k, v = torch.split(
            qkv, [self.n_heads * Dh, self.n_kv * Dh, self.n_kv * Dh], dim=-1
        )
        q = q.view(T, self.n_heads, Dh).transpose(0, 1)
        k = k.view(T, self.n_kv, Dh).transpose(0, 1)
        v = v.view(T, self.n_kv, Dh).transpose(0, 1)
        q = rms_norm(q, None, QK_NORM_EPS) * self._p(i, "mixer.q_weight")[:, None, :]
        k = rms_norm(k, None, QK_NORM_EPS) * self._p(i, "mixer.k_weight")[:, None, :]

        key = ("attn", i)
        if key in cache:
            k = torch.cat([cache[key][0], k], dim=1)
            v = torch.cat([cache[key][1], v], dim=1)
        cache[key] = (k, v)

        S = k.shape[1]
        cos, sin = rope_cos_sin(S, Dh, self.rope_base, v.dtype)
        q = q * cos[start : start + T] + rotate_half(q) * sin[start : start + T]
        k = k * cos + rotate_half(k) * sin

        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=0)
        v = v.repeat_interleave(rep, dim=0)
        # HF passes an additive float mask in the activation dtype.
        qpos = torch.arange(start, start + T)[:, None]
        allowed = torch.arange(S)[None, :] <= qpos
        mask = torch.zeros(T, S, dtype=v.dtype).masked_fill(~allowed, float("-inf"))
        out = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attn_mask=mask[None, None]
        ).squeeze(0)
        out = out.transpose(0, 1).reshape(T, self.n_heads * Dh)
        return F.linear(out, self._p(i, "mixer.o_proj.weight"))

    def mamba(self, i: int, h: torch.Tensor, cache: dict) -> torch.Tensor:
        """h: [T, H]. The cache keeps the (conv, ssm) state of the layer."""
        T = h.shape[0]
        Dh, nh, N = self.head_dim, self.m_heads, self.d_state
        channels = nh * Dh
        dtype = h.dtype
        key = ("mamba", i)
        if key in cache:
            conv_state, ssm_state = cache[key]
        else:
            conv_state = torch.zeros(channels, self.d_conv - 1, dtype=dtype)
            ssm_state = torch.zeros(nh, Dh, N, dtype=torch.float32)

        zx = F.linear(h, self._p(i, "mixer.in_proj.weight")).view(T, nh, 2 * Dh)
        z, x = torch.split(zx, [Dh, Dh], dim=-1)

        # causal_conv1d_ref: a conv in the weight dtype, then SiLU.
        w = self._p(i, "mixer.conv1d.weight")  # [C, 1, K]
        xs = torch.cat([conv_state, x.reshape(T, channels).T], dim=-1)  # [C, K-1+T]
        x_conv = F.conv1d(xs.unsqueeze(0), w, padding=0, groups=channels)[0]
        conv_state = xs[:, -(self.d_conv - 1) :].clone()
        x = F.silu(x_conv).to(dtype).T  # [T, C]

        bcdt = F.linear(x, self._p(i, "mixer.bcdt_proj.weight"))
        Bm, Cm, dt = torch.split(bcdt, [N, N, self.dt_dim], dim=-1)
        dt = rms_norm(dt, None, self.eps) * self._p(i, "mixer.dt_norm_weight")
        Bm = rms_norm(Bm, None, self.eps) * self._p(i, "mixer.B_norm_weight")
        Cm = rms_norm(Cm, None, self.eps) * self._p(i, "mixer.C_norm_weight")
        dt = F.linear(dt, self._p(i, "mixer.dt_proj.weight"))  # [T, nh]

        # selective_state_update_ref, one token at a time.
        A = -torch.exp(self._p(i, "mixer.A_log").float())  # [nh]
        D = self._p(i, "mixer.D").float()
        dt_bias = self._p(i, "mixer.dt_bias").float()
        xh = x.view(T, nh, Dh)
        ys = []
        for t in range(T):
            dt_t = F.softplus(dt[t] + dt_bias)  # [nh] float32
            dA = torch.exp(dt_t[:, None, None] * A[:, None, None])
            dB = dt_t[:, None, None] * Bm[t][None, None, :]
            ssm_state = ssm_state * dA + dB * xh[t][:, :, None]
            y = torch.einsum("hdn,n->hd", ssm_state.to(Cm.dtype), Cm[t])
            y = y + (xh[t] * D[:, None]).to(y.dtype)
            ys.append((y * F.silu(z[t])).to(dtype))
        y = torch.stack(ys, dim=0).reshape(T, channels)
        cache[key] = (conv_state, ssm_state)
        return F.linear(y, self._p(i, "mixer.out_proj.weight"))

    def mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        gu = F.linear(h, self._p(i, "mlp.gate_up_proj.weight"))
        gate, up = gu.chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self._p(i, "mlp.down_proj.weight"))

    # -- Layers and model -----------------------------------------------------

    def layer(self, i: int, h: torch.Tensor, cache: dict, start: int):
        r = h
        x = rms_norm(h, self._p(i, "pre_mixer_norm.weight"), self.eps, PRE_OFFSET)
        if is_mamba_layer(self.cfg, i):
            x = self.mamba(i, x, cache)
        else:
            x = self.attention(i, x, cache, start)
        x = rms_norm(
            x, self._p(i, "post_mixer_norm.weight"), self.eps, POST_MIXER_OFFSET
        )
        h = r + x
        r = h
        x = rms_norm(h, self._p(i, "pre_mlp_norm.weight"), self.eps, PRE_OFFSET)
        x = self.mlp(i, x)
        x = rms_norm(x, self._p(i, "post_mlp_norm.weight"), self.eps, POST_MLP_OFFSET)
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
        emb = self.w["model.embed_tokens.weight"]
        h = emb[input_ids[0].to(torch.long)]
        for i in range(self.num_layers):
            h = self.layer(i, h, cache, start)
        h = rms_norm(h, self.w["model.norm.weight"], self.eps, PRE_OFFSET)
        logits = F.linear(h, emb)[None, :, : self.vocab]
        cache["len"] = start + input_ids.shape[1]
        return SimpleNamespace(logits=logits, past_key_values=cache)


def load_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """``model_loader`` for ``get_cached_reference_goldens``."""
    del config
    return Plamo2Reference(model_checkpoint, dtype).eval()
