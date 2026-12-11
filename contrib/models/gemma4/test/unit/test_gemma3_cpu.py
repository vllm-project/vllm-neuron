# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Gemma 3 on the shared Gemma 3 / Gemma 4 definition. Pure torch + transformers, no vLLM, no NKI.

``model.py`` needs vLLM, so these tests run the pieces it is built from (``config.py``, ``torch_ops.py``,
``kernels/decode_torch.py``), wired in the order ``model.py`` wires them (TP=1), against Hugging Face
``Gemma3ForCausalLM`` in float32:

- a tiny random Gemma 3 (6 layers, sliding + full, window 8, linear RoPE x8, ``query_pre_attn_scalar`` != head_dim,
  random RMSNorm weights so the ``1 + w`` fold matters): prefill logits of every position, and decode logits of the
  last token through the model's decode attention over a window-trimmed frame (with ``swa_kv_pos_offset``);
- negative controls: no ``1 + w`` fold, no linear RoPE scaling, softmax scale 1.0, no window;
- config parsing over the four Gemma 3 Hub configs (1b/4b/12b/27b), checkpoint-prefix detection, registration;
- the Gemma 4 path is unchanged (geometry, weight names, norm/RoPE ops bit for bit against the previous code).

Run: ``pytest --noconftest test/unit/test_gemma3_cpu.py`` (the package conftest needs vLLM).
"""

import importlib
import importlib.util
import pathlib
import sys
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
_PKG = "_gemma_shared_cpu"


def _load(name):
    """Import ``src/<name>.py`` without running the package ``register()`` path (it needs vLLM)."""
    if _PKG not in sys.modules:
        pkg = types.ModuleType(_PKG)
        pkg.__path__ = [str(_SRC)]
        sys.modules[_PKG] = pkg
    return importlib.import_module(f"{_PKG}.{name}")


cfgmod = _load("config")
ops = _load("torch_ops")
dec = _load("kernels.decode_torch")


# ---------------------------------------------------------------------------------------------------------------
# Hub configs (config.json of google/gemma-3-*-it, vision_config abbreviated)
# ---------------------------------------------------------------------------------------------------------------

_VISION = {
    "hidden_size": 1152,
    "model_type": "siglip_vision_model",
    "num_hidden_layers": 27,
}


def _mm(text):
    return {
        "architectures": ["Gemma3ForConditionalGeneration"],
        "model_type": "gemma3",
        "torch_dtype": "bfloat16",
        "image_token_index": 262144,
        "text_config": {"model_type": "gemma3_text", **text},
        "vision_config": _VISION,
    }


_LINEAR8 = {"factor": 8.0, "rope_type": "linear"}
HUB = {
    "gemma-3-1b-it": {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "torch_dtype": "bfloat16",
        "attn_logit_softcapping": None,
        "final_logit_softcapping": None,
        "head_dim": 256,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "intermediate_size": 6912,
        "max_position_embeddings": 32768,
        "num_attention_heads": 4,
        "num_hidden_layers": 26,
        "num_key_value_heads": 1,
        "query_pre_attn_scalar": 256,
        "rms_norm_eps": 1e-06,
        "rope_local_base_freq": 10000,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": 512,
        "sliding_window_pattern": 6,
        "vocab_size": 262144,
    },
    "gemma-3-4b-it": _mm(
        {
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 34,
            "rope_scaling": _LINEAR8,
            "sliding_window": 1024,
        }
    ),
    "gemma-3-12b-it": _mm(
        {
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_attention_heads": 16,
            "num_hidden_layers": 48,
            "num_key_value_heads": 8,
            "rope_scaling": _LINEAR8,
            "sliding_window": 1024,
        }
    ),
    "gemma-3-27b-it": _mm(
        {
            "head_dim": 128,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "num_attention_heads": 32,
            "num_hidden_layers": 62,
            "num_key_value_heads": 16,
            "query_pre_attn_scalar": 168,
            "rope_scaling": _LINEAR8,
            "sliding_window": 1024,
        }
    ),
}
# name: (layers, hidden, heads, kv_heads, head_dim, window, qpas, vocab, linear factor on full layers, max pos)
EXPECTED = {
    "gemma-3-1b-it": (26, 1152, 4, 1, 256, 512, 256, 262144, 1.0, 32768),
    "gemma-3-4b-it": (34, 2560, 8, 4, 256, 1024, 256, 262208, 8.0, 131072),
    "gemma-3-12b-it": (48, 3840, 16, 8, 256, 1024, 256, 262208, 8.0, 131072),
    "gemma-3-27b-it": (62, 5376, 32, 16, 128, 1024, 168, 262208, 8.0, 131072),
}


def _as_hf(raw):
    """The config object vLLM hands to from_configs (AutoConfig.for_model on the raw dict)."""
    raw = dict(raw)
    return transformers.AutoConfig.for_model(raw.pop("model_type"), **raw)


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "PretrainedConfig"])
@pytest.mark.parametrize("name", sorted(HUB))
def test_hub_config_parsing(name, as_object):
    layers, hidden, heads, kvh, hd, window, qpas, vocab, factor, maxpos = EXPECTED[name]
    src = _as_hf(HUB[name]) if as_object else HUB[name]
    cfg = cfgmod.Gemma4Config.from_configs(src)
    assert cfg.is_gemma3 and cfg.model_family == "gemma3"
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads) == (
        layers,
        hidden,
        heads,
    )
    assert (cfg.vocab_size, cfg.max_position_embeddings) == (vocab, maxpos)
    assert cfg.torch_dtype is torch.bfloat16
    assert cfg.final_logit_softcapping is None and cfg.attn_logit_softcapping is None
    assert cfg.norm_offset and not cfg.use_v_norm and not cfg.use_layer_scalar
    assert not cfg.attention_k_eq_v and not cfg.use_bidirectional_attention
    assert cfg.hidden_size_per_layer_input == 0 and cfg.tie_word_embeddings
    # 5 sliding : 1 full, full at i % 6 == 5
    assert len(cfg.layer_types) == layers
    assert [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"] == list(
        range(5, layers, 6)
    )
    for i in range(layers):
        g = cfg.layer_geometry(i)
        full = i % 6 == 5
        assert g.layer_type == ("full_attention" if full else "sliding_attention")
        assert (g.head_dim, g.num_kv_heads) == (hd, kvh)
        assert g.sliding_window == (None if full else window)
        assert g.rope_theta == (1e6 if full else 1e4)
        assert g.rope_linear_factor == (factor if full else 1.0)
        assert g.partial_rotary_factor == 1.0
        assert not g.k_eq_v and not g.v_norm
        assert g.scaling == pytest.approx(qpas**-0.5, rel=0, abs=0)


def test_hub_config_from_json_file(tmp_path):
    import json

    p = tmp_path / "config.json"
    p.write_text(json.dumps(HUB["gemma-3-12b-it"]))
    cfg = cfgmod.Gemma4Config.from_configs(str(p))
    assert (
        cfg.is_gemma3
        and cfg.num_hidden_layers == 48
        and cfg.layer_geometry(5).rope_linear_factor == 8.0
    )


def test_layer_override_env(monkeypatch):
    monkeypatch.setenv("GEMMA4_NUM_LAYERS", "7")
    cfg = cfgmod.Gemma4Config.from_configs(HUB["gemma-3-12b-it"])
    assert cfg.num_hidden_layers == 7 and len(cfg.layer_types) == 7


@pytest.mark.parametrize(
    "names, prefix",
    [
        (
            [
                "language_model.model.embed_tokens.weight",
                "language_model.model.layers.0.mlp.up_proj.weight",
                "vision_tower.vision_model.post_layernorm.weight",
                "multi_modal_projector.mm_soft_emb_norm.weight",
            ],
            "language_model.model.",
        ),  # Hub multimodal Gemma 3 (4b/12b/27b)
        (
            ["model.language_model.embed_tokens.weight", "model.vision_tower.x.weight"],
            "model.language_model.",
        ),  # Gemma 4 / transformers 5 re-export
        (
            ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"],
            "model.",
        ),  # gemma-3-1b-it
    ],
)
def test_checkpoint_prefix_detection(names, prefix):
    assert ops.detect_text_prefix(names) == prefix


def test_checkpoint_prefix_detection_fails_loudly():
    with pytest.raises(RuntimeError, match="No text decoder"):
        ops.detect_text_prefix(["vision_tower.a.weight"])


def test_registration_archs():
    spec = importlib.util.spec_from_file_location(
        "_gemma_shared_init", _SRC / "__init__.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # register() is not called: it needs vLLM
    assert "Gemma3ForConditionalGeneration" in mod.ARCHS
    assert {"Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"} <= set(mod.ARCHS)
    # Owned by contrib/models/gemma3 (rnj-1); registering it here would silently override that package.
    assert "Gemma3ForCausalLM" not in mod.ARCHS


# ---------------------------------------------------------------------------------------------------------------
# Gemma 4 unchanged
# ---------------------------------------------------------------------------------------------------------------

G4 = {
    "architectures": ["Gemma4ForConditionalGeneration"],
    "model_type": "gemma4",
    "torch_dtype": "bfloat16",
    "text_config": {
        "vocab_size": 262144,
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "num_hidden_layers": 6,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_global_key_value_heads": 4,
        "head_dim": 256,
        "global_head_dim": 512,
        "sliding_window": 1024,
        "final_logit_softcapping": 30.0,
        "attention_k_eq_v": True,
        "use_bidirectional_attention": "vision",
        "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    },
}


def test_gemma4_geometry_unchanged():
    cfg = cfgmod.Gemma4Config.from_configs(G4)
    assert (
        not cfg.is_gemma3
        and not cfg.norm_offset
        and cfg.use_v_norm
        and cfg.use_layer_scalar
    )
    assert cfg.query_pre_attn_scalar is None and cfg.final_logit_softcapping == 30.0
    assert (
        cfg.use_bidirectional_attention is False
    )  # Gemma 4's "vision" string is not read
    for i in range(6):
        g = cfg.layer_geometry(i)
        assert g.head_dim == cfg.get_layer_head_dim(i) == (512 if i == 5 else 256)
        assert g.num_kv_heads == cfg.get_layer_num_kv_heads(i) == (4 if i == 5 else 16)
        assert g.rope_theta == cfg.get_layer_rope_theta(i)
        assert (
            g.partial_rotary_factor
            == cfg.get_layer_partial_rotary_factor(i)
            == (0.25 if i == 5 else 1.0)
        )
        assert g.rope_linear_factor == 1.0 and g.scaling == 1.0 and g.v_norm
        assert g.k_eq_v == (i == 5)
        assert g.sliding_window == (None if i == 5 else 1024)


def _legacy_gemma4_mappings(n_layers, k_eq_v_layers):
    """The mapping the previous ``load_weights`` built (hard-coded Gemma 4 prefix)."""
    m = {}
    for layer_id in range(n_layers):
        p, t = f"model.language_model.layers.{layer_id}", f"model.layers.{layer_id}"
        v = "k_proj" if layer_id in k_eq_v_layers else "v_proj"
        m[f"{t}.self_attn.qkv_proj_weight"] = [
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.{v}.weight",
        ]
        m[f"{t}.self_attn.o_proj_weight"] = f"{p}.self_attn.o_proj.weight"
        for n in ("q_norm", "k_norm"):
            m[f"{t}.self_attn.{n}.weight"] = f"{p}.self_attn.{n}.weight"
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            m[f"{t}.{n}.weight"] = f"{p}.{n}.weight"
        for n in ("gate_proj", "up_proj", "down_proj"):
            m[f"{t}.mlp.{n}_weight"] = f"{p}.mlp.{n}.weight"
        m[f"{t}.layer_scalar"] = f"{p}.layer_scalar"
    m["model.embed_tokens.weight"] = "model.language_model.embed_tokens.weight"
    m["model.norm.weight"] = "model.language_model.norm.weight"
    m["lm_head.weight"] = "model.language_model.embed_tokens.weight"
    return m


def test_gemma4_weight_mappings_unchanged():
    got = ops.text_weight_mappings(
        6, "model.language_model.", k_eq_v_layers=[5], layer_scalar=True
    )
    assert got == _legacy_gemma4_mappings(6, {5})


def test_gemma4_norm_and_rope_bitwise_unchanged():
    """Default (Gemma 4) RMSNorm and RoPE are bit-identical to the previous implementation."""
    torch.manual_seed(0)
    x = torch.randn(7, 256).bfloat16()
    n = ops.Gemma4RMSNorm(256, 1e-6, torch.bfloat16)
    n.weight.data = (torch.rand(256) + 0.5).bfloat16()
    xf = x.float()
    legacy = n.weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    )
    assert torch.equal(n(x), legacy)

    pos = torch.tensor([0, 5, 1023, 4000], dtype=torch.int32)
    for hd, theta, prf in ((256, 1e4, 1.0), (512, 1e6, 0.25)):
        rope = ops.Gemma4RotaryEmbedding(hd, theta, prf)
        ra = int(prf * hd // 2)
        inv = 1.0 / (theta ** (torch.arange(0, 2 * ra, 2, dtype=torch.float) / hd))
        if hd // 2 - ra:
            inv = torch.cat([inv, torch.zeros(hd // 2 - ra)])
        f = (inv[:, None] @ pos[None, :].float()).transpose(0, 1)
        e = torch.cat((f, f), -1)
        c, s = rope(pos, torch.device("cpu"), torch.bfloat16)
        assert torch.equal(c, e.cos().bfloat16()) and torch.equal(s, e.sin().bfloat16())


# ---------------------------------------------------------------------------------------------------------------
# Tiny Gemma 3 vs Hugging Face (float32)
# ---------------------------------------------------------------------------------------------------------------

LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]
WINDOW, BLOCK, SEQ = 8, 4, 30
TINY = dict(
    vocab_size=96,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    query_pre_attn_scalar=24,
    sliding_window=WINDOW,
    layer_types=LAYER_TYPES,
    rope_scaling={"rope_type": "linear", "factor": 8.0},
    rope_theta=10000.0,
    rope_local_base_freq=100.0,
    max_position_embeddings=256,
    rms_norm_eps=1e-6,
)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    hf_cfg = transformers.Gemma3TextConfig(**TINY)
    hf_cfg._attn_implementation = "eager"
    hf = transformers.Gemma3ForCausalLM(hf_cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("norm.weight"):
                p.normal_(
                    0.0, 0.5
                )  # HF inits to 0 (1 + 0); random weights make the fold matter
            else:
                p.normal_(0.0, 0.15)
    raw = {"model_type": "gemma3_text", "torch_dtype": "float32", **TINY}
    cfg = cfgmod.Gemma4Config.from_configs(raw)
    assert cfg.torch_dtype is torch.float32
    ids = torch.randint(
        0, TINY["vocab_size"], (1, SEQ), generator=torch.Generator().manual_seed(1)
    )
    with torch.no_grad():
        ref = hf(input_ids=ids).logits[0].float()
    return hf, cfg, ids[0], ref


def _our_state_dict(hf, cfg, fold=True):
    """HF tensors -> our parameter names/layouts through the model's mapping (TP=1 loader: transpose)."""
    src = {k: v.detach().float() for k, v in hf.state_dict().items()}
    prefix = ops.detect_text_prefix(src)
    assert prefix == "model."
    maps = ops.text_weight_mappings(
        cfg.num_hidden_layers, prefix, layer_scalar=cfg.use_layer_scalar
    )
    sd = {}
    for ours, key in maps.items():
        if isinstance(key, list):
            sd[ours] = torch.cat([src[k] for k in key], 0).t().contiguous()
        elif ours.endswith(("proj_weight",)):
            sd[ours] = src[key].t().contiguous()
        else:
            sd[ours] = src[key].clone()
    if fold:
        assert ops.fold_norm_offset(sd) == 6 * cfg.num_hidden_layers + 1
    return sd


class _Net:
    """``model.py``'s forward at TP=1 from the shared torch pieces (prefill and one decode step)."""

    def __init__(self, cfg, sd, linear_rope=True, scale=True, window=True):
        self.cfg, self.sd = cfg, sd
        self.geo = []
        for i in range(cfg.num_hidden_layers):
            g = cfg.layer_geometry(i)
            if not linear_rope:
                g = g._replace(rope_linear_factor=1.0)
            if not scale:
                g = g._replace(scaling=1.0)
            if not window:
                g = g._replace(sliding_window=None)
            self.geo.append(g)

    def norm(self, name, x):
        n = ops.Gemma4RMSNorm(
            x.shape[-1],
            self.cfg.rms_norm_eps,
            torch.float32,
            fp32_scale=self.cfg.norm_offset,
        )
        n.weight.data = self.sd[name]
        return n(x)

    def qkv(self, i, x, pos):
        g, cfg, p = self.geo[i], self.cfg, f"model.layers.{i}.self_attn"
        nh, nkv, d, T = cfg.num_attention_heads, g.num_kv_heads, g.head_dim, x.shape[0]
        q, k, v = torch.tensor_split(
            x @ self.sd[f"{p}.qkv_proj_weight"], [nh * d, nh * d + nkv * d], -1
        )
        q = self.norm(f"{p}.q_norm.weight", q.view(T, nh, d).transpose(0, 1))
        k = self.norm(f"{p}.k_norm.weight", k.view(T, nkv, d).transpose(0, 1))
        v = v.view(T, nkv, d).transpose(0, 1)
        if g.v_norm:
            v = ops.Gemma4VNorm(d, cfg.rms_norm_eps)(v)
        rope = ops.Gemma4RotaryEmbedding(
            d, g.rope_theta, g.partial_rotary_factor, g.rope_linear_factor
        )
        cos, sin = rope(pos, x.device, x.dtype)
        q, k = ops.apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def block_tail(self, i, h, attn):
        p = f"model.layers.{i}"
        h = h + self.norm(
            f"{p}.post_attention_layernorm.weight",
            attn @ self.sd[f"{p}.self_attn.o_proj_weight"],
        )
        x = self.norm(f"{p}.pre_feedforward_layernorm.weight", h)
        m = ops.gelu_tanh(x @ self.sd[f"{p}.mlp.gate_proj_weight"]) * (
            x @ self.sd[f"{p}.mlp.up_proj_weight"]
        )
        return h + self.norm(
            f"{p}.post_feedforward_layernorm.weight",
            m @ self.sd[f"{p}.mlp.down_proj_weight"],
        )

    def embed(self, ids):
        return self.sd["model.embed_tokens.weight"][ids] * ops.bf16_rounded_embed_scale(
            self.cfg.hidden_size, self.cfg.torch_dtype
        )

    def head(self, h):
        logits = self.norm("model.norm.weight", h) @ self.sd["lm_head.weight"].t()
        cap = self.cfg.final_logit_softcapping
        return logits if cap is None else cap * torch.tanh(logits / cap)

    def prefill(self, ids, return_kv=False):
        pos = torch.arange(ids.shape[0], dtype=torch.int32)
        h, kv = self.embed(ids), []
        for i, g in enumerate(self.geo):
            q, k, v = self.qkv(
                i, self.norm(f"model.layers.{i}.input_layernorm.weight", h), pos
            )
            kv.append((k, v))
            groups = self.cfg.num_attention_heads // g.num_kv_heads
            a = ops.prefill_attention_torch(
                q, k, v, groups, g.scaling, g.sliding_window, torch.float32
            )
            h = self.block_tail(i, h, a.transpose(0, 1).reshape(ids.shape[0], -1))
        return (self.head(h), kv) if return_kv else self.head(h)

    def decode(self, ids, poison=50.0):
        """Last token of ``ids`` as one decode step over a paged cache filled by the prefill of ``ids[:-1]``.

        Sliding layers read the runner's window-trimmed frame (``window // block + 1`` blocks, start block as in
        ``_compute_swa_decode_tensors``; ``swa_kv_pos_offset`` = start * block); full layers read the whole table
        padded to a block multiple. Slots the step must not see hold ``poison``.
        """
        n = ids.shape[0]
        pos_new = n - 1
        _, kv = self.prefill(ids[:-1], return_kv=True)
        h = self.embed(ids[-1:])
        position = torch.tensor([pos_new], dtype=torch.int32)
        for i, g in enumerate(self.geo):
            q, k, v = self.qkv(
                i, self.norm(f"model.layers.{i}.input_layernorm.weight", h), position
            )
            kp, vp = kv[i]
            k_all, v_all = (
                torch.cat([kp, k], 1),
                torch.cat([vp, v], 1),
            )  # cache after write_kv
            if g.sliding_window is not None:
                frame_blocks = g.sliding_window // BLOCK + 1
                start = max(0, pos_new // BLOCK - frame_blocks + 1)
                offset = torch.tensor([start * BLOCK], dtype=torch.int32)
            else:
                frame_blocks = -(-n // BLOCK) + 1
                start, offset = 0, None
            s_ctx = frame_blocks * BLOCK
            kc = torch.full((g.num_kv_heads, s_ctx, g.head_dim), poison)
            vc = torch.full((g.num_kv_heads, s_ctx, g.head_dim), poison)
            lo, hi = start * BLOCK, min(n, start * BLOCK + s_ctx)
            kc[:, : hi - lo], vc[:, : hi - lo] = k_all[:, lo:hi], v_all[:, lo:hi]
            groups = self.cfg.num_attention_heads // g.num_kv_heads
            a = dec.grouped_decode_attention_torch(
                q,
                kc[None],
                vc[None],
                position,
                offset,
                1,
                1,
                s_ctx,
                g.num_kv_heads,
                groups,
                g.scaling,
                g.sliding_window,
            )
            h = self.block_tail(i, h, a)
        return self.head(h)[0]


def test_tiny_config_matches_hf(tiny):
    hf, cfg, _, _ = tiny
    for i, t in enumerate(LAYER_TYPES):
        g = cfg.layer_geometry(i)
        assert g.layer_type == t == hf.config.layer_types[i]
        assert g.sliding_window == hf.model.layers[i].self_attn.sliding_window
        assert g.scaling == hf.model.layers[i].self_attn.scaling
        inv = hf.model.rotary_emb.__getattr__(f"{t}_inv_freq")
        ours = ops.Gemma4RotaryEmbedding(
            g.head_dim, g.rope_theta, 1.0, g.rope_linear_factor
        )._compute_inv_freq("cpu")
        torch.testing.assert_close(ours, inv.float(), rtol=1e-6, atol=0)


def test_prefill_logits_match_hf(tiny):
    hf, cfg, ids, ref = tiny
    got = _Net(cfg, _our_state_dict(hf, cfg)).prefill(ids)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    assert ref.std() > 0.5  # logits are not degenerate


def test_decode_step_matches_hf(tiny):
    hf, cfg, ids, ref = tiny
    assert (
        SEQ - 1 > WINDOW + BLOCK
    )  # the window is full and the frame is trimmed (offset > 0)
    got = _Net(cfg, _our_state_dict(hf, cfg)).decode(ids)
    torch.testing.assert_close(got, ref[-1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "variant",
    [
        dict(fold=False),
        dict(linear_rope=False),
        dict(scale=False),
        dict(window=False),
    ],
    ids=["no-1+w-fold", "no-linear-rope", "scale-1.0", "no-window"],
)
def test_negative_controls(tiny, variant):
    """Each Gemma 3 feature is load-bearing: dropping it moves the logits far beyond the tolerance."""
    hf, cfg, ids, ref = tiny
    fold = variant.pop("fold", True)
    net = _Net(cfg, _our_state_dict(hf, cfg, fold=fold), **variant)
    assert (net.prefill(ids) - ref).abs().max() > 1e-2
    assert (net.decode(ids) - ref[-1]).abs().max() > 1e-2


def test_bf16_norm_fold_matches_hf():
    """bf16 checkpoint weight: float32 ``1 + w`` then the model's fp32-scale RMSNorm == HF Gemma3RMSNorm in bf16."""
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

    torch.manual_seed(3)
    hf = Gemma3RMSNorm(256, eps=1e-6)
    hf.weight.data = (torch.randn(256) * 0.3).bfloat16()
    x = torch.randn(5, 256).bfloat16()
    sd = {"model.layers.0.input_layernorm.weight": hf.weight.data.float()}
    ops.fold_norm_offset(sd)
    ours = ops.Gemma4RMSNorm(256, 1e-6, torch.float32, fp32_scale=True)
    ours.weight.data = sd["model.layers.0.input_layernorm.weight"]
    with torch.no_grad():
        assert torch.equal(ours(x), hf.to(torch.bfloat16)(x))


def test_bf16_embed_scale_rounding():
    # HF multiplies by sqrt(hidden) cast to the weight dtype: 3840 -> 61.9677 -> 62.0 in bf16.
    assert ops.bf16_rounded_embed_scale(3840, torch.bfloat16) == 62.0
    assert ops.bf16_rounded_embed_scale(3840, torch.float32) == pytest.approx(
        3840**0.5, rel=1e-7
    )
