# SPDX-License-Identifier: Apache-2.0
"""``vision.Inkling2VisionTower`` against Hugging Face's ``Inkling2VisionModel`` (``pooler_output``) on a tiny random
config, loaded from a real-format checkpoint: a tiny ``Inkling2LoopForConditionalGeneration`` is written with
``save_pretrained`` (which applies the reverse of HF's conversion map, giving ``model.visual.backbone.*`` names) and
its ``model.visual.*`` tensors are loaded into the tower. Four images packed in one HF call, fp32 and fp64, and TP=2
(the two ranks' partial outputs summed). Needs transformers 5.27+ (``inkling2`` and ``inkling2_loop``)."""

import sys

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
try:
    from transformers.models.inkling2 import configuration_inkling2 as VC
    from transformers.models.inkling2_loop import configuration_inkling2_loop as C
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M
except ImportError:  # pragma: no cover
    pytest.skip("transformers without inkling2 / inkling2_loop", allow_module_level=True)

from safetensors.torch import load_file

from inkling2_neuron.vision import PREFIX, Inkling2VisionTower

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import tiny_checkpoint as TC  # noqa: E402

VISION = dict(hidden_size=128, num_hidden_layers=2, num_attention_heads=2, projection_hidden_dim=256,
              text_hidden_size=192)
GRIDS = [(3, 5), (2, 7), (1, 1), (6, 4)]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    t = C.Inkling2LoopTextConfig()
    for k, v in TC.TEXT.items():
        setattr(t, k, v)
    t.hidden_size = VISION["text_hidden_size"]
    t.layer_types = ["hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(t.num_hidden_layers)]
    v = VC.Inkling2VisionConfig(**VISION)
    cfg = C.Inkling2LoopConfig(text_config=t.to_dict(), vision_config=v.to_dict())
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = M.Inkling2LoopForConditionalGeneration(cfg).eval()
    hf = model.model.vision_tower
    hf.config._attn_implementation = "eager"
    with torch.no_grad():
        for n, p in hf.named_parameters():
            p.normal_(0, 0.05) if p.ndim > 1 or "embedding" in n else p.add_(0.05 * torch.randn_like(p))
    out = tmp_path_factory.mktemp("tiny_mm")
    model.save_pretrained(out, safe_serialization=True)
    ckpt = {k: t for k, t in load_file(str(out / "model.safetensors")).items() if k.startswith(PREFIX)}
    assert len(ckpt) == 4 + 2 + 18 * VISION["num_hidden_layers"] + 2
    assert PREFIX + "backbone.embeddings.position_embedding" in ckpt  # checkpoint naming, not HF's
    g = torch.Generator().manual_seed(1)
    px = torch.rand(sum(r * c for r, c in GRIDS), 40, 40, 3, generator=g, dtype=torch.float64) * 2 - 1
    return hf, v.to_dict(), ckpt, px


def hf_out(hf, px, dtype):
    hf = hf.to(dtype)
    thw = torch.tensor([[1, r, c] for r, c in GRIDS])
    with torch.no_grad():
        return hf(pixel_values=px.to(dtype), image_grid_thw=thw).pooler_output


def tower(vcfg, ckpt, dtype, rank=0, size=1):
    t = Inkling2VisionTower(vcfg, tp_rank=rank, tp_size=size, dtype=dtype,
                            all_reduce=None if size == 1 else (lambda x: x))
    t.load_state_dict_from_checkpoint(ckpt)
    return t


def rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.float64, 1e-6)])
def test_tower_vs_hf(setup, dtype, tol):
    hf, vcfg, ckpt, px = setup
    ref = hf_out(hf, px, dtype)
    out = tower(vcfg, ckpt, dtype).forward_packed(px.to(dtype), GRIDS)
    assert out.shape == ref.shape == (sum(r * c for r, c in GRIDS), VISION["text_hidden_size"])
    assert out.dtype == dtype
    r = rel(out, ref)
    print(f"{dtype}: max|diff| / max|ref| = {r:.3e} (max|ref| {ref.abs().max().item():.3e})")
    assert r <= tol


def test_tower_list_input_and_per_image(setup):
    hf, vcfg, ckpt, px = setup
    t = tower(vcfg, ckpt, torch.float32)
    sizes = [r * c for r, c in GRIDS]
    imgs = list(zip(px.float().split(sizes), GRIDS))
    full = t(imgs)
    # images are independent: each image alone gives its own rows of the batched result
    for (p, g), part in zip(imgs, full.split(sizes)):
        torch.testing.assert_close(t([(p, g)]), part, atol=1e-6, rtol=0)


def test_tp2_partials_sum_to_full(setup):
    hf, vcfg, ckpt, px = setup
    dt = torch.float64
    full = tower(vcfg, ckpt, dt).forward_packed(px, GRIDS)
    ranks = [tower(vcfg, ckpt, dt, r, 2) for r in range(2)]

    # a real all-reduce: run the two ranks in lock step, summing at each reduction point
    def run_tp(reduce_output):
        import threading
        barrier = threading.Barrier(2)
        slots, outs = [None, None], [None, None]

        def make_reduce(rank):
            def reduce(x):
                slots[rank] = x
                barrier.wait()
                s = slots[0] + slots[1]
                barrier.wait()
                return s
            return reduce

        def work(rank):
            ranks[rank].all_reduce = make_reduce(rank)
            outs[rank] = ranks[rank].forward_packed(px, GRIDS, reduce_output=reduce_output)

        th = [threading.Thread(target=work, args=(r,)) for r in range(2)]
        [x.start() for x in th]
        [x.join() for x in th]
        return outs

    partial = run_tp(reduce_output=False)
    r = rel(partial[0] + partial[1], full)
    print(f"TP=2 partial sum vs TP=1: {r:.3e}")
    assert r <= 1e-5
    reduced = run_tp(reduce_output=True)
    assert rel(reduced[0], full) <= 1e-5 and rel(reduced[1], full) <= 1e-5
    # and against HF directly
    assert rel(partial[0] + partial[1], hf_out(hf, px, dt)) <= 1e-6


def test_loader_rejects_bad_keys(setup):
    _, vcfg, ckpt, _ = setup
    t = Inkling2VisionTower(vcfg, dtype=torch.float32)
    bad = dict(ckpt)
    bad.pop(PREFIX + "proj_in.weight")
    with pytest.raises(KeyError):
        t.load_state_dict_from_checkpoint(bad)
    bad = dict(ckpt)
    bad[PREFIX + "backbone.extra"] = torch.zeros(1)
    with pytest.raises(KeyError):
        t.load_state_dict_from_checkpoint(bad)
