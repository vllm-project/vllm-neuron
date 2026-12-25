# SPDX-License-Identifier: Apache-2.0
"""Mel front end and encoder weight mapping of IndicCanary. CPU only.

Checks:

1. The feature extractor normalizes each mel bin over the valid frames (mean 0,
   unit standard deviation), zeroes the frames after the valid length, and
   gives the same valid frames for a clip alone and padded in a batch.
2. With ``INDIC_TRANSCRIBE_CHECKPOINT_DIR`` set to a local snapshot of the
   checkpoint, the extractor equals the checkpoint's own
   ``feature_extraction_indic_canary.py`` on a synthetic clip (skipped
   otherwise).
3. ``checkpoint_state_dict`` folds each BatchNorm into its depthwise conv
   exactly (eval-mode conv + BatchNorm against the folded conv, fp32).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/indic_transcribe/test/unit -v
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_indic_transcribe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()


def _extractor():
    fe_mod = _local_src.load("feature_extractor")
    fe = fe_mod.IndicCanaryFeatureExtractor()
    # A deterministic mel filterbank stand-in; the checkpoint's comes from
    # feature_extractor.safetensors.
    g = torch.Generator().manual_seed(0)
    fe.fb.copy_(torch.rand(fe.fb.shape, generator=g))
    return fe.eval()


def _clip(seconds, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(16000 * seconds)) / 16000.0
    return (
        0.3 * torch.sin(2 * torch.pi * 440.0 * t)
        + 0.05 * torch.randn(t.shape, generator=g)
    ).float()


def test_feature_normalization_and_padding():
    fe = _extractor()
    a, b = _clip(1.7, 1), _clip(3.2, 2)
    batch = torch.zeros(2, b.numel())
    batch[0, : a.numel()] = a
    batch[1] = b
    feats, lens = fe(batch, torch.tensor([a.numel(), b.numel()]))
    assert feats.shape[:2] == (2, 128)
    assert lens.tolist() == [a.numel() // 160 + 1, b.numel() // 160 + 1]
    n0 = int(lens[0])
    valid = feats[0, :, :n0]
    assert torch.allclose(valid.mean(dim=1), torch.zeros(128), atol=1e-4)
    assert torch.allclose(valid.std(dim=1), torch.ones(128), atol=1e-3)
    assert torch.count_nonzero(feats[0, :, n0:]) == 0


def test_too_short_audio_is_rejected():
    fe = _extractor()
    with pytest.raises(ValueError, match="shorter than one hop"):
        fe(torch.zeros(1, 100), torch.tensor([100]))


@pytest.mark.skipif(
    not os.environ.get("INDIC_TRANSCRIBE_CHECKPOINT_DIR"),
    reason="set INDIC_TRANSCRIBE_CHECKPOINT_DIR to a local checkpoint snapshot",
)
def test_feature_extractor_matches_checkpoint_code():
    ckpt = os.environ["INDIC_TRANSCRIBE_CHECKPOINT_DIR"]
    spec = importlib.util.spec_from_file_location(
        "contrib_indic_transcribe_hf_fe",
        os.path.join(ckpt, "feature_extraction_indic_canary.py"),
    )
    hf_fe_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf_fe_mod)
    hf_fe = hf_fe_mod.IndicCanaryFeatureExtractor.from_pretrained(ckpt)
    ours = _local_src.load(
        "feature_extractor"
    ).IndicCanaryFeatureExtractor.from_pretrained(ckpt)
    wav = _clip(4.3, 3).view(1, -1)
    lens = torch.tensor([wav.shape[1]])
    ref, ref_lens = hf_fe(wav, lens)
    got, got_lens = ours(wav, lens)
    assert got_lens.tolist() == [int(x) for x in ref_lens]
    n = int(got_lens[0])
    assert torch.allclose(got[0, :, :n], ref[0, :, :n].float(), atol=1e-5)


def test_batch_norm_folds_into_depthwise_conv():
    encoder = _local_src.load("encoder")
    d, k = 16, 9
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    p = "layers.0."
    tensors = {}
    for ours, theirs in (
        ("conv0", 0),
        ("conv2", 2),
        ("conv3", 3),
        ("conv5", 5),
        ("conv6", 6),
    ):
        tensors[f"pre_encode.conv.{theirs}.weight"] = r(4)
        tensors[f"pre_encode.conv.{theirs}.bias"] = r(4)
    tensors["pre_encode.out.weight"], tensors["pre_encode.out.bias"] = r(d, 4), r(d)
    for n in (
        "norm_feed_forward1",
        "norm_self_att",
        "norm_conv",
        "norm_feed_forward2",
        "norm_out",
    ):
        tensors[f"{p}{n}.weight"], tensors[f"{p}{n}.bias"] = r(d), r(d)
    for ff in ("feed_forward1", "feed_forward2"):
        for lin in ("linear1", "linear2"):
            tensors[f"{p}{ff}.{lin}.weight"], tensors[f"{p}{ff}.{lin}.bias"] = (
                r(d, d),
                r(d),
            )
    for lin in ("linear_q", "linear_k", "linear_v", "linear_out"):
        tensors[f"{p}self_attn.{lin}.weight"], tensors[f"{p}self_attn.{lin}.bias"] = (
            r(d, d),
            r(d),
        )
    tensors[f"{p}self_attn.linear_pos.weight"] = r(d, d)
    tensors[f"{p}self_attn.pos_bias_u"], tensors[f"{p}self_attn.pos_bias_v"] = (
        r(2, 8),
        r(2, 8),
    )
    c = f"{p}conv."
    tensors[f"{c}pointwise_conv1.weight"], tensors[f"{c}pointwise_conv1.bias"] = (
        r(2 * d, d, 1),
        r(2 * d),
    )
    tensors[f"{c}pointwise_conv2.weight"], tensors[f"{c}pointwise_conv2.bias"] = (
        r(d, d, 1),
        r(d),
    )
    tensors[f"{c}depthwise_conv.weight"], tensors[f"{c}depthwise_conv.bias"] = (
        r(d, 1, k),
        r(d),
    )
    bn = torch.nn.BatchNorm1d(d, eps=1e-5).eval()
    with torch.no_grad():
        bn.weight.copy_(r(d))
        bn.bias.copy_(r(d))
        bn.running_mean.copy_(r(d))
        bn.running_var.copy_(r(d).abs() + 0.5)
    for name in ("weight", "bias", "running_mean", "running_var"):
        tensors[f"{c}batch_norm.{name}"] = getattr(bn, name).detach().clone()

    sd = encoder.IndicCanaryAudioEncoder.checkpoint_state_dict(tensors, num_layers=1)

    assert sd[f"{c}pointwise1.weight"].shape == (2 * d, d)
    assert sd[f"{c}pointwise2.weight"].shape == (d, d)
    x = r(1, d, 40)
    conv = lambda w, b: torch.nn.functional.conv1d(x, w, b, padding=k // 2, groups=d)
    reference = bn(
        conv(tensors[f"{c}depthwise_conv.weight"], tensors[f"{c}depthwise_conv.bias"])
    )
    folded = conv(sd[f"{c}depthwise.weight"], sd[f"{c}depthwise.bias"])
    assert torch.allclose(folded, reference, atol=1e-5)
