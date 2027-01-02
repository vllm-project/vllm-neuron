# SPDX-License-Identifier: Apache-2.0
"""The rewritten SNAC decoder against the ``snac`` package, with random weights."""

import pytest
import torch
from indic_speak_neuron import SnacConfig, SnacDecoder

snac = pytest.importorskip(
    "snac", reason="needs the reference package: pip install snac"
)

SMALL = {
    "sampling_rate": 24000,
    "encoder_dim": 8,
    "encoder_rates": [2, 4, 8, 8],
    "decoder_dim": 64,
    "decoder_rates": [8, 8, 4, 2],
    "attn_window_size": None,
    "codebook_size": 64,
    "codebook_dim": 8,
    "vq_strides": [4, 2, 1],
}


@pytest.mark.parametrize("depthwise", [True, False])
@pytest.mark.parametrize("noise", [None, "given"])
def test_matches_reference(monkeypatch, depthwise, noise):
    torch.manual_seed(0)
    config = {**SMALL, "depthwise": depthwise, "noise": True}
    reference = snac.SNAC(**config).eval()
    decoder = SnacDecoder.from_checkpoint(
        SnacConfig.from_dict(config), reference.state_dict()
    )
    codes = [torch.randint(0, 64, (2, 5 * n)) for n in (1, 2, 4)]
    draws = [torch.randn(shape) for shape in decoder.noise_shapes(2, 20)]
    given = None if noise is None else draws
    queue = [torch.zeros_like(x) if noise is None else x for x in draws]
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: queue.pop(0))
    with torch.no_grad():
        want, got = reference.decode(codes), decoder(codes, given)
    assert not queue and got.shape == (2, 1, 5 * 2048)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_local_attention_is_rejected():
    with pytest.raises(ValueError, match="local attention"):
        SnacConfig.from_dict(
            {**SMALL, "attn_window_size": 32, "depthwise": True, "noise": True}
        )
