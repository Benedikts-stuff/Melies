from pathlib import Path

import numpy as np
import torch

from melies.picasscii.decoder import PicassciiDecoder
from melies.picasscii.frames import LayerFrame

TINY_CONFIG = {
    "width": 32,
    "latent_blocks": 2,
    "attention_every": 1,
    "heads": 2,
    "mid_width": 16,
    "mid_blocks": 1,
    "fine_width": 8,
    "fine_blocks": 1,
}

LATENTS = (1, 16, 3, 6, 10)
GRID = (24, 40)
DOTS = (48, 80)
FRAMES = 9


def _tiny_model() -> PicassciiDecoder:
    torch.manual_seed(0)
    return PicassciiDecoder(**TINY_CONFIG).eval()


def test_output_shapes_and_value_ranges() -> None:
    model = _tiny_model()
    with torch.no_grad():
        out = model(torch.randn(*LATENTS))

    assert out.dots.shape == (1, 3, FRAMES, *DOTS)
    assert out.color.shape == (1, 3, FRAMES, *GRID)
    assert out.aux.shape == (1, 2, FRAMES, *GRID)
    for tensor in (out.dots, out.color, out.aux):
        assert bool((tensor >= 0).all() and (tensor <= 1).all())


def test_causality() -> None:
    model = _tiny_model()
    z = torch.randn(*LATENTS)
    perturbed = z.clone()
    perturbed[:, :, 2] += 3.0

    with torch.no_grad():
        base = model(z)
        alt = model(perturbed)

    assert torch.equal(base.dots[:, :, :5], alt.dots[:, :, :5])
    assert torch.equal(base.color[:, :, :5], alt.color[:, :, :5])
    assert not torch.equal(base.dots[:, :, 8], alt.dots[:, :, 8])


def test_default_parameter_count() -> None:
    assert 35e6 < PicassciiDecoder().num_parameters < 60e6


def test_to_frames_roundtrip() -> None:
    model = _tiny_model()
    with torch.no_grad():
        out = model(torch.randn(*LATENTS))

    frames = out.to_frames()
    assert len(frames) == FRAMES
    for frame in frames:
        assert frame.dots.shape == (*DOTS, 3) and frame.dots.dtype == np.uint8
        assert frame.color.shape == (*GRID, 3)
        assert frame.aux.shape == (*GRID, 2)

        parsed = LayerFrame.from_bytes(frame.to_bytes(), *GRID)
        for field in ("dots", "color", "aux"):
            np.testing.assert_array_equal(getattr(parsed, field), getattr(frame, field))


def test_save_and_load_pretrained(tmp_path: Path) -> None:
    model = _tiny_model()
    model.save_pretrained(tmp_path)

    loaded = PicassciiDecoder.from_pretrained(tmp_path)
    assert loaded.config == model.config

    z = torch.randn(*LATENTS)
    with torch.no_grad():
        expected = model(z)
        actual = loaded(z)

    for field in ("dots", "color", "aux"):
        assert torch.equal(getattr(expected, field), getattr(actual, field))


def test_logits_are_forward_before_the_sigmoid() -> None:
    model = _tiny_model()
    z = torch.randn(*LATENTS)

    with torch.no_grad():
        out, raw = model(z), model.logits(z)

    for layer, logit in ((out.dots, raw.dots), (out.color, raw.color), (out.aux, raw.aux)):
        assert torch.allclose(layer, torch.sigmoid(logit))


def test_batch_samples_are_decoded_independently() -> None:
    model = _tiny_model()
    z = torch.randn(2, *LATENTS[1:])

    with torch.no_grad():
        both = model(z).dots
        alone = model(z[1:]).dots

    assert torch.allclose(both[1:], alone, atol=1e-5)


def test_stream_in_pieces_equals_the_whole_film() -> None:
    model = _tiny_model()
    for conv in model._causal_convs():
        torch.nn.init.normal_(conv.conv.weight, std=0.2)
    for parameter in model.parameters():
        if parameter.ndim == 1 and parameter.abs().max() < 1e-3:
            torch.nn.init.constant_(parameter, 0.5)  # layer scales start near zero
    z = torch.randn(1, 16, 7, 6, 10)

    with torch.no_grad():
        whole = model(z)
        model.start_stream()
        pieces = [model.stream(z[:, :, start:stop]) for start, stop in ((0, 3), (3, 4), (4, 7))]

    assert [piece.dots.shape[2] for piece in pieces] == [9, 4, 12]
    for name in ("dots", "color", "aux"):
        joined = torch.cat([getattr(piece, name) for piece in pieces], dim=2)
        assert torch.allclose(joined, getattr(whole, name), atol=1e-5)
    assert torch.allclose(model(z).dots, whole.dots)
