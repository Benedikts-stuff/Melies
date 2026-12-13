from pathlib import Path

import numpy as np
import pytest

from melies.picasscii.frames import LayerFrame, read_mlf, write_mlf
from melies.picasscii.glyphs import GLYPHS


def _random_frame(rng: np.random.Generator, rows: int, cols: int) -> LayerFrame:
    def u8(*shape: int) -> np.ndarray:
        return rng.integers(0, 256, size=shape, dtype=np.uint8)

    return LayerFrame(
        dots=u8(rows * 2, cols * 2, 3), color=u8(rows, cols, 3), aux=u8(rows, cols, 2)
    )


def test_mlf_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    frames = [_random_frame(rng, 120, 208) for _ in range(3)]
    path = tmp_path / "clip.mlf"

    assert write_mlf(path, frames, fps=16.0) == 3

    meta, loaded = read_mlf(path)
    assert (meta["rows"], meta["cols"], meta["dotsPerCell"]) == (120, 208, 2)
    for a, b in zip(frames, loaded, strict=True):
        for field in ("dots", "color", "aux"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_no_frames_leave_no_unreadable_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.mlf"
    path.write_bytes(b"an older clip")

    assert write_mlf(path, [], fps=16.0) == 0
    assert not path.exists()


def test_truncated_frame_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected"):
        LayerFrame.from_bytes(b"\0" * 10, 120, 208)


def test_palette_has_no_solid_blocks() -> None:
    assert not set("█▀▄▌▐") & set(GLYPHS)
    assert GLYPHS[0] == " "
