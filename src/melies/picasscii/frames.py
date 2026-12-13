"""`.mlf` (Méliès Living Frames): the binary stylization-layer format for files and WebSockets.

Layout: ``b"MLF3"`` + little-endian ``uint32`` header length + UTF-8 JSON header, followed by
frames. Each frame is three ``uint8`` blocks; viewers dither and colorize them in a shader:

- ``dots``  ``(rows * 2, cols * 2, 3)``: tone, line strength, nearness (normalized disparity)
- ``color`` ``(rows, cols, 3)``: local scene color
- ``aux``   ``(rows, cols, 2)``: actor matte, emissive glow
"""

import json
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

MAGIC = b"MLF3"
DOTS_PER_CELL = 2
DOT_LAYERS, COLOR_LAYERS, AUX_LAYERS = 3, 3, 2
BYTES_PER_CELL = DOT_LAYERS * DOTS_PER_CELL**2 + COLOR_LAYERS + AUX_LAYERS

U8 = NDArray[np.uint8]


@dataclass(frozen=True)
class LayerFrame:
    """One quantized frame of stylization layers on a ``(rows, cols)`` cell grid."""

    dots: U8
    color: U8
    aux: U8

    def to_bytes(self) -> bytes:
        """Serializes the frame as three contiguous blocks."""
        planes = (self.dots, self.color, self.aux)
        return b"".join(np.ascontiguousarray(p, dtype=np.uint8).tobytes() for p in planes)

    @classmethod
    def from_bytes(cls, data: bytes, rows: int, cols: int) -> "LayerFrame":
        """Parses a frame produced by `to_bytes`."""
        n = rows * cols
        flat = np.frombuffer(data, dtype=np.uint8)
        if flat.size != n * BYTES_PER_CELL:
            raise ValueError(f"expected {n * BYTES_PER_CELL} bytes, got {flat.size}")

        a = n * DOT_LAYERS * DOTS_PER_CELL**2
        b = a + n * COLOR_LAYERS
        return cls(
            dots=flat[:a].reshape(rows * DOTS_PER_CELL, cols * DOTS_PER_CELL, DOT_LAYERS),
            color=flat[a:b].reshape(rows, cols, COLOR_LAYERS),
            aux=flat[b:].reshape(rows, cols, AUX_LAYERS),
        )


def header_bytes(rows: int, cols: int, fps: float) -> bytes:
    """Builds the stream header."""
    meta = {"rows": rows, "cols": cols, "dotsPerCell": DOTS_PER_CELL, "fps": fps}
    payload = json.dumps(meta).encode()
    return MAGIC + struct.pack("<I", len(payload)) + payload


def write_mlf(path: Path, frames: Iterable[LayerFrame], fps: float) -> int:
    """Streams frames to an `.mlf` file and returns the number written.

    The header takes its size from the first frame, so without frames no file is left at `path`.
    """
    count = 0
    with path.open("wb") as f:
        for frame in frames:
            if count == 0:
                rows, cols = frame.color.shape[:2]
                f.write(header_bytes(rows, cols, fps))
            f.write(frame.to_bytes())
            count += 1
    if count == 0:
        path.unlink()
    return count


def read_mlf(path: Path) -> tuple[dict[str, object], Iterator[LayerFrame]]:
    """Opens an `.mlf` file and returns its header and a lazy frame iterator."""
    f = path.open("rb")
    meta = _read_header(f)
    rows, cols = int(str(meta["rows"])), int(str(meta["cols"]))
    size = rows * cols * BYTES_PER_CELL

    def frames() -> Iterator[LayerFrame]:
        with f:
            while chunk := f.read(size):
                yield LayerFrame.from_bytes(chunk, rows, cols)

    return meta, frames()


def _read_header(f: BinaryIO) -> dict[str, object]:
    if f.read(4) != MAGIC:
        raise ValueError("not an .mlf v3 stream")
    (length,) = struct.unpack("<I", f.read(4))
    meta: dict[str, object] = json.loads(f.read(length))
    return meta
