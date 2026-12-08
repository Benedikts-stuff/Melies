"""Build ``(Wan latent, teacher layers)`` training shards from video files.

Usage: ``uv run research/stream_dataset.py VIDEO... [--budget-gb 14] [--stride-s 3]``

Every source is resampled to 16 fps and split into shots at hard cuts. Inside a shot, clips of
``CLIP_FRAMES`` (``1 + 4k``) frames are taken every ``--stride-s`` seconds. For each clip:

- the 1248x720 crop feeds `TeacherShader` -> sharp 416x240 tone/line + 208x120 color/aux targets,
- the same crop, area-downscaled to 416x240, feeds the frozen ``WanVAE.encode`` -> ``z``
  of shape ``(16, T', 30, 52)``, so picasscii learns true super-resolution.

One compressed ``.npz`` per clip lands in ``$MELIES_DATA/shards``; the script stops once the
shard folder reaches the disk budget.
"""

import argparse
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from teacher_shader import FPS, TeacherShader, _fit

MODELS = Path(os.environ.get("MELIES_MODELS", "/mnt/mimo/melies-models"))
DATA = Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data"))
sys.path.insert(0, str(MODELS / "LongLive" / "LongLive1.0"))

from wan.modules.vae import _video_vae  # noqa: E402

CLIP_FRAMES = 33
MAX_SHOT_FRAMES = 8 * CLIP_FRAMES  # bounds host RAM (~0.7 GB) on long shots
LATENT_SIZE = (240, 416)
CUT_THRESHOLD = 0.12
MIN_LUMA, MIN_CONTRAST = 0.03, 0.02

WAN_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]  # fmt: skip
WAN_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
           3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]  # fmt: skip


class WanEncoder:
    """Frozen Wan2.1 VAE encoder with LongLive's latent normalization."""

    def __init__(self, device: str = "cuda") -> None:
        path = MODELS / "Wan2.1-T2V-1.3B" / "Wan2.1_VAE.pth"
        self.model = _video_vae(pretrained_path=str(path), z_dim=16).eval().requires_grad_(False)
        self.model = self.model.to(device)
        self.scale = [
            torch.tensor(WAN_MEAN, device=device),
            1.0 / torch.tensor(WAN_STD, device=device),
        ]

    @torch.inference_mode()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """``(T, 3, H, W)`` RGB in ``[0, 1]`` -> normalized latent ``(16, T', H/8, W/8)``."""
        low = F.interpolate(frames, size=LATENT_SIZE, mode="area")
        video = (low * 2 - 1).permute(1, 0, 2, 3).unsqueeze(0)
        return self.model.encode(video, self.scale).float().squeeze(0)


def shots(path: Path) -> Iterator[list[np.ndarray]]:
    """Yields lists of consecutive 16 fps teacher-sized frames, split at hard cuts."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    shot: list[np.ndarray] = []
    prev: np.ndarray | None = None
    index, next_time = 0, 0.0

    while (ok_frame := cap.read())[0]:
        if index / src_fps >= next_time:
            frame = _fit(cv2.cvtColor(ok_frame[1], cv2.COLOR_BGR2RGB))
            thumb = (
                cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            )
            if prev is not None and np.abs(thumb - prev).mean() > CUT_THRESHOLD:
                yield shot
                shot = []
            shot.append(frame)
            if len(shot) >= MAX_SHOT_FRAMES:
                yield shot
                shot = []
            prev = thumb
            next_time += 1.0 / FPS
        index += 1

    cap.release()
    yield shot


def clips(path: Path, stride_s: float) -> Iterator[tuple[int, np.ndarray]]:
    """Yields ``(start_frame, frames)`` clips inside shots, skipping black or flat footage."""
    stride = max(CLIP_FRAMES, round(stride_s * FPS))
    offset = 0
    for shot in shots(path):
        for start in range(0, len(shot) - CLIP_FRAMES + 1, stride):
            frames = np.stack(shot[start : start + CLIP_FRAMES])
            luma = frames.mean(-1) / 255
            if luma.mean() > MIN_LUMA and luma.std() > MIN_CONTRAST:
                yield offset + start, frames
        offset += len(shot)


def encode_clip(
    frames: np.ndarray, teacher: TeacherShader, encoder: WanEncoder
) -> dict[str, np.ndarray]:
    """Teacher targets + Wan latent for one ``(T, H, W, 3)`` uint8 clip."""
    video = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)
    teacher.reset()
    targets = [f for chunk in video.split(16) for f in teacher(chunk)]
    z = encoder(video.to(encoder.scale[0].device))

    return {
        "z": z.half().cpu().numpy(),
        "dots": np.stack([t.dots for t in targets]),
        "color": np.stack([t.color for t in targets]),
        "aux": np.stack([t.aux for t in targets]),
    }


def folder_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.glob("*.npz")) / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--budget-gb", type=float, default=14.0)
    parser.add_argument("--stride-s", type=float, default=3.0)
    args = parser.parse_args()

    out = DATA / "shards"
    out.mkdir(parents=True, exist_ok=True)
    teacher, encoder = TeacherShader(), WanEncoder()

    for video in args.videos:
        written = 0
        for start, frames in clips(video, args.stride_s):
            target = out / f"{video.stem}_{start:06d}.npz"
            if not target.exists():
                np.savez_compressed(target, **encode_clip(frames, teacher, encoder))
                written += 1
            if folder_gb(out) >= args.budget_gb:
                print(f"budget of {args.budget_gb} GB reached")
                return
        print(f"{video.stem}: {written} clips, shards now {folder_gb(out):.2f} GB")


if __name__ == "__main__":
    main()
