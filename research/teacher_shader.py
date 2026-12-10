"""GPU teacher: turns ordinary RGB video into picasscii stylization-layer targets.

Usage: ``uv run research/teacher_shader.py [clip.mp4 ...]`` (default: every clip in
``$MELIES_DATA/clips``). Writes ``.mlf`` previews to ``$MELIES_DATA/previews``.

Layers per frame: cel tone, line strength and depth at dot resolution, plus local color, actor
matte and glow per cell. Dithering and palette are applied later by the stage shader.
"""

import argparse
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForDepthEstimation,
    AutoModelForImageSegmentation,
    UperNetForSemanticSegmentation,
)

from melies.picasscii.frames import DOTS_PER_CELL, LayerFrame, write_mlf

ROWS, COLS, CELL = 120, 208, 6
DOT = CELL // DOTS_PER_CELL
HEIGHT, WIDTH = ROWS * CELL, COLS * CELL
FPS = 16.0
MAX_SECONDS = 10.0
CHUNK = 16

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
SEG_MODEL = "openmmlab/upernet-convnext-tiny"  # MIT; same ADE20K label ids as SegFormer

# MIT; marks a picture's main figures without a class list. Its repo code runs on load, so the
# revision is pinned to the one that was read.
FIGURE_MODEL, FIGURE_REVISION = "ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
PROP_CLASSES = (7, 8, 10, 14, 15, 19, 23, 24, 30, 31, 33, 34, 49, 62, 64, 75, 134)
TREE_CLASS = 4

ABSTRACTION_PASSES, ABSTRACTION_SIGMA_COLOR, ABSTRACTION_SIGMA_SPACE = 3, 0.08, 3.0
FG_KEY, MAX_FG_LIFT, LOCAL_KEY, MAX_LOCAL_LIFT = 0.5, 3.0, 0.32, 2.2
DEADBAND, DEPTH_FOLLOW = 0.02, 0.4
DEPTH_STILL, DEPTH_MOVING, DEPTH_ANCHOR = 0.02, 0.08, 0.05
ACTOR_FOLLOW, ACTOR_GATE = 0.32, (0.08, 0.30)
LINE_LO, LINE_HI = 0.03, 0.08


@dataclass(frozen=True)
class ObjectLayers:
    """Pixel-level separation into foreground actors, set props and actor outlines."""

    actor_px: torch.Tensor
    prop_px: torch.Tensor
    outline_px: torch.Tensor


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, round(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, 1, -1)

    c = x.shape[1]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), k.expand(c, 1, 1, -1), groups=c)
    k_t = k.transpose(-1, -2).expand(c, 1, -1, 1)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), k_t, groups=c)


def smoothstep(lo: float, hi: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def follow_depth(prev: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
    """Motion-gated depth follow: still regions are low-passed, moving ones follow at once.

    Relative depth pumps from frame to frame, so the frame is first aligned to the previous
    output with an affine fit on the stiller half of the pixels. A small pull towards the raw
    frame keeps that alignment from drifting on long streams.
    """
    p, f = prev.flatten(), frame.flatten()
    keep = torch.ones_like(p, dtype=torch.bool)
    for _ in range(2):
        f_mean, p_mean = f[keep].mean(), p[keep].mean()
        spread = ((f[keep] - f_mean) ** 2).sum().clamp_min(1e-6)
        gain = (((f[keep] - f_mean) * (p[keep] - p_mean)).sum() / spread).clamp(0.7, 1.4)
        residual = (gain * (f - f_mean) + p_mean - p).abs()
        keep = residual <= residual.median()

    aligned = torch.lerp(gain * (frame - f_mean) + p_mean, frame, DEPTH_ANCHOR).clamp(0, 1)
    moving = smoothstep(DEPTH_STILL, DEPTH_MOVING, (aligned - prev).abs())
    return torch.lerp(prev, aligned, DEPTH_FOLLOW + (1 - DEPTH_FOLLOW) * moving)


def dog_edges(x: torch.Tensor, sigma: float, lo: float, hi: float) -> torch.Tensor:
    """Difference-of-Gaussians edge strength in ``[0, 1]``."""
    dog = gaussian_blur(x, sigma) - gaussian_blur(x, 1.6 * sigma)
    return smoothstep(lo, hi, dog.abs())


def luminance(rgb: torch.Tensor) -> torch.Tensor:
    w = torch.tensor([0.2126, 0.7152, 0.0722], device=rgb.device).view(1, 3, 1, 1)
    return (rgb * w).sum(1, keepdim=True)


def abstract(rgb: torch.Tensor) -> torch.Tensor:
    """Cel-like abstraction: iterated bilateral filtering flattens background grain."""
    frames = rgb.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    for frame in frames:
        for _ in range(ABSTRACTION_PASSES):
            frame[:] = cv2.bilateralFilter(
                frame, 9, ABSTRACTION_SIGMA_COLOR, ABSTRACTION_SIGMA_SPACE
            )
    return torch.from_numpy(frames).permute(0, 3, 1, 2).to(rgb.device)


def masked_mean(x: torch.Tensor, weight: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian-weighted local mean of ``x`` over pixels where ``weight`` is high."""
    return gaussian_blur(x * weight, sigma) / gaussian_blur(weight, sigma).clamp_min(1e-3) + 1e-3


class TeacherShader:
    """Stateful per-clip teacher that sets figures apart from props; call `reset` between clips.

    Figures come from a salient-object model: the ADE20K classes used before missed most drawn
    figures and every robot or dragon, and took lamps for actors.
    """

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL)
        self.depth = self.depth.to(device, torch.float16).eval()
        self.segmenter = UperNetForSemanticSegmentation.from_pretrained(SEG_MODEL)
        self.segmenter = self.segmenter.to(device, torch.float16).eval()
        self.figures = AutoModelForImageSegmentation.from_pretrained(
            FIGURE_MODEL, revision=FIGURE_REVISION, trust_remote_code=True
        )
        self.figures = self.figures.to(device, torch.float16).eval()
        self.reset()

    def reset(self) -> None:
        self.prev_dots: torch.Tensor | None = None
        self.prev_actor: np.ndarray | None = None
        self.prev_actor_gray: np.ndarray | None = None
        self.exposure: float | None = None
        self.disp_range: torch.Tensor | None = None

    @torch.inference_mode()
    def __call__(self, frames: torch.Tensor) -> list[LayerFrame]:
        """Maps ``(T, 3, HEIGHT, WIDTH)`` RGB in ``[0, 1]`` to quantized stylization layers."""
        photo = frames.to(self.device, torch.float32)
        near = self._near(photo)
        layers = self._layers(photo, near)

        rgb = torch.lerp(abstract(photo), photo, layers.actor_px * 0.85)
        exposed = self._sharpen_actors(self._expose(luminance(rgb), layers), layers.actor_px)
        edges = self._edges(exposed, near, layers)

        dots = self._steady(F.avg_pool2d(torch.cat([exposed, edges, near], 1), DOT))
        color = F.avg_pool2d(rgb, CELL)
        aux = torch.cat([F.avg_pool2d(layers.actor_px, CELL), self._glow(exposed)], 1)
        return [_quantize(dots[t], color[t], aux[t]) for t in range(len(rgb))]

    def _steady(self, dots: torch.Tensor) -> torch.Tensor:
        """Temporal stabilization of the dot layers.

        Tone and line use a deadband (values that barely change stay bit-exact), because ordered
        dithering turns tiny wobble into flickering dots. Depth follows motion at once and is
        low-passed only where it is still, so the 3D point cloud neither trembles nor trails.
        """
        out = []
        for frame in dots:
            if self.prev_dots is not None:
                prev = self.prev_dots
                held = torch.where((frame[:2] - prev[:2]).abs() < DEADBAND, prev[:2], frame[:2])
                frame = torch.cat([held, follow_depth(prev[2:], frame[2:])])
            self.prev_dots = frame
            out.append(frame)
        return torch.stack(out)

    def _expose(self, lum: torch.Tensor, layers: ObjectLayers) -> torch.Tensor:
        """Normalizes luminance by a slow EMA of its 98th percentile, then lifts shadows."""
        p98 = float(torch.quantile(lum.flatten()[::61], 0.98))
        self.exposure = p98 if self.exposure is None else 0.9 * self.exposure + 0.1 * p98
        return self._lift_shadows((lum / max(self.exposure, 0.15)).clamp(0, 1), layers)

    def _lift_shadows(self, exposed: torch.Tensor, layers: ObjectLayers) -> torch.Tensor:
        """Local HDR lift so bright backdrops (windows, sky) never sink actors and props.

        Adaptation luminance is a masked blur (normalized convolution) that ignores light sources;
        foreground objects adapt only to foreground pixels, so each is exposed on its own.
        ``1 - (1 - x) ** gain`` brightens shadows roughly linearly but never clips highlights.
        """
        fg = (layers.actor_px + 0.8 * layers.prop_px).clamp(0, 1)
        unlit = 1 - smoothstep(0.75, 0.95, exposed)
        fg_gain = (FG_KEY / masked_mean(exposed, fg * unlit, 16.0)).clamp(1.0, MAX_FG_LIFT)
        local_gain = (LOCAL_KEY / masked_mean(exposed, unlit, 24.0)).clamp(1.0, MAX_LOCAL_LIFT)
        gain = torch.lerp(local_gain, fg_gain, gaussian_blur(fg, 3.0))
        return 1 - (1 - exposed) ** gain

    def _sharpen_actors(self, exposed: torch.Tensor, actor_px: torch.Tensor) -> torch.Tensor:
        """Zero-mean local unsharp mask inside actors: sharpens detail without shifting luma."""
        local_detail = exposed - gaussian_blur(exposed, 5.0)
        sharpened = (exposed + 0.45 * local_detail).clamp(0, 1)
        return torch.lerp(exposed, sharpened, actor_px)

    def _near(self, rgb: torch.Tensor) -> torch.Tensor:
        """Relative nearness in ``[0, 1]`` (1 = closest), normalized with a slow clip-level EMA."""
        normed = self._imagenet_norm(F.interpolate(rgb, size=(364, 644), mode="bilinear"))
        disp = self.depth(pixel_values=normed).predicted_depth.float()
        disp = F.interpolate(disp[:, None], size=(HEIGHT, WIDTH), mode="bilinear")

        sample = disp.flatten()[::97]
        bounds = torch.quantile(sample, torch.tensor([0.02, 0.98], device=self.device))
        prev = self.disp_range
        self.disp_range = bounds if prev is None else 0.8 * prev + 0.2 * bounds
        lo, hi = self.disp_range
        return ((disp - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)

    def _layers(self, rgb: torch.Tensor, near: torch.Tensor) -> ObjectLayers:
        """Separates foreground actors and midground props from the backdrop."""
        normed = self._imagenet_norm(F.interpolate(rgb, size=(512, 512), mode="bilinear"))
        groups = []
        for batch in normed.split(4):
            probs = self.segmenter(pixel_values=batch).logits.float().softmax(1)
            prop = probs[:, list(PROP_CLASSES)].sum(1, keepdim=True)
            groups.append(torch.cat([prop, probs[:, [TREE_CLASS]]], 1))
        sem_prop, near_tree = torch.cat(groups).split(1, dim=1)

        sem_actor = self._figures(rgb)
        sem_prop = F.interpolate(sem_prop, size=(HEIGHT, WIDTH), mode="bilinear")
        near_tree = F.interpolate(near_tree, size=(HEIGHT, WIDTH), mode="bilinear")

        stable_sem = self._smooth_actor_mask(sem_actor, rgb)
        actor_px = smoothstep(0.45, 0.75, stable_sem)
        prop_px = ((sem_prop + near_tree * smoothstep(0.42, 0.68, near)) * (1 - actor_px)).clamp(
            0, 1
        )
        outline_px = dog_edges(actor_px, 0.75, 0.04, 0.16)

        return ObjectLayers(actor_px, prop_px, outline_px)

    def _figures(self, rgb: torch.Tensor) -> torch.Tensor:
        """Probability per pixel of belonging to the picture's main figures."""
        normed = self._imagenet_norm(F.interpolate(rgb, size=(1024, 1024), mode="bilinear"))
        masks = [self.figures(batch)[-1].float().sigmoid() for batch in normed.split(4)]
        return F.interpolate(torch.cat(masks), size=(HEIGHT, WIDTH), mode="bilinear")

    def _smooth_actor_mask(self, sem_actor: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """Optical-flow temporal EMA on the figure probabilities to eliminate mask shimmer.

        Where the flow-warped history and the new frame disagree strongly the figure has moved,
        and the mask follows at once instead of trailing behind it.
        """
        small_mask = F.interpolate(sem_actor, size=(240, 416), mode="area")[:, 0].cpu().numpy()
        grays = (
            F.interpolate(luminance(rgb), size=(240, 416), mode="area")[:, 0]
            .mul(255)
            .byte()
            .cpu()
            .numpy()
        )
        rows, cols = np.mgrid[0:240, 0:416].astype(np.float32)
        smoothed = []

        for t in range(len(small_mask)):
            cur = small_mask[t]
            if self.prev_actor is not None and self.prev_actor_gray is not None:
                flow = _DIS.calc(grays[t], self.prev_actor_gray, None)
                map_x = np.clip(cols + flow[..., 0], 0, 415)
                map_y = np.clip(rows + flow[..., 1], 0, 239)
                warped = cv2.remap(self.prev_actor, map_x, map_y, cv2.INTER_LINEAR)
                change = torch.from_numpy(np.abs(cur - warped))
                follow = ACTOR_FOLLOW + (1 - ACTOR_FOLLOW) * smoothstep(*ACTOR_GATE, change)
                cur = warped + follow.numpy() * (cur - warped)
            self.prev_actor, self.prev_actor_gray = cur, grays[t]
            smoothed.append(cur)

        tensor = torch.from_numpy(np.stack(smoothed))[:, None].to(self.device)
        return F.interpolate(tensor, size=(HEIGHT, WIDTH), mode="bilinear")

    def _imagenet_norm(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        return ((x - mean) / std).half()

    def _edges(
        self, exposed: torch.Tensor, near: torch.Tensor, layers: ObjectLayers
    ) -> torch.Tensor:
        """Ink-line strength: strong luminance contours, depth steps and actor silhouettes."""
        luma = dog_edges(exposed, 0.95, LINE_LO, LINE_HI)
        depth = dog_edges(near, 1.35, 0.012, 0.04)
        backdrop = (1.0 - layers.actor_px) * (1.0 - near)
        return torch.maximum(
            torch.maximum(luma, depth) * (1.0 - 0.45 * backdrop), layers.outline_px
        )

    def _glow(self, exposed: torch.Tensor) -> torch.Tensor:
        """Emissive cells: very bright, brighter than surroundings, and part of a small blob."""
        lum = F.avg_pool2d(exposed, CELL)
        local = F.avg_pool2d(gaussian_blur(exposed, 24.0), CELL)
        bright_area = F.avg_pool2d(gaussian_blur((exposed > 0.85).float(), 32.0), CELL)
        small = 1 - smoothstep(0.15, 0.45, bright_area)
        return smoothstep(0.76, 0.96, lum) * smoothstep(0.07, 0.22, lum - local) * small


_DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)


def _quantize(dots: torch.Tensor, color: torch.Tensor, aux: torch.Tensor) -> LayerFrame:
    u8 = lambda x: x.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()  # noqa: E731
    return LayerFrame(dots=u8(dots), color=u8(color), aux=u8(aux))


def read_clip(path: Path) -> Iterator[torch.Tensor]:
    """Yields ``(CHUNK, 3, HEIGHT, WIDTH)`` float chunks resampled to `FPS` and center-cropped."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    chunk: list[np.ndarray] = []
    index, next_time = 0, 0.0

    while next_time < MAX_SECONDS and (ok_frame := cap.read())[0]:
        if index / src_fps >= next_time:
            chunk.append(_fit(cv2.cvtColor(ok_frame[1], cv2.COLOR_BGR2RGB)))
            next_time += 1.0 / FPS
        index += 1
        if len(chunk) == CHUNK:
            yield torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).float() / 255
            chunk = []

    cap.release()
    if chunk:
        yield torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).float() / 255


def _fit(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max(WIDTH / w, HEIGHT / h)
    frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    y = (frame.shape[0] - HEIGHT) // 2
    x = (frame.shape[1] - WIDTH) // 2
    return frame[y : y + HEIGHT, x : x + WIDTH]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=Path)
    args = parser.parse_args()

    data = Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data"))
    clips = args.clips or sorted((data / "clips").glob("*.mp4"))
    out_dir = data / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = TeacherShader()
    for clip in clips:
        teacher.reset()
        frames = (f for chunk in read_clip(clip) for f in teacher(chunk))
        count = write_mlf(out_dir / f"{clip.stem}.mlf", frames, FPS)
        print(f"{clip.stem}: {count} frames")

    names = sorted(p.stem for p in out_dir.glob("*.mlf"))
    (out_dir / "index.json").write_text(json.dumps(names))


if __name__ == "__main__":
    main()
