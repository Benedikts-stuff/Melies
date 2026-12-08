"""Build training shards from clips LongLive generates natively at the live resolution.

Usage: ``uv run python research/native_dataset.py --count 3000 [--seed 1] [--out shards-native]
[--prompts FILE]``

Each scene is generated at 52x30 latents, exactly what picasscii sees on stage. The diffusion
latents are stored as they are; `TeacherShader` labels the VAE-decoded video. One 33-frame clip
per scene, because the number of different scenes is what makes depth and matte generalize.
Finished shards are skipped, so an interrupted run continues where it stopped. Prompts come from
the templates of `longlive_prompts`, or one per line from ``--prompts`` (see `story_prompts`).
"""

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from live_probe import DATA, LIVE, generate, load_longlive
from longlive_prompts import prompt
from stream_dataset import folder_gb
from teacher_shader import HEIGHT, WIDTH, TeacherShader

LATENT_FRAMES = 9


def label(frames: np.ndarray, teacher: TeacherShader) -> dict[str, np.ndarray]:
    """Teacher layers for one ``(T, 240, 416, 3)`` uint8 clip."""
    big = np.stack([cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC) for f in frames])
    video = torch.from_numpy(big).permute(0, 3, 1, 2).float().div(255)
    teacher.reset()
    targets = [f for chunk in video.split(16) for f in teacher(chunk)]
    return {
        "dots": np.stack([t.dots for t in targets]),
        "color": np.stack([t.color for t in targets]),
        "aux": np.stack([t.aux for t in targets]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="shards-native", help="folder below $MELIES_DATA")
    parser.add_argument("--budget-gb", type=float, default=21.0)
    parser.add_argument("--prompts", type=Path, help="file with one finished prompt per line")
    args = parser.parse_args()

    out = DATA / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    prompts = [prompt(rng) for _ in range(args.count)]
    if args.prompts:
        prompts = args.prompts.read_text().splitlines()[: args.count]
    (out / f"prompts{args.seed}.txt").write_text("\n".join(prompts) + "\n")

    torch.set_grad_enabled(False)
    pipeline, teacher = load_longlive(), TeacherShader()
    start = time.time()
    for index, text in enumerate(prompts):
        target = out / f"native{args.seed}_{index:05d}.npz"
        if target.exists():
            continue
        if folder_gb(out) >= args.budget_gb:
            print(f"budget of {args.budget_gb} GB reached")
            break
        z, frames, _ = generate(pipeline, text, LIVE, args.seed * 100_000 + index, LATENT_FRAMES)
        shard = {"z": z[0].permute(1, 0, 2, 3).half().numpy(), **label(frames, teacher)}
        np.savez_compressed(target, **shard)
        if index % 25 == 0:
            hours = (time.time() - start) / 3600
            print(f"scene {index}/{args.count} {folder_gb(out):.2f} GB {hours:.2f}h", flush=True)


if __name__ == "__main__":
    main()
