"""Label existing shards again after the teacher changed, keeping their latents.

Usage: ``uv run python research/relabel.py shards-native shards-native-fig [--limit N]``
(folders below ``$MELIES_DATA``).

The video of a scene is not stored, so it is decoded from the stored latents with LongLive's
VAE, which gives the frames the teacher saw the first time. Finished shards are skipped, so an
interrupted run continues where it stopped.
"""

import argparse
import time

import numpy as np
import torch
from live_probe import DATA, load_longlive
from native_dataset import label
from teacher_shader import TeacherShader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="folder with the shards to read")
    parser.add_argument("target", help="folder for the relabelled shards")
    parser.add_argument("--limit", type=int, help="stop after this many shards")
    args = parser.parse_args()

    out = DATA / args.target
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((DATA / args.source).glob("*.npz"))[: args.limit]

    torch.set_grad_enabled(False)
    vae, teacher = load_longlive().vae, TeacherShader()
    start = time.time()
    for index, file in enumerate(files):
        target = out / file.name
        if target.exists():
            continue
        with np.load(file) as shard:
            z = shard["z"]

        latents = torch.from_numpy(z).permute(1, 0, 2, 3)[None].to("cuda", torch.bfloat16)
        video = (vae.decode_to_pixel(latents) * 0.5 + 0.5).clamp(0, 1)
        vae.model.clear_cache()
        frames = (video[0].permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)

        np.savez_compressed(target, z=z, **label(frames, teacher))
        if index % 25 == 0:
            hours = (time.time() - start) / 3600
            print(f"shard {index}/{len(files)} {hours:.2f}h", flush=True)


if __name__ == "__main__":
    main()
