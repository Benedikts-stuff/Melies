"""Decodes the fixed test set with two checkpoints, for the before/after sheet of the stage.

Usage: ``uv run python research/test_sheet.py BEFORE AFTER`` (checkpoint folders)

Writes the lab previews ``NAME__before`` and ``NAME__model`` for every latent clip in
``$MELIES_DATA/testset``; ``stage/sheet.html`` shows them side by side in the film look.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from paths import write_preview_index
from train_picasscii import DATA, FPS

from melies.picasscii import PicassciiDecoder
from melies.picasscii.frames import write_mlf


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    out = DATA / "previews"
    out.mkdir(parents=True, exist_ok=True)
    clips = {
        p.stem: torch.from_numpy(np.load(p)).float()[None]
        for p in sorted((DATA / "testset").glob("*.npy"))
    }

    for checkpoint, tag in ((args.before, "before"), (args.after, "model")):
        model = PicassciiDecoder.from_pretrained(checkpoint.resolve()).cuda().eval()
        for name, z in clips.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                write_mlf(out / f"{name}__{tag}.mlf", model(z.cuda()).to_frames(), FPS)

    write_preview_index(out)
    print(f"{len(clips)} clips: {', '.join(clips)}")


if __name__ == "__main__":
    main()
