"""Cut a recorded film into the chapter clips of the showcase page.

Usage: ``uv run research/export_story.py FILM.mlf --chapters 0 1 3 [--at 16 1040 1840] [--out DIR]``

Reads the film and its timeline (``FILM.json``, the answer of ``/live/timeline``) and writes one
short ``.mlf`` per chosen chapter plus ``story.json``, which ``stage/showcase.html`` plays from
``stage/public/story`` (a link to ``--out``, like ``samples``). A film can lag behind its narrator,
so ``--at`` names the frame where the picture of each chapter has formed.
"""

import argparse
import json
from itertools import islice
from pathlib import Path

from live_probe import DATA

from melies.picasscii.frames import read_mlf, write_mlf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("film", type=Path)
    parser.add_argument("--chapters", type=int, nargs="+", required=True)
    parser.add_argument("--at", type=int, nargs="+", help="first frame of each chapter's clip")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--out", type=Path, default=DATA / "story")
    args = parser.parse_args()

    timeline = json.loads(args.film.with_suffix(".json").read_text())["chapters"]
    meta, frames = read_mlf(args.film)
    fps = float(str(meta["fps"]))
    args.out.mkdir(parents=True, exist_ok=True)

    starts = args.at or [timeline[index]["start"] + round(fps) for index in args.chapters]
    at, story = 0, []
    for index, start in sorted(zip(args.chapters, starts, strict=True), key=lambda cut: cut[1]):
        chapter = timeline[index]
        clip = list(islice(frames, start - at, start - at + round(args.seconds * fps)))
        at = start + len(clip)
        if not clip:
            raise SystemExit(f"chapter {index} starts after the end of {args.film.name}")

        write_mlf(args.out / f"{index:02d}.mlf", clip, fps)
        story.append({"clip": f"{index:02d}.mlf", "text": chapter["text"], "mood": chapter["mood"]})
        print(f"chapter {index}: {len(clip)} frames")

    (args.out / "story.json").write_text(
        json.dumps({"chapters": story}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
