"""Download free sample clips covering Méliès' visual archetypes and its signature style.

Usage: ``uv run research/fetch_samples.py`` (clips land in ``$MELIES_DATA/clips``).
Any other local ``.mp4`` can simply be dropped into that folder.

Sources: Pexels (Pexels license) for photographic archetypes, and the Blender Studio open
movie "Spring" (CC-BY 4.0, (c) Blender Foundation) for the painterly diorama/anime style.
"""

import os
import urllib.request
from pathlib import Path

import cv2

PEXELS = {
    "office_laptop": 7988266,
    "sofa_thinking": 6609094,
    "woman_walking": 3044235,
    "city_night_traffic": 10433645,
    "rainy_night": 4458918,
    "foggy_forest": 4296589,
}
PEXELS_URL = "https://www.pexels.com/download/video/{id}/?w=1280&h=720"

SPRING_URL = (
    "https://archive.org/download/spring_blenderopenmovie/"
    "Spring%20-%20Blender%20Open%20Movie%20-%20YouTube.mp4"
)
SPRING_SCENES = {
    "spring_closeup": 56.0,
    "spring_cliff_fog": 70.0,
    "spring_spirit_blue": 206.0,
    "spring_fire_hands": 231.0,
    "spring_glow_staff": 326.0,
    "spring_mountains": 388.0,
}
SCENE_SECONDS = 6.0


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    request = urllib.request.Request(url, headers={"User-Agent": "melies"})
    with urllib.request.urlopen(request, timeout=300) as response:
        target.write_bytes(response.read())
    print(f"{target.name}: {target.stat().st_size / 1e6:.1f} MB")


def cut_scene(source: Path, start: float, target: Path) -> None:
    """Copies ``SCENE_SECONDS`` of ``source`` starting at ``start`` into its own clip."""
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)

    writer = cv2.VideoWriter(str(target), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    for _ in range(round(SCENE_SECONDS * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()
    cap.release()


def main() -> None:
    data = Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data"))
    clips = data / "clips"
    clips.mkdir(parents=True, exist_ok=True)

    for name, video_id in PEXELS.items():
        download(PEXELS_URL.format(id=video_id), clips / f"{name}.mp4")

    spring = data / "raw" / "spring.mp4"
    spring.parent.mkdir(exist_ok=True)
    download(SPRING_URL, spring)
    for name, start in SPRING_SCENES.items():
        if not (clips / f"{name}.mp4").exists():
            cut_scene(spring, start, clips / f"{name}.mp4")


if __name__ == "__main__":
    main()
