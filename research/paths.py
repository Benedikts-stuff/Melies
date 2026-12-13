"""Where the research scripts keep their data and weights: ``$MELIES_DATA`` and ``$MELIES_MODELS``.

Both come from the environment (see ``env.sh``). ``$MELIES_DATA`` holds clips, shards,
checkpoints, previews and films; ``$MELIES_MODELS`` holds LongLive, Wan 2.1 and Whisper.
"""

import json
import os
from pathlib import Path


def data_dir() -> Path:
    """``$MELIES_DATA``."""
    return Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data"))


def models_dir() -> Path:
    """``$MELIES_MODELS``."""
    return Path(os.environ.get("MELIES_MODELS", "/mnt/mimo/melies-models"))


def write_preview_index(folder: Path) -> None:
    """Lists the ``.mlf`` previews in `folder` in its ``index.json`` for the stage's lab."""
    (folder / "index.json").write_text(json.dumps(sorted(p.stem for p in folder.glob("*.mlf"))))
