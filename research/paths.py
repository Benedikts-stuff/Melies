"""Where the research scripts keep their data and weights: ``$MELIES_DATA`` and ``$MELIES_MODELS``.

Both come from the environment and have no default: ``source env.sh`` after putting your own
paths in ``env.local.sh``. ``$MELIES_DATA`` holds clips, shards, checkpoints, previews and films;
``$MELIES_MODELS`` holds LongLive, Wan 2.1 and Whisper.
"""

import json
import os
from pathlib import Path

PLACEHOLDER = "/path/to/"  # the start of every path in env.sh


def _from_env(name: str) -> Path:
    value = os.environ.get(name, "")
    if not value or value.startswith(PLACEHOLDER):
        raise SystemExit(
            f"{name} is not set to a real folder. Export it in env.local.sh next to env.sh "
            "and run `source env.sh` (see env.sh)."
        )
    return Path(value)


def data_dir() -> Path:
    """``$MELIES_DATA``; exits with a message when it is unset or still the placeholder."""
    return _from_env("MELIES_DATA")


def models_dir() -> Path:
    """``$MELIES_MODELS``; exits with a message when it is unset or still the placeholder."""
    return _from_env("MELIES_MODELS")


def write_preview_index(folder: Path) -> None:
    """Lists the ``.mlf`` previews in `folder` in its ``index.json`` for the stage's lab."""
    (folder / "index.json").write_text(json.dumps(sorted(p.stem for p in folder.glob("*.mlf"))))
