"""The hand-labeled "ML project" playlist, for the "Recommend from: our labeled playlist" mode.

Data file: models_data/labeled_playlist.json (made by experiments/export_labeled_playlist.py):
the 108 playlist songs ReccoBeats has audio features for, each with its vibe label, audio
features, popularity and release year ("era"), so playlist-mode rounds need no API calls.
"""

import json
from pathlib import Path

_DATA = json.loads((Path(__file__).resolve().parent / "models_data" / "labeled_playlist.json").read_text())
SONGS: list[dict] = _DATA["songs"]
LABELS: list[str] = sorted({s["label"] for s in SONGS})
