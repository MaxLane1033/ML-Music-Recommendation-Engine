"""Export the hand-labeled "ML project" playlist (128 songs, 4 vibes) for the app's
"Recommend from: our labeled playlist" mode.

Writes app/models_data/labeled_playlist.json: every song ReccoBeats has audio features for
(108 of 128), with its vibe label, audio features, popularity and release year -- the same
data the closed-pool experiments used, so the app's playlist mode matches them.

Usage:  python -m experiments.export_labeled_playlist
"""

import json

from .common import ROOT
from .feedback_strength import BLOCKS
from .vibe_tuning import fetch_songs

FEATURES = ["acousticness", "danceability", "energy", "instrumentalness", "key", "liveness", "loudness",
            "mode", "speechiness", "tempo", "valence"]
OUT = ROOT / "app" / "models_data" / "labeled_playlist.json"


def main() -> None:
    songs = [s for s in fetch_songs(BLOCKS, "apple-page-128") if s["reccobeats_id"]]
    rows = [{"reccobeats_id": s["reccobeats_id"], "title": s["title"], "artist": s["artist"], "label": s["label"],
             "isrc": s["isrc"] or None, "spotify_url": s["spotify_url"], "popularity": s["popularity"],
             "era": s["era"], **{f: s[f] for f in FEATURES}} for s in songs]
    OUT.write_text(json.dumps({"playlist": "ML project (hand-labeled)", "songs": rows}, indent=1, ensure_ascii=False))
    print(f"wrote {len(rows)} songs to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
