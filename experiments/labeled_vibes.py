"""Hand-labeled vibe test on the "ML project" Apple Music playlist.

Labels (by playlist order): songs 1-16 "late night drive", 17-31 "dancing on the beach",
32-46 "workout". For each vibe: pick 5 random songs (fixed seed) as the vibe's seeds, run the
app's real /generate endpoint, and count how many of that vibe's other songs show up in the
5 recommendations.

Runs against a throwaway copy of vibes.db, so the real database is never touched.

Usage:  python -m experiments.labeled_vibes
Output: experiments/labeled_vibes/
"""

import csv
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path

from .common import ROOT, cached_get
from .match_reccobeats import match_one

PLAYLIST_URL = "https://music.apple.com/us/playlist/ml-project/pl.u-e98lMR9uagyRagm"
LABELS = [("late night drive", 16), ("dancing on the beach", 15), ("workout", 15)]
N_SEEDS = 5
RANDOM_SEED = 1261
OUT_DIR = ROOT / "experiments" / "labeled_vibes"


def fetch_playlist() -> list[dict]:
    page = cached_get(PLAYLIST_URL, tag="apple-page", as_text=True)
    m = re.search(r'<script[^>]*id="serialized-server-data"[^>]*>(.*?)</script>', page["body"], re.S)
    sections = json.loads(m.group(1))["data"][0]["data"]["sections"]
    by_kind = {s.get("itemKind"): s for s in sections}
    items = by_kind["trackLockup"]["items"]
    expected = sum(n for _, n in LABELS)
    if len(items) != expected:
        raise SystemExit(f"Playlist has {len(items)} songs but the labels cover {expected}")

    labels = [name for name, n in LABELS for _ in range(n)]
    rows = []
    for pos, (it, label) in enumerate(zip(items, labels), start=1):
        cd = it["contentDescriptor"]
        album_link = (it.get("tertiaryLinks") or [{}])[0]
        rows.append({
            "positions": str(pos), "label": label, "title": it["title"],
            "artist": it.get("artistName") or ", ".join(l["title"] for l in it.get("subtitleLinks") or []),
            "artist_links": " | ".join(l["title"] for l in it.get("subtitleLinks") or []),
            "album": album_link.get("title", ""), "apple_track_id": cd["identifiers"]["storeAdamID"],
            "duration_ms": it.get("duration") or 0,
        })
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    songs = fetch_playlist()

    # 1. Match every song to ReccoBeats with the same matcher the phase-1 dataset used.
    for s in songs:
        out, _ = match_one(s)
        s["match_status"] = out["status"]
        s["reccobeats_id"] = out["reccobeats_id"]
        s["isrc"] = out["isrc"]
        s["spotify_url"] = out["spotify_url"]
    with (OUT_DIR / "songs.csv").open("w", newline="") as f:
        cols = ["positions", "label", "title", "artist", "match_status", "reccobeats_id", "isrc"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(songs)

    # 2. Run the real app against a throwaway copy of the database.
    tmp = Path(tempfile.mkdtemp())
    db_copy = tmp / "vibes.db"
    shutil.copy(ROOT / "vibes.db", db_copy)
    os.environ["VIBES_DB_PATH"] = str(db_copy)
    from fastapi.testclient import TestClient  # imported after VIBES_DB_PATH is set

    from app.main import app
    from app.routers.vibes import _song_key

    client = TestClient(app)
    rng = random.Random(RANDOM_SEED)
    results = []
    for label, _ in LABELS:
        vibe_songs = [s for s in songs if s["label"] == label]
        usable = [s for s in vibe_songs if s["reccobeats_id"]]
        seeds = rng.sample(usable, N_SEEDS)
        rest = [s for s in vibe_songs if s not in seeds]

        vibe_id = client.post("/api/vibes", json={"name": f"labeled test: {label}"}).json()["id"]
        for s in seeds:
            r = client.post(f"/api/vibes/{vibe_id}/seeds", json={
                "reccobeats_id": s["reccobeats_id"], "title": s["title"], "artist": s["artist"],
                "spotify_url": s["spotify_url"] or None})
            r.raise_for_status()
        r = client.post(f"/api/vibes/{vibe_id}/generate")
        r.raise_for_status()
        recs = sorted(r.json()["songs"], key=lambda x: x["rank"])

        rest_ids = {s["reccobeats_id"] for s in rest if s["reccobeats_id"]}
        rest_keys = {_song_key(s["title"], s["artist"]) for s in rest}
        other_ids = {s["reccobeats_id"] for s in songs if s["label"] != label and s["reccobeats_id"]}
        other_keys = {_song_key(s["title"], s["artist"]) for s in songs if s["label"] != label}
        for rec in recs:
            key = _song_key(rec["title"], rec["artist"])
            rec["same_vibe_hit"] = rec["reccobeats_id"] in rest_ids or key in rest_keys
            rec["other_vibe_song"] = rec["reccobeats_id"] in other_ids or key in other_keys

        results.append({
            "vibe": label,
            "seeds": [f"{s['title']} - {s['artist']}" for s in seeds],
            "remaining_songs": len(rest),
            "remaining_matched_on_reccobeats": len(rest_ids),
            "recommendations": [{"rank": x["rank"], "title": x["title"], "artist": x["artist"],
                                 "same_vibe_hit": x["same_vibe_hit"], "other_vibe_song": x["other_vibe_song"]}
                                for x in recs],
            "hits": sum(x["same_vibe_hit"] for x in recs),
        })
    shutil.rmtree(tmp, ignore_errors=True)

    (OUT_DIR / "results.json").write_text(json.dumps(
        {"playlist": PLAYLIST_URL, "random_seed": RANDOM_SEED, "seeds_per_vibe": N_SEEDS, "results": results},
        indent=1, ensure_ascii=False))

    matched = sum(1 for s in songs if s["reccobeats_id"])
    print(f"Matched {matched}/{len(songs)} songs on ReccoBeats")
    for res in results:
        print(f"\n== {res['vibe']}: {res['hits']} of {res['remaining_songs']} remaining songs in the top 5 "
              f"({res['remaining_matched_on_reccobeats']} of them findable on ReccoBeats)")
        print("  seeds: " + "; ".join(res["seeds"]))
        for x in res["recommendations"]:
            flag = " <-- HIT" if x["same_vibe_hit"] else (" (other vibe's song)" if x["other_vibe_song"] else "")
            print(f"  {x['rank']}. {x['title']} - {x['artist']}{flag}")


if __name__ == "__main__":
    main()
