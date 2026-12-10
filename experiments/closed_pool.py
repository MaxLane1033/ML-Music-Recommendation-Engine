"""Closed-pool test on the hand-labeled "ML project" playlist.

The only songs that can be recommended are the playlist's own songs. For each vibe, many
times over: pick 5 random songs of that vibe as seeds, rank every other playlist song
(all three vibes), take the top 5 and count how many carry the same vibe label.

ReccoBeats is used only to look up each song's audio features and popularity;
MusicBrainz only for release years. No catalogue search happens.

Every method sees exactly the same seed picks. Method settings were fixed before running
(nothing is tuned on this data).

Usage:  python -m experiments.closed_pool
Output: experiments/closed_pool/
"""

import csv
import json
import random
import statistics as st

import numpy as np

from app import musicbrainz_client, ranker_v2

from . import methods
from .common import ROOT
from .labeled_vibes import LABELS, fetch_playlist
from .match_reccobeats import audio_features, match_one

N_SEEDS = 5
TOP_K = 5
N_DRAWS = 100
RANDOM_SEED = 1261
OUT_DIR = ROOT / "experiments" / "closed_pool"
ERA_CACHE = OUT_DIR / "release_years.json"


def load_songs() -> list[dict]:
    """Playlist songs that ReccoBeats has audio features for, with year and popularity."""
    songs = []
    for s in fetch_playlist():
        out, extra = match_one(s)
        if not out["reccobeats_id"]:
            continue
        feats = extra["features"] or audio_features(out["reccobeats_id"])
        songs.append({**s, **feats, "reccobeats_id": out["reccobeats_id"], "isrc": out["isrc"],
                      "popularity": out["rb_popularity"] or 0})

    years = json.loads(ERA_CACHE.read_text()) if ERA_CACHE.exists() else {}
    missing = [s["isrc"] for s in songs if s["isrc"] and s["isrc"] not in years]
    for k in range(0, len(missing), musicbrainz_client.BATCH_SIZE):
        for isrc, r in musicbrainz_client.get_genre_and_era_batch(missing[k:k + musicbrainz_client.BATCH_SIZE]).items():
            years[isrc] = r["release_year"]
    if any(isrc not in years for isrc in missing):
        raise SystemExit("MusicBrainz lookup failed (results would have no release years). Try again in a minute.")
    ERA_CACHE.write_text(json.dumps(years, indent=1))
    for s in songs:
        s["era"] = years.get(s["isrc"])
    return songs


# Every method: (seed songs, candidate songs, rng) -> one score per candidate, higher = better.
def _X(tracks, era):
    """The app's standardized feature space (ranker_v2 constants); audio-only drops the year column."""
    X = ranker_v2.vectorize(tracks)
    return X if era else X[:, :-1]


def _seeds_era_filled(seeds):
    years = [t["era"] for t in seeds if t.get("era")]
    fill = float(np.mean(years)) if years else None
    return [{**t, "era": t.get("era") or fill} for t in seeds]


METHODS = {
    "App ranker (with popularity boost)": lambda s, c, r: ranker_v2.score(s, c)[0],
    "App ranker (no popularity boost)": lambda s, c, r: ranker_v2.score(s, c, popularity_beta=0.0)[0],
    "Centroid (audio)": lambda s, c, r: methods.centroid(_X(s, False), _X(c, False)),
    "Centroid (audio + year)": lambda s, c, r: methods.centroid(_X(_seeds_era_filled(s), True), _X(c, True)),
    "Nearest neighbors, k=2 (audio)": lambda s, c, r: methods.knn(_X(s, False), _X(c, False), 2),
    "Cosine similarity, k=2 (audio)": lambda s, c, r: methods.cosine(_X(s, False), _X(c, False), 2),
    "Popularity only": lambda s, c, r: methods.popularity(c),
    "Random": lambda s, c, r: np.array([r.random() for _ in c]),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    songs = load_songs()
    vibes = [name for name, _ in LABELS]
    rng = random.Random(RANDOM_SEED)        # seed picks
    tie_rng = random.Random(RANDOM_SEED + 1)  # only the Random baseline uses this

    draws = []
    for vibe in vibes:
        members = [s for s in songs if s["label"] == vibe]
        for d in range(N_DRAWS):
            seeds = rng.sample(members, N_SEEDS)
            seed_ids = {s["reccobeats_id"] for s in seeds}
            cands = [s for s in songs if s["reccobeats_id"] not in seed_ids]
            for name, fn in METHODS.items():
                scores = fn(seeds, cands, tie_rng)
                top = [cands[i] for i in np.argsort(-scores, kind="stable")[:TOP_K]]
                draws.append({"vibe": vibe, "draw": d, "method": name,
                              "hits": sum(t["label"] == vibe for t in top),
                              "seeds": " | ".join(s["title"] for s in seeds),
                              "top5": " | ".join(f"{t['title']} [{t['label']}]" for t in top)})

    with (OUT_DIR / "draws.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(draws[0]))
        w.writeheader()
        w.writerows(draws)

    summary = {"n_songs_used": len(songs), "draws_per_vibe": N_DRAWS, "seeds": N_SEEDS, "top_k": TOP_K,
               "random_seed": RANDOM_SEED, "vibes": {}, "methods": {}}
    n_cands = len(songs) - N_SEEDS
    for vibe in vibes:
        left = sum(s["label"] == vibe for s in songs) - N_SEEDS
        summary["vibes"][vibe] = {"songs": left + N_SEEDS, "same_vibe_candidates": left,
                                  "candidates": n_cands, "random_expected_hits": round(TOP_K * left / n_cands, 2)}
    for name in METHODS:
        per = {}
        for vibe in vibes + ["all"]:
            h = [x["hits"] for x in draws if x["method"] == name and (vibe == "all" or x["vibe"] == vibe)]
            per[vibe] = {"mean_hits": round(st.mean(h), 2), "se": round(st.stdev(h) / len(h) ** 0.5, 2),
                         "at_least_one": round(sum(x > 0 for x in h) / len(h), 2)}
        summary["methods"][name] = per
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"{len(songs)} songs used, {N_DRAWS} draws per vibe, {N_SEEDS} seeds, {n_cands} candidates per draw")
    for vibe, v in summary["vibes"].items():
        print(f"  {vibe}: {v['songs']} songs, {v['same_vibe_candidates']} same-vibe candidates, "
              f"random expects {v['random_expected_hits']} hits")
    head = f"{'method':40s}" + "".join(f"{v[:20]:>22s}" for v in vibes + ["all"])
    print("\nMean same-vibe hits in the top 5 (± standard error)\n" + head)
    for name, per in summary["methods"].items():
        print(f"{name:40s}" + "".join(f"{per[v]['mean_hits']:>15.2f} ± {per[v]['se']:.2f}" for v in vibes + ["all"]))


if __name__ == "__main__":
    main()
