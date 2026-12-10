"""How strong should feedback be? Same simulation as feedback_sim.py, on the 128-song playlist
(108 usable), with the feedback strength varied.

Each draw: 5 random seeds from one vibe, 4 rounds of 5 recommendations from the closed pool
(nothing is shown twice). A simulated user who knows the labels gives feedback each round.

Feedback modes:
  none          no feedback (each round = next-best 5)
  app ranking   the app's 1-5 ranking at the app's strength (ranks 1-2 liked, 4-5 disliked)
  thumbs        thumbs up on every right-vibe song, thumbs down on every wrong-vibe song

Strength: after each round the vibe profile = seeds' average, moved `pull` of the way toward
the average liked song and `push` of the way away from the average disliked song (the app
uses pull 0.3, push 0.15). Thumbs is tried at pull 0.3 / 0.5 / 0.75 / 1.0 and
push 0 / 0.15 / 0.3 / 0.5 / 0.75 / 1.0 / 1.5 / 2.0 / 3.0 / 4.0 / 6.0 / 8.0 / 12.0.

Usage:  python -m experiments.feedback_strength
Output: experiments/feedback_strength/
"""

import itertools
import json
import random
import statistics as st

import numpy as np

from app import ranker_v2

from .common import ROOT
from .vibe_tuning import APP_W, N_SEEDS, VIBES, fetch_songs, weight_vector

BLOCKS = [("late night drive", 15), ("dancing on the beach", 10), ("workout", 13), ("morning groove", 25),
          ("late night drive", 10), ("dancing on the beach", 15), ("workout", 12), ("morning groove", 7),
          ("late night drive", 7), ("dancing on the beach", 7), ("workout", 7)]
ROUNDS, PER_ROUND, DRAWS = 4, 5, 500
DRAW_SEED = 1266
OUT_DIR = ROOT / "experiments" / "feedback_strength"

METHODS = {
    "App as shipped": {"year": 1.0, "popularity": 0.25, "features": "all"},
    "Best setting (85-song run)": {"year": 0.5, "popularity": 0.1, "features": "core"},
}
APP_PULL, APP_PUSH = 0.3, 0.15  # the app's 1-5 ranking strength when this test was run
MODES = [("none", 0.0, 0.0), ("app ranking", APP_PULL, APP_PUSH)] + [
    ("thumbs", pull, push) for pull, push in itertools.product([0.3, 0.5, 0.75, 1.0], [0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])]


def centre(seeds, liked, disliked, pull, push):
    years = [t["era"] for t in seeds if t.get("era")]
    vibe_year = float(np.mean(years)) if years else float(ranker_v2._CONST["mean"]["era"])
    c = ranker_v2._profile_matrix(seeds, vibe_year).mean(0)
    if liked and pull:
        c = c + pull * (ranker_v2._profile_matrix(liked, vibe_year).mean(0) - c)
    if disliked and push:
        c = c - push * (ranker_v2._profile_matrix(disliked, vibe_year).mean(0) - c)
    return c


def scores(seeds, liked, disliked, cands, cfg, pull, push):
    w = weight_vector(APP_W, cfg["year"], cfg["features"])
    dist = np.sqrt(ranker_v2._group_sq(ranker_v2.vectorize(cands), centre(seeds, liked, disliked, pull, push)) @ w)
    pop = np.array([float(c["popularity"]) for c in cands])
    return ranker_v2._z(-dist) + cfg["popularity"] * ranker_v2._z(pop)


def run_draw(vibe, seeds, pool, cfg, mode, pull, push, rng):
    shown, liked, disliked, hits = set(), [], [], []
    for _ in range(ROUNDS):
        cands = [s for s in pool if s["reccobeats_id"] not in shown]
        top = [cands[i] for i in np.argsort(-scores(seeds, liked, disliked, cands, cfg, pull, push),
                                            kind="stable")[:PER_ROUND]]
        shown |= {t["reccobeats_id"] for t in top}
        right = [t for t in top if t["label"] == vibe]
        wrong = [t for t in top if t["label"] != vibe]
        hits.append(len(right))
        if mode == "app ranking":
            rng.shuffle(right)
            rng.shuffle(wrong)
            ranked = right + wrong
            liked += ranked[:2]
            disliked += ranked[3:]
        elif mode == "thumbs":
            liked += right
            disliked += wrong
    return hits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    songs = [s for s in fetch_songs(BLOCKS, "apple-page-128") if s["reccobeats_id"]]

    # sanity checks: the app's own feedback math and scoring are reproduced exactly
    a, b, c = songs[:5], songs[5:7], songs[7:9]
    assert np.allclose(centre(a, b, c, APP_PULL, APP_PUSH), ranker_v2.profile_centre(a, b, c, APP_PULL, APP_PUSH))
    assert np.allclose(scores(a, b, c, songs[9:], METHODS["App as shipped"], APP_PULL, APP_PUSH),
                       ranker_v2.score(a, songs[9:], liked_tracks=b, disliked_tracks=c,
                                       like_pull=APP_PULL, dislike_push=APP_PUSH)[0])

    rng = random.Random(DRAW_SEED)
    draws = [(v, rng.sample([s for s in songs if s["label"] == v], N_SEEDS)) for v in VIBES for _ in range(DRAWS)]

    results = []
    for mname, cfg in METHODS.items():
        for mode, pull, push in MODES:
            user_rng = random.Random(DRAW_SEED + 1)
            rounds = [[] for _ in range(ROUNDS)]
            by_vibe = {v: [] for v in VIBES}
            for vibe, seeds in draws:
                ids = {s["reccobeats_id"] for s in seeds}
                hits = run_draw(vibe, seeds, [s for s in songs if s["reccobeats_id"] not in ids],
                                cfg, mode, pull, push, user_rng)
                for r, h in enumerate(hits):
                    rounds[r].append(h)
                by_vibe[vibe].append(sum(hits[1:]))
            later = [sum(x[1:]) for x in zip(*rounds)]
            results.append({"method": mname, "mode": mode, "pull": pull, "push": push,
                            "per_round": [round(st.mean(r), 2) for r in rounds],
                            "rounds_2_4": round(st.mean(later), 2),
                            "se": round(st.stdev(later) / len(later) ** 0.5, 2),
                            "by_vibe_rounds_2_4": {v: round(st.mean(h), 2) for v, h in by_vibe.items()}})

    (OUT_DIR / "summary.json").write_text(json.dumps(
        {"songs": len(songs), "per_vibe": {v: sum(s["label"] == v for s in songs) for v in VIBES},
         "draws_per_vibe": DRAWS, "rounds": ROUNDS, "results": results}, indent=1))

    print(f"{len(songs)} usable songs", {v: sum(s["label"] == v for s in songs) for v in VIBES})
    for mname in METHODS:
        rows = [r for r in results if r["method"] == mname]
        print(f"\n{mname}")
        for r in sorted(rows, key=lambda r: -r["rounds_2_4"]):
            name = r["mode"] if r["mode"] != "thumbs" else f"thumbs pull {r['pull']} push {r['push']}"
            print(f"  {name:30s} R1-R4 " + " ".join(f"{h:.2f}" for h in r["per_round"])
                  + f" | R2-4 {r['rounds_2_4']:.2f}±{r['se']:.2f} | "
                  + ", ".join(f"{v.split()[0]} {x:.2f}" for v, x in r["by_vibe_rounds_2_4"].items()))


if __name__ == "__main__":
    main()
