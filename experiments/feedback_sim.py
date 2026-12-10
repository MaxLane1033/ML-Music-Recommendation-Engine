"""Does user feedback improve later rounds? Simulated on the 85 usable hand-labeled songs.

Each draw: 5 random seeds from one vibe; 4 rounds of 5 recommendations from the closed pool
(songs already shown are never shown again, as in the app). A simulated user who knows the
labels gives feedback after each round:

  none         no feedback: each round is just the method's next-best 5 songs
  app ranking  the app's 1-5 ranking: right-vibe songs ranked on top (random order among
               them), wrong-vibe songs below; ranks 1-2 count as liked, 4-5 as disliked,
               even when that means "liking" a wrong-vibe song
  thumbs       thumbs up on every right-vibe song, thumbs down on every wrong-vibe song

Feedback is applied exactly as the app does (ranker_v2.profile_centre): the vibe profile
moves 30% toward the liked songs and 15% away from the disliked ones, using every round so far.

Usage:  python -m experiments.feedback_sim
Output: experiments/feedback_sim/
"""

import json
import random
import statistics as st

import numpy as np

from app import ranker_v2

from .common import ROOT
from .vibe_tuning import APP_W, N_SEEDS, VIBES, fetch_songs, weight_vector

ROUNDS, PER_ROUND, DRAWS = 4, 5, 500
DRAW_SEED = 1265
OUT_DIR = ROOT / "experiments" / "feedback_sim"

METHODS = {
    "App as shipped": {"year": 1.0, "popularity": 0.25, "features": "all"},
    "Best setting from all-songs run": {"year": 0.5, "popularity": 0.1, "features": "core"},
}
MODES = ["none", "app ranking", "thumbs"]


def scores(seeds, liked, disliked, cands, cfg):
    w = weight_vector(APP_W, cfg["year"], cfg["features"])
    centre = ranker_v2.profile_centre(seeds, liked or None, disliked or None, 0.3, 0.15)  # the app's strength at the time
    dist = np.sqrt(ranker_v2._group_sq(ranker_v2.vectorize(cands), centre) @ w)
    pop = np.array([float(c["popularity"]) for c in cands])
    return ranker_v2._z(-dist) + cfg["popularity"] * ranker_v2._z(pop)


def run_draw(vibe, seeds, pool, cfg, mode, rng):
    shown, liked, disliked, hits = set(), [], [], []
    for _ in range(ROUNDS):
        cands = [s for s in pool if s["reccobeats_id"] not in shown]
        top = [cands[i] for i in np.argsort(-scores(seeds, liked, disliked, cands, cfg), kind="stable")[:PER_ROUND]]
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
    songs = [s for s in fetch_songs() if s["reccobeats_id"]]

    # sanity check: with no feedback, our scoring equals the app's own ranker for the shipped settings
    chk = songs[:N_SEEDS]
    assert np.allclose(scores(chk, [], [], songs[N_SEEDS:], METHODS["App as shipped"]),
                       ranker_v2.score(chk, songs[N_SEEDS:])[0])

    rng = random.Random(DRAW_SEED)
    draws = [(v, rng.sample([s for s in songs if s["label"] == v], N_SEEDS)) for v in VIBES for _ in range(DRAWS)]

    results = {}
    for mname, cfg in METHODS.items():
        results[mname] = {}
        for mode in MODES:
            user_rng = random.Random(DRAW_SEED + 1)  # same simulated-user choices for every method
            per_round = [[] for _ in range(ROUNDS)]
            per_vibe = {v: [] for v in VIBES}
            for vibe, seeds in draws:
                ids = {s["reccobeats_id"] for s in seeds}
                hits = run_draw(vibe, seeds, [s for s in songs if s["reccobeats_id"] not in ids], cfg, mode, user_rng)
                for r, h in enumerate(hits):
                    per_round[r].append(h)
                per_vibe[vibe].append(sum(hits[1:]))
            results[mname][mode] = {
                "hits_per_round": [round(st.mean(h), 2) for h in per_round],
                "rounds_2_to_4_total": round(st.mean(sum(x[r] for r in range(1, ROUNDS)) for x in zip(*per_round)), 2),
                "rounds_2_to_4_by_vibe": {v: round(st.mean(h), 2) for v, h in per_vibe.items()},
            }
    (OUT_DIR / "summary.json").write_text(json.dumps(
        {"songs": len(songs), "draws_per_vibe": DRAWS, "rounds": ROUNDS, "results": results}, indent=1))

    for mname, by_mode in results.items():
        print(f"\n{mname}")
        print(f"  {'feedback':12s}{'R1':>6s}{'R2':>6s}{'R3':>6s}{'R4':>6s}{'R2-4 total':>12s}   by vibe (R2-4)")
        for mode, r in by_mode.items():
            print(f"  {mode:12s}" + "".join(f"{h:>6.2f}" for h in r["hits_per_round"])
                  + f"{r['rounds_2_to_4_total']:>12.2f}   "
                  + ", ".join(f"{v.split()[0]} {x:.2f}" for v, x in r["rounds_2_to_4_by_vibe"].items()))


if __name__ == "__main__":
    main()
