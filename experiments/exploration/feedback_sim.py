"""Phase 2: simulated "Rank Recs" feedback over several rounds (dev songs only).

Each episode: a vibe of 5 dev seed songs, its seed-only candidate pool (as in
small_vibes.py), and 4 rounds of 5 recommendations (songs already shown are excluded).
After each round a simulated user ranks the 5 songs and the strategy updates the ranking.

Simulated user (a PROXY for the real one): prefers held-out playlist songs (other dev
songs), then candidates closest to the hidden playlist -- mean distance to their 5
nearest non-seed dev songs in the standardized audio+release-year space. Because that
proxy lives in the same feature space the rankers use, it flatters feature-based feedback;
real rankings from Max are the actual test.

Strategies:
  none          ranking never changes (only already-shown songs drop out)
  rocchio       the app's current rule: move the profile 30% toward #1-2, 15% away from #4-5
  seed+penalty  #1-2 become extra seed songs; candidates close to #4-5 are pushed down
Base ranking: the selected phase-2 scorer (see BASE below).

Usage:  python -m experiments.exploration.feedback_sim
"""

import numpy as np

from .. import methods as M
from ..build_pools import POOL_DIR, PlaylistIndex, load_playlist
from ..common import DATA_DIR, EXP_DIR, SEED, read_json, write_json
from ..features import Preprocessor, groups
from .small_vibes import build_pool, zscore

N_EPISODES = 150
N_SEEDS = 5
ROUNDS = 4
PER_ROUND = 5
POP_BETA = 0.25         # popularity blend of the final phase-2 ranker
DISLIKE_GAMMA = 0.5     # strength of the push away from disliked songs
OUT = EXP_DIR / "exploration" / "feedback_sim_results.json"


def main() -> None:
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    dev = sorted(read_json(EXP_DIR / "splits.json")["dev"])
    data = read_json(EXP_DIR / "exploration" / "small_vibe_candidates.json")
    uniq = {c["reccobeats_id"]: c for lst in data["responses"].values() for c in lst}
    mb_pl = read_json(DATA_DIR / "musicbrainz_era_genre.json")
    playlist = {a: {**f, "era": (mb_pl.get(f["isrc"] or "", {}) or {}).get("release_year")} for a, f in feats.items() if a in set(dev)}
    background, seen = [], set()
    for n in [f"dev_fold{k}" for k in range(5)]:
        rel = set(read_json(POOL_DIR / f"{n}_labels.json")["fixed_pool"]["relevant"])
        for c in read_json(POOL_DIR / f"{n}_candidates.json"):
            if c["cand_id"] not in rel and c["cand_id"] not in seen:
                seen.add(c["cand_id"])
                background.append({**c, "era": (mb_pl.get(c.get("isrc") or "", {}) or {}).get("release_year")})
    prep = Preprocessor.fit(background, "audio+era")
    w = np.array(list(read_json(EXP_DIR / "results" / "selected_configs.json")["A2"]["learned_weights"]["audio+era"]["weights"].values()))
    G = groups("audio+era")

    def X(tracks):  # CANDIDATES: unknown release year treated as far from the 2010s (phase-2 choice)
        return prep.transform([{**t, "era": t.get("era") or 1950} for t in tracks])

    def X_profile(tracks, fallback_year):
        # PROFILE songs (seeds, liked): an unknown year must not drag the vibe's era centre
        # to 1950 -- it takes the vibe's mean known year instead (bug found in the first run).
        return prep.transform([{**t, "era": t.get("era") or fallback_year} for t in tracks])

    def wdist(Xc, centre):
        return np.sqrt(M._group_sq_diffs(Xc, centre, G) @ w)

    totals = {s: np.zeros(ROUNDS) for s in ("none", "rocchio", "seed+penalty", "seed only", "penalty only")}
    proxy_q = {s: np.zeros(ROUNDS) for s in totals}
    n_eps = 0
    for ep in range(N_EPISODES):
        rng = np.random.default_rng([SEED, 800, ep])
        seeds = [str(x) for x in rng.choice(dev, N_SEEDS, replace=False)]
        hidden = [a for a in dev if a not in seeds]
        pool, rel = build_pool(seeds, data, uniq, index, set(hidden), feats)
        if len(pool) < ROUNDS * PER_ROUND * 3:
            continue
        n_eps += 1
        seed_years = [playlist[a]["era"] for a in seeds if playlist[a].get("era")]
        vibe_year = float(np.mean(seed_years)) if seed_years else 2012.0
        Xc, Xs, Xh = X(pool), X_profile([playlist[a] for a in seeds], vibe_year), X([playlist[a] for a in hidden])
        Xc_prof = X_profile(pool, vibe_year)  # the same candidates, encoded as profile songs if liked
        pop = zscore(M.popularity(pool))
        d_hidden = np.sqrt(M._sq_dists(Xc, Xh))
        proxy = -np.sort(d_hidden, axis=1)[:, :5].mean(1)  # higher = closer to the hidden playlist
        user_score = rel * 100.0 + proxy

        for strat in totals:
            shown = np.zeros(len(pool), dtype=bool)
            centre = Xs.mean(0)
            liked, disliked = [], []
            for r in range(ROUNDS):
                if strat in ("seed+penalty", "seed only") and liked:
                    centre = np.vstack([Xs, Xc_prof[liked]]).mean(0)
                base = -wdist(Xc, centre)
                score = zscore(base) + POP_BETA * pop
                if strat in ("seed+penalty", "penalty only") and disliked:
                    close_to_bad = -np.sqrt(M._sq_dists(Xc, Xc[disliked])).min(1)
                    score = score - DISLIKE_GAMMA * zscore(close_to_bad)
                score[shown] = -np.inf
                picks = np.argsort(-score)[:PER_ROUND]
                shown[picks] = True
                totals[strat][r] += rel[picks].sum()
                proxy_q[strat][r] += proxy[picks].mean()
                ranked = picks[np.argsort(-user_score[picks])]
                if strat == "rocchio":
                    lk, dl = Xc_prof[ranked[:2]].mean(0), Xc_prof[ranked[3:]].mean(0)
                    centre = centre + 0.3 * (lk - centre) - 0.15 * (dl - centre)
                elif strat != "none":
                    liked += list(ranked[:2])
                    disliked += list(ranked[3:])

    out = {"n_episodes": n_eps, "rounds": ROUNDS,
           "playlist_hits_per_round": {s: (v / n_eps).round(3).tolist() for s, v in totals.items()},
           "mean_proxy_closeness_per_round": {s: (v / n_eps).round(3).tolist() for s, v in proxy_q.items()},
           "note": "hits = held-out dev playlist songs among each round's 5; proxy closeness is the simulated user's own score (higher = closer to the hidden playlist)"}
    write_json(OUT, out)
    print(f"{n_eps} episodes")
    for s in totals:
        print(f"  {s:14s} hits/round {out['playlist_hits_per_round'][s]}  total {sum(out['playlist_hits_per_round'][s]):.2f}  "
              f"proxy closeness {out['mean_proxy_closeness_per_round'][s]}")


if __name__ == "__main__":
    main()
