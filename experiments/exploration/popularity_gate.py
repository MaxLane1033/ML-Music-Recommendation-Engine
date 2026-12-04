"""Phase 2, after the live app check: does a "closeness gate" stop very popular but off-vibe
songs (e.g. 2025 hits in a 2010-2011 vibe) from reaching the top 5? DEVELOPMENT songs only.

Live check: about one song per round was a hugely popular recent hit with a much lower match
score. Variants: the popularity blend only counts for candidates whose closeness is at least
the pool median (gate=0.5) / top 30% (gate=0.7); others get no popularity bonus.
Decision rule, fixed before running: adopt a gate only if dev P@5 does not drop (beyond 1 SE)
AND the top-5 on-era share (2008-2016) rises by at least 5 points. The test split is NOT rerun.

Usage:  python -m experiments.exploration.popularity_gate
"""

from collections import defaultdict

import numpy as np

from ..build_pools import PlaylistIndex, load_playlist
from ..common import DATA_DIR, EXP_DIR, SEED, read_json, write_json
from ..run_experiments import metrics
from .small_vibes import build_pool

OUT = EXP_DIR / "exploration" / "popularity_gate_results.json"


def gated(ranker_v2, inputs, pool, beta, gate):
    _, clos = ranker_v2.score(inputs, pool, popularity_beta=0.0)
    z = lambda x: (x - x.mean()) / x.std() if x.std() > 1e-9 else np.zeros_like(x)
    pop = z(np.array([float(c.get("popularity") or 0) for c in pool]))
    bonus = beta * pop
    if gate is not None:
        bonus = np.where(clos >= np.quantile(clos, gate), bonus, np.minimum(bonus, 0.0))
    return z(clos) + bonus


def main() -> None:
    from app import ranker_v2
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    dev = sorted(read_json(EXP_DIR / "splits.json")["dev"])
    data = read_json(EXP_DIR / "exploration" / "small_vibe_candidates.json")
    uniq = {c["reccobeats_id"]: c for lst in data["responses"].values() for c in lst}
    mb_pl = read_json(DATA_DIR / "musicbrainz_era_genre.json")
    playlist = {a: {**feats[a], "era": (mb_pl.get(feats[a]["isrc"] or "", {}) or {}).get("release_year")} for a in dev}
    variants = {"beta 0.25, no gate (current)": (0.25, None), "beta 0.25, gate median": (0.25, 0.5),
                "beta 0.25, gate top 30%": (0.25, 0.7), "beta 0.5, gate median": (0.5, 0.5)}
    results = {}
    for S in (3, 5, 10):
        rows = defaultdict(list)
        for ep in range(300):
            rng = np.random.default_rng([SEED, 700, S, ep])  # same vibes as small_vibes.py
            seeds = [str(x) for x in rng.choice(dev, S, replace=False)]
            pool, rel = build_pool(seeds, data, uniq, index, set(dev) - set(seeds), feats)
            if len(pool) < 10:
                continue
            tb = rng.random(len(pool))
            inputs = [playlist[a] for a in seeds]
            for name, (beta, gate) in variants.items():
                sc = gated(ranker_v2, inputs, pool, beta, gate)
                order = np.lexsort((tb, -sc))
                years = [pool[i]["era"] for i in order[:5] if pool[i].get("era")]
                m = metrics(sc, rel, tb, n_total_rel=max(int(rel.sum()), 1))
                rows[name].append({"p@5": m["precision@5"], "any_hit@5": float(rel[order[:5]].any()),
                                   "on_era": sum(2008 <= y <= 2016 for y in years) / 5,
                                   "after_2018": sum(y > 2018 for y in years) / 5})
        results[str(S)] = {n: {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]) / np.sqrt(len(rs))))
                               for k in rs[0]} for n, rs in rows.items()}
        print(f"\n=== dev vibes of {S} ===")
        for n, v in results[str(S)].items():
            print(f"  {n:32s} P@5 {v['p@5'][0]:.3f}±{v['p@5'][1]:.3f}  any-hit {v['any_hit@5'][0]:.2f}  "
                  f"on-era {v['on_era'][0]:.2f}  post-2018 {v['after_2018'][0]:.2f}")
    write_json(OUT, results)


if __name__ == "__main__":
    main()
