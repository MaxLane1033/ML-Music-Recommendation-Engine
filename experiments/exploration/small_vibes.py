"""Phase 2: end-to-end simulation of realistic-size vibes (3 / 5 / 10 seed songs).

Each episode samples a vibe from DEVELOPMENT songs only, builds the pool the redesigned app
would rank (one seed-only ReccoBeats call per seed, union, v7 English filter, de-dup,
seeds removed), and scores every ranking method on that same pool. A "hit" is any OTHER
development playlist song in the pool. Anything equivalent to a TEST song (or to a
playlist song outside the dataset) is removed from the pool, so the test split stays
untouched and unlabeled playlist songs never count as misses.

Unlike phase 1 (about 100 input songs, injected targets), this measures what a user would
actually see: retrieval and ranking together, with few seeds.

Usage:  python -m experiments.exploration.small_vibes
"""

from collections import defaultdict

import numpy as np

from .. import methods as M
from ..build_pools import POOL_DIR, PlaylistIndex, load_playlist
from ..common import DATA_DIR, EXP_DIR, SEED, read_json, split_title, write_json
from ..features import Preprocessor, groups
from ..run_experiments import metrics

SIZES = (3, 5, 10)
N_EPISODES = 300
CAP = 200
OUT = EXP_DIR / "exploration" / "small_vibes_results.json"


def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def build_pool(seeds, data, uniq, index, dev_set, feats):
    seed_rb = {feats[a]["reccobeats_id"] for a in seeds}
    lists = [data["responses"][feats[a]["reccobeats_id"]] for a in seeds]
    order, seen = [], set()
    for pos in range(max(len(l) for l in lists)):
        for l in lists:
            if pos < len(l) and l[pos]["reccobeats_id"] not in seen:
                seen.add(l[pos]["reccobeats_id"])
                order.append({**l[pos], "api_rank": len(order) + 1})
    pool, labels, by_rec = [], [], {}
    for c in order:
        cid = c["reccobeats_id"]
        if cid in seed_rb or not data["english"].get(cid) or cid not in data["features"]:
            continue
        eq = index.loose(uniq[cid])
        if eq & set(seeds):
            continue  # a version of a seed: the app removes those
        if eq and not (eq & dev_set):
            continue  # a test-split or non-dataset playlist song: neither hit nor miss
        rec = c.get("isrc") or (split_title(c["title"])[0], c["artist_norm"][0] if c["artist_norm"] else "")
        if rec in by_rec:
            j = by_rec[rec]
            if c["popularity"] > pool[j]["popularity"]:
                pool[j] = {**pool[j], **{k: c[k] for k in ("popularity",)}}
            labels[j] = labels[j] or bool(eq & dev_set)
            continue
        by_rec[rec] = len(pool)
        pool.append({**c, **data["features"][cid], "cand_id": cid, "era": data["years"].get(cid),
                     "genre_tags": data["tags"].get(cid) or {}})
        labels.append(bool(eq & dev_set))
    return pool, np.array(labels, dtype=bool)


def main() -> None:
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    splits = read_json(EXP_DIR / "splits.json")
    dev = sorted(splits["dev"])
    data = read_json(EXP_DIR / "exploration" / "small_vibe_candidates.json")
    uniq = {c["reccobeats_id"]: c for lst in data["responses"].values() for c in lst}
    mb_pl = read_json(DATA_DIR / "musicbrainz_era_genre.json")
    playlist = {a: {**f, "era": (mb_pl.get(f["isrc"] or "", {}) or {}).get("release_year"),
                    "genre_tags": (mb_pl.get(f["isrc"] or "", {}) or {}).get("genre_tags") or {}}
                for a, f in feats.items() if a in set(dev)}

    # Same preprocessing as phase 1 (scaler fit on dev A1 distractors).
    background, seen = [], set()
    for n in [f"dev_fold{k}" for k in range(5)]:
        rel = set(read_json(POOL_DIR / f"{n}_labels.json")["fixed_pool"]["relevant"])
        for c in read_json(POOL_DIR / f"{n}_candidates.json"):
            if c["cand_id"] not in rel and c["cand_id"] not in seen:
                seen.add(c["cand_id"])
                background.append({**c, "era": (mb_pl.get(c.get("isrc") or "", {}) or {}).get("release_year")})
    preps = {fs: Preprocessor.fit(background, fs) for fs in ("audio", "audio+era")}
    a2 = read_json(EXP_DIR / "results" / "selected_configs.json")["A2"]["learned_weights"]["audio+era"]["weights"]
    w_learned = np.array(list(a2.values()))

    def era_penalized(tracks):
        # Unknown release year -> treated as far from the 2010s instead of as "average".
        return [{**t, "era": t["era"] or 1950} for t in tracks]

    def methods(inputs, pool):
        Xa_in, Xa = preps["audio"].transform(inputs), preps["audio"].transform(pool)
        Xe_in, Xe = preps["audio+era"].transform(inputs), preps["audio+era"].transform(pool)
        Xp = preps["audio+era"].transform(era_penalized(pool))
        pop = zscore(M.popularity(pool))
        s = {
            "api_order": -np.array([c["api_rank"] for c in pool], dtype=float),
            "popularity": M.popularity(pool),
            "app scoring, audio only": M.current_app_scoring(inputs, pool, era=False, genre=False),
            "app scoring, as deployed (era+genre)": M.current_app_scoring(inputs, pool, era=True, genre=True),
            "app pipeline (popularity gate + shortlist)": M.current_app_pipeline(inputs, pool),
            "centroid [audio]": M.centroid(Xa_in, Xa),
            "centroid [audio+era]": M.centroid(Xe_in, Xe),
            "centroid [audio+era, unknown year penalized]": M.centroid(Xe_in, Xp),
            **{f"knn k={k} [audio+era]": M.knn(Xe_in, Xe, k) for k in (1, 2, 3)},
            **{f"cosine k={k} [audio+era]": M.cosine(Xe_in, Xe, k) for k in (1, 3)},
            "gmm 1-diag reg0.1 [audio+era]": M.gmm(Xe_in, Xe, 1, "diag", 0.1, SEED)[0] if len(inputs) >= 3 else np.zeros(len(pool)),
            "learned weights (A2 dev) [audio+era]": M.weighted_centroid(Xe_in, Xe, w_learned, groups("audio+era")),
            "learned weights [audio+era, unknown year penalized]": M.weighted_centroid(Xe_in, Xp, w_learned, groups("audio+era")),
        }
        # Popularity blends: vibe score (z-scored within the pool) + beta * popularity z-score.
        for base in ("knn k=2 [audio+era]", "learned weights [audio+era, unknown year penalized]", "centroid [audio+era, unknown year penalized]"):
            for beta in (0.25, 0.5, 1.0):
                s[f"{base} + {beta} x popularity"] = zscore(s[base]) + beta * pop
        # The app can't fetch audio features for ~900 candidates per round, so it would rank
        # only the CAP most popular. Same scorers, with everything else pushed to the bottom.
        cap = np.zeros(len(pool), dtype=bool)
        cap[np.argsort(-M.popularity(pool))[:CAP]] = True
        for base in ("knn k=2 [audio+era] + 0.5 x popularity",
                     "learned weights [audio+era, unknown year penalized] + 0.5 x popularity",
                     "centroid [audio+era, unknown year penalized] + 0.5 x popularity"):
            s[f"{base} | only {CAP} most popular ranked"] = np.where(cap, s[base], -1e9)
        return s

    results, pools_info = {}, {}
    for S in SIZES:
        rows = defaultdict(list)
        info = defaultdict(list)
        for ep in range(N_EPISODES):
            rng = np.random.default_rng([SEED, 700, S, ep])
            seeds = [str(x) for x in rng.choice(dev, S, replace=False)]
            pool, rel = build_pool(seeds, data, uniq, index, set(dev) - set(seeds), feats)
            info["pool_size"].append(len(pool))
            info["hits_in_pool"].append(int(rel.sum()))
            if len(pool) < 10:
                continue
            tb = rng.random(len(pool))
            inputs = [playlist[a] for a in seeds]
            for name, sc in methods(inputs, pool).items():
                m = metrics(np.asarray(sc, dtype=float), rel, tb, n_total_rel=max(int(rel.sum()), 1))
                order = np.lexsort((tb, -np.asarray(sc, dtype=float)))
                top5 = [pool[i] for i in order[:5]]
                years = [c["era"] for c in top5 if c.get("era")]
                rows[name].append({"p@5": m["precision@5"], "p@10": m["precision@10"],
                                   "any_hit@5": float(rel[order[:5]].any()),
                                   "top5_share_2008_2016": (sum(2008 <= y <= 2016 for y in years) / 5),
                                   "top5_median_popularity": float(np.median([c["popularity"] for c in top5]))})
            r = np.random.default_rng([SEED, 701, S, ep]).random((200, len(pool)))
            rows["random"].append({"p@5": float(np.mean([rel[np.argsort(-x)[:5]].mean() for x in r])),
                                   "p@10": float(np.mean([rel[np.argsort(-x)[:10]].mean() for x in r])),
                                   "any_hit@5": float(np.mean([rel[np.argsort(-x)[:5]].any() for x in r])),
                                   "top5_share_2008_2016": float("nan"), "top5_median_popularity": float("nan")})
        summary = {}
        for name, rs in rows.items():
            summary[name] = {k: (float(np.nanmean([r[k] for r in rs])), float(np.nanstd([r[k] for r in rs]) / np.sqrt(len(rs))))
                             for k in rs[0]}
            summary[name]["n_episodes"] = len(rs)
        results[str(S)] = summary
        pools_info[str(S)] = {k: [float(np.mean(v)), float(np.median(v))] for k, v in info.items()}
        print(f"\n=== vibes of {S} seeds: mean pool {pools_info[str(S)]['pool_size'][0]:.0f}, "
              f"mean playlist hits available {pools_info[str(S)]['hits_in_pool'][0]:.2f} ===")
        for name, v in sorted(summary.items(), key=lambda kv: -kv[1]["p@5"][0]):
            print(f"  {name:62s} P@5 {v['p@5'][0]:.3f}±{v['p@5'][1]:.3f}  P@10 {v['p@10'][0]:.3f}  "
                  f"any-hit@5 {v['any_hit@5'][0]:.2f}  top5 2008-16 {v['top5_share_2008_2016'][0]:.2f}  "
                  f"top5 pop {v['top5_median_popularity'][0]:.0f}")
    write_json(OUT, {"sizes": SIZES, "n_episodes": N_EPISODES, "pools": pools_info, "results": results,
                     "metric_note": "mean ± standard error over episodes; P@K = share of top K that are other dev playlist songs"})


if __name__ == "__main__":
    main()
