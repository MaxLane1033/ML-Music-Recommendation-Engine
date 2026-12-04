"""Phase 2: ONE confirmatory run of the final phase-2 design on the untouched TEST songs.

Every phase-2 choice (retrieval, English filter, ranker, popularity blend, learned weights)
was made on development songs. Here vibes are sampled from the 41 test songs only, hits
are other test songs, and development songs are removed from pools (neither hit nor miss).
Run once; nothing was changed after seeing its output.

Usage:  python -m experiments.exploration.test_check
"""

from collections import defaultdict

import numpy as np

from .. import methods as M
from ..build_pools import PlaylistIndex, load_playlist, summarize
from ..common import DATA_DIR, EXP_DIR, RECCOBEATS_BASE, SEED, cached_get, read_json, write_json
from ..match_reccobeats import AUDIO_FEATURES, audio_features, plausible
from ..run_experiments import metrics
from .enrich_exploration import BATCH, batch_lookup
from .lang_filter_v5 import is_english_v6 as is_english_v7
from .small_vibes import build_pool, zscore

OUT = EXP_DIR / "exploration" / "test_check_results.json"
SIZES = (3, 5, 10)
N_EPISODES = 300


def main() -> None:
    from app import ranker_v2

    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    test = sorted(read_json(EXP_DIR / "splits.json")["test"])
    responses = {}
    for a in test:
        rid = feats[a]["reccobeats_id"]
        r = cached_get(RECCOBEATS_BASE + "/track/recommendation", [("size", 100), ("seeds", rid)], tag="probe:single-seed-all")
        content = r["body"].get("content", []) if r["status"] == 200 and isinstance(r["body"], dict) else []
        responses[rid] = [{**summarize(t), "api_rank": k + 1} for k, t in enumerate(content)]
    uniq = {c["reccobeats_id"]: c for lst in responses.values() for c in lst}
    english = {cid: bool(is_english_v7(c["title"], c["artist"])) for cid, c in uniq.items()}
    features = {}
    for cid in [c for c, ok in english.items() if ok]:
        f = audio_features(cid)
        if f and all(f[k] is not None for k in AUDIO_FEATURES) and plausible(f):
            features[cid] = f
    mb_path = EXP_DIR / "exploration" / "musicbrainz_exploration.json"
    mb = read_json(mb_path)
    missing = sorted({uniq[c]["isrc"] for c in features if uniq[c].get("isrc")} - set(mb))
    for k in range(0, len(missing), BATCH):
        mb.update(batch_lookup(missing[k:k + BATCH]))
    write_json(mb_path, mb)
    data = {"responses": responses, "english": english, "features": features,
            "years": {c: (mb.get(uniq[c].get("isrc") or "", {}) or {}).get("release_year") for c in features},
            "tags": {c: (mb.get(uniq[c].get("isrc") or "", {}) or {}).get("genre_tags") or {} for c in features}}
    mb_pl = read_json(DATA_DIR / "musicbrainz_era_genre.json")
    playlist = {a: {**feats[a], "era": (mb_pl.get(feats[a]["isrc"] or "", {}) or {}).get("release_year"),
                    "genre_tags": (mb_pl.get(feats[a]["isrc"] or "", {}) or {}).get("genre_tags") or {}} for a in test}
    print(f"{len(test)} test seeds -> {len(uniq)} unique candidates, {len(features)} English with features", flush=True)

    results, pools = {}, {}
    for S in SIZES:
        rows, info = defaultdict(list), defaultdict(list)
        for ep in range(N_EPISODES):
            rng = np.random.default_rng([SEED, 900, S, ep])
            seeds = [str(x) for x in rng.choice(test, S, replace=False)]
            pool, rel = build_pool(seeds, data, uniq, index, set(test) - set(seeds), feats)
            info["pool"].append(len(pool))
            info["hits"].append(int(rel.sum()))
            if len(pool) < 10:
                continue
            tb = rng.random(len(pool))
            inputs = [playlist[a] for a in seeds]
            final, _ = ranker_v2.score(inputs, pool, popularity_beta=0.25)
            half, _ = ranker_v2.score(inputs, pool, popularity_beta=0.5)
            no_pop, _ = ranker_v2.score(inputs, pool, popularity_beta=0.0)
            scores = {
                "FINAL phase-2 ranker (learned weights + year + 0.25 popularity)": final,
                "phase-2 ranker, 0.5 popularity": half,
                "phase-2 ranker without popularity blend": no_pop,
                "current app scoring, as deployed (era+genre)": M.current_app_scoring(inputs, pool, era=True, genre=True),
                "current app scoring, audio only": M.current_app_scoring(inputs, pool, era=False, genre=False),
                "popularity only": M.popularity(pool),
                "ReccoBeats order": -np.array([c["api_rank"] for c in pool], dtype=float),
            }
            for name, sc in scores.items():
                sc = np.asarray(sc, dtype=float)
                order = np.lexsort((tb, -sc))
                m = metrics(sc, rel, tb, n_total_rel=max(int(rel.sum()), 1))
                rows[name].append({"p@5": m["precision@5"], "any_hit@5": float(rel[order[:5]].any())})
            r = np.random.default_rng([SEED, 901, S, ep]).random((200, len(pool)))
            rows["random"].append({"p@5": float(np.mean([rel[np.argsort(-x)[:5]].mean() for x in r])),
                                   "any_hit@5": float(np.mean([rel[np.argsort(-x)[:5]].any() for x in r]))})
        results[str(S)] = {n: {k: (float(np.mean([x[k] for x in rs])), float(np.std([x[k] for x in rs]) / np.sqrt(len(rs))))
                               for k in rs[0]} | {"n_episodes": len(rs)} for n, rs in rows.items()}
        pools[str(S)] = {k: float(np.mean(v)) for k, v in info.items()}
        print(f"\n=== TEST-song vibes of {S}: mean pool {pools[str(S)]['pool']:.0f}, mean hits available {pools[str(S)]['hits']:.2f} ===")
        for n, v in sorted(results[str(S)].items(), key=lambda kv: -kv[1]["p@5"][0]):
            print(f"  {n:62s} P@5 {v['p@5'][0]:.3f}±{v['p@5'][1]:.3f}  any-hit@5 {v['any_hit@5'][0]:.2f}")
    write_json(OUT, {"pools": pools, "results": results, "note": "single confirmatory run on test songs; mean ± SE over episodes"})


if __name__ == "__main__":
    main()
