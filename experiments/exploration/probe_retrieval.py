"""Exploration (not part of the initial comparison): why does ReccoBeats never return
the playlist's own songs?

Uses only dev_fold0: seeds/targets come from its INPUT songs; "hits" are counted only
against dev_fold0's held-out songs and against playlist songs that never entered the
dataset (unmatched etc.). Test-split songs are never looked at.

Usage:  python -m experiments.exploration.probe_retrieval
"""

import json

import numpy as np

from app import language_filter, recommender

from ..build_pools import PlaylistIndex, load_playlist, summarize
from ..common import EXP_DIR, RECCOBEATS_BASE, SEED, cached_get, read_json, write_json
from ..match_reccobeats import AUDIO_FEATURES

N_CALLS = 10
OUT = EXP_DIR / "exploration" / "probe_retrieval_results.json"


def call(params, tag):
    r = cached_get(RECCOBEATS_BASE + "/track/recommendation", params, tag=tag)
    if r["status"] != 200 or not isinstance(r["body"], dict):
        return [], r["status"]
    return [summarize(t) for t in r["body"].get("content", [])], r["status"]


def main() -> None:
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    splits = read_json(EXP_DIR / "splits.json")
    sp = splits["splits"]["dev_fold0"]
    inputs, fold_targets = sp["inputs"], set(sp["targets"])
    test_ids = set(splits["test"])
    dataset_ids = set(feats)
    outside_dataset = {r["apple_track_id"] for r in apple} - dataset_ids  # unmatched / duplicates, never in any split

    rb = [feats[a]["reccobeats_id"] for a in inputs]
    target = recommender.centroid_target_features(
        recommender.build_centroid([{k: feats[a][k] for k in AUDIO_FEATURES} for a in inputs]))
    by_pop = [feats[a]["reccobeats_id"] for a in sorted(inputs, key=lambda a: -feats[a]["popularity"])]
    rng = np.random.default_rng([SEED, 500])

    def seeds5():
        return [str(s) for s in rng.choice(rb, 5, replace=False)]

    variants = {
        "V0 5 random seeds + targets, featureWeight=2 (current protocol)":
            lambda i: [("size", 100), ("featureWeight", 2.0)] + [("seeds", s) for s in seeds5()] + list(target.items()),
        "V1 5 random seeds only (no targets)":
            lambda i: [("size", 100)] + [("seeds", s) for s in seeds5()],
        "V2 5 random seeds + targets, featureWeight=5":
            lambda i: [("size", 100), ("featureWeight", 5.0)] + [("seeds", s) for s in seeds5()] + list(target.items()),
        "V3 5 random seeds + targets, featureWeight=0.5":
            lambda i: [("size", 100), ("featureWeight", 0.5)] + [("seeds", s) for s in seeds5()] + list(target.items()),
        "V4 1 seed per call (no targets)":
            lambda i: [("size", 100), ("seeds", str(rb[(i * 7) % len(rb)]))],
        "V5 5 most popular inputs as seeds (no targets)":
            lambda i: [("size", 100)] + [("seeds", s) for s in by_pop[5 * i: 5 * i + 5]],
    }

    results = {}
    for name, make in variants.items():
        items, statuses = [], []
        for i in range(N_CALLS):
            got, status = call(make(i), tag=f"probe:{name.split()[0]}:{i}")
            items += got
            statuses.append(status)
        uniq = {c["reccobeats_id"]: c for c in items}
        cands = list(uniq.values())
        hits_fold, hits_outside, hits_test_ignored, hits_inputs = set(), set(), 0, set()
        for c in cands:
            for aid in index.loose(c):
                if aid in fold_targets:
                    hits_fold.add(aid)
                elif aid in outside_dataset:
                    hits_outside.add(aid)
                elif aid in test_ids:
                    hits_test_ignored += 1  # counted but never reported per song
                else:
                    hits_inputs.add(aid)
        pops = np.array([c["popularity"] for c in cands]) if cands else np.array([0])
        eng = [language_filter.is_english(c["title"], c["artist"]) for c in cands]
        results[name] = {
            "http_statuses": sorted(set(statuses)), "returned": len(items), "unique": len(cands),
            "english_share": round(float(np.mean(eng)), 3) if cands else None,
            "popularity_p50_p90_max": [float(np.percentile(pops, 50)), float(np.percentile(pops, 90)), float(pops.max())],
            "n_popularity_ge_60": int((pops >= 60).sum()),
            "fold0_heldout_retrieved": sorted(feats[a]["title"] for a in hits_fold),
            "seed_input_songs_echoed": len(hits_inputs),
            "non_dataset_playlist_songs_retrieved": len(hits_outside),
            "example_results": [f"{c['title']} -- {c['artist']} (pop {c['popularity']})" for c in cands[:8]],
        }
        r = results[name]
        print(f"\n{name}\n  HTTP {r['http_statuses']} | {r['unique']} unique | English {r['english_share']} | "
              f"popularity p50/p90/max {r['popularity_p50_p90_max']} | >=60: {r['n_popularity_ge_60']}\n"
              f"  fold-0 held-out retrieved: {len(hits_fold)}/25 {r['fold0_heldout_retrieved']} | "
              f"seed/input songs echoed back: {len(hits_inputs)} | other playlist songs: {len(hits_outside)}")
    write_json(OUT, {"target_features_sent": target, "n_calls_per_variant": N_CALLS, "variants": results})


if __name__ == "__main__":
    main()
