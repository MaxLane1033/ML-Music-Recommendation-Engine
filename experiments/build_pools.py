"""Step 3: reproducible splits + one cached candidate pool per split.

Splits (seed 1261): matched playlist songs are shuffled; 25% become the final TEST
targets (untouched until the end); the remaining 75% (DEV) are split into 5 folds.
  dev_foldK : inputs = DEV minus fold K,  targets = fold K
  test      : inputs = all DEV songs,     targets = TEST songs

Retrieval (per split, inputs ONLY -- held-out songs are never sent to ReccoBeats):
N_CALLS calls to /track/recommendation, each with 5 seeds drawn from that split's
inputs (different seeds per call, so every input gets a chance to steer retrieval),
target features = the app's own centroid of all inputs, featureWeight = 2.0 (app
default), size = 100 (API maximum). Responses are cached; ReccoBeats is
non-deterministic, so the cache is the canonical record.

Pool cleaning (mirrors the app, plus label hygiene):
  * drop anything equivalent to ANY playlist song (same ReccoBeats id or ISRC, or same
    core title + a shared artist -- i.e. any version/remix of it), so no unlabeled
    playlist song can hide among the distractors;
  * app's English-only filter (app/language_filter.py);
  * de-duplicate recordings (ISRC, then title + primary artist), keeping the most
    popular copy.
Then N_DISTRACTORS are sampled (seeded) from what's left, skipping any without audio
features.

Two pools per split share those distractors:
  fixed pool : distractors + ALL held-out targets injected (isolates ranking quality)
  live pool  : distractors + only the held-out songs ReccoBeats actually returned and
               the English filter kept (end-to-end: retrieval x ranking)
Files written to experiments/pools/:  <split>_candidates.json (features only, shuffled),
<split>_labels.json (relevance), <split>_retrieval.json (API ranks, coverage details).

Usage:  python -m experiments.build_pools
"""

import csv
from collections import defaultdict

import numpy as np

from app import language_filter, recommender

from .common import (
    DATA_DIR, EXP_DIR, RECCOBEATS_BASE, SEED, artist_names, cached_get, norm_text,
    split_title, stats, write_json,
)
from .match_reccobeats import AUDIO_FEATURES, audio_features

POOL_DIR = EXP_DIR / "pools"
SPLITS_PATH = EXP_DIR / "splits.json"
TEST_FRACTION = 0.25
N_FOLDS = 5
N_CALLS = 15  # ~75% of returned candidates are non-English for this vibe; 15 calls leave ~300 English ones
CALL_SIZE = 100
SEEDS_PER_CALL = 5
FEATURE_WEIGHT = 2.0
N_DISTRACTORS = 300


def load_playlist():
    with (DATA_DIR / "early_2010s_pop.csv").open() as f:
        apple = list(csv.DictReader(f))
    with (DATA_DIR / "reccobeats_matches.csv").open() as f:
        matches = {r["apple_track_id"]: r for r in csv.DictReader(f)}
    with (DATA_DIR / "playlist_features.csv").open() as f:
        feats = {}
        for r in csv.DictReader(f):
            feats[r["apple_track_id"]] = {**r, **{k: float(r[k]) for k in AUDIO_FEATURES},
                                          "key": int(float(r["key"])), "mode": int(float(r["mode"])),
                                          "popularity": int(r["popularity"] or 0)}
    return apple, matches, feats


class PlaylistIndex:
    """Answers 'is this candidate the same song as (some) playlist song?'"""

    def __init__(self, apple_rows, matches):
        self.by_id, self.by_isrc = {}, {}
        self.by_title_artist = defaultdict(set)
        for r in apple_rows:
            aid = r["apple_track_id"]
            core, _ = split_title(r["title"])
            for a in set(artist_names(r["artist"])) | {norm_text(x) for x in r["artist_links"].split(" | ")}:
                self.by_title_artist[(core, a)].add(aid)
            m = matches.get(aid)
            if m and m["reccobeats_id"]:
                self.by_id[m["reccobeats_id"]] = aid
            if m and m["isrc"]:
                self.by_isrc[m["isrc"]] = aid

    def strict(self, cand) -> set:
        out = set()
        if cand["reccobeats_id"] in self.by_id:
            out.add(self.by_id[cand["reccobeats_id"]])
        if cand.get("isrc") and cand["isrc"] in self.by_isrc:
            out.add(self.by_isrc[cand["isrc"]])
        return out

    def loose(self, cand) -> set:
        core, _ = split_title(cand["title"])
        out = set()
        for a in cand["artist_norm"]:
            out |= self.by_title_artist.get((core, a), set())
        return out | self.strict(cand)


def make_splits(feats) -> dict:
    ids = sorted(feats)
    rng = np.random.default_rng(SEED)
    perm = [str(x) for x in rng.permutation(ids)]
    n_test = round(len(ids) * TEST_FRACTION)
    test, dev = sorted(perm[:n_test]), perm[n_test:]
    folds = np.array_split(np.array(rng.permutation(dev), dtype=object), N_FOLDS)
    splits = {}
    for k, fold in enumerate(folds):
        fold = sorted(map(str, fold))
        splits[f"dev_fold{k}"] = {"inputs": sorted(set(dev) - set(fold)), "targets": fold}
    splits["test"] = {"inputs": sorted(dev), "targets": test}
    return {"seed": SEED, "test_fraction": TEST_FRACTION, "n_folds": N_FOLDS,
            "n_matched": len(ids), "dev": sorted(dev), "test": test, "splits": splits}


def summarize(raw):
    return {"reccobeats_id": raw["id"], "title": raw.get("trackTitle", ""),
            "artist": ", ".join(a["name"] for a in raw.get("artists", [])),
            "artist_norm": [norm_text(a["name"]) for a in raw.get("artists", [])],
            "isrc": raw.get("isrc"), "popularity": raw.get("popularity", 0), "spotify_url": raw.get("href")}


def retrieve(split_name, split_idx, inputs, feats):
    rng = np.random.default_rng([SEED, split_idx])
    centroid = recommender.build_centroid([{k: feats[a][k] for k in AUDIO_FEATURES} for a in inputs])
    target = recommender.centroid_target_features(centroid)
    rb_ids = [feats[a]["reccobeats_id"] for a in inputs]
    calls = []
    for c in range(N_CALLS):
        seeds = [str(s) for s in rng.choice(rb_ids, SEEDS_PER_CALL, replace=False)]
        params = [("size", CALL_SIZE), ("featureWeight", FEATURE_WEIGHT)] + [("seeds", s) for s in seeds] \
            + [(k, v) for k, v in target.items()]
        r = cached_get(RECCOBEATS_BASE + "/track/recommendation", params, tag=f"pool:{split_name}:call{c}")
        content = r["body"].get("content", []) if r["status"] == 200 and isinstance(r["body"], dict) else []
        calls.append({"seed_ids": seeds, "status": r["status"], "items": [summarize(t) for t in content]})
    # Interleave calls by position (all #1s, then all #2s, ...) -> one "API order".
    order, seen = [], set()
    for pos in range(max(len(c["items"]) for c in calls)):
        for ci, c in enumerate(calls):
            if pos < len(c["items"]) and c["items"][pos]["reccobeats_id"] not in seen:
                seen.add(c["items"][pos]["reccobeats_id"])
                order.append({**c["items"][pos], "api_rank": len(order) + 1, "call": ci, "call_position": pos + 1})
    return target, calls, order


def main() -> None:
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    splits = make_splits(feats)
    write_json(SPLITS_PATH, splits)
    print(f"Splits: {len(splits['dev'])} dev / {len(splits['test'])} test (of {splits['n_matched']} matched)")

    english_cache: dict[str, bool] = {}

    def is_english(c):
        if c["reccobeats_id"] not in english_cache:
            english_cache[c["reccobeats_id"]] = language_filter.is_english_v1(c["title"], c["artist"])
        return english_cache[c["reccobeats_id"]]

    for split_idx, (name, sp) in enumerate(splits["splits"].items()):
        inputs, targets = sp["inputs"], set(sp["targets"])
        target_feats, calls, order = retrieve(name, split_idx, inputs, feats)

        # --- coverage of held-out targets in the RAW retrieval (before any filtering)
        coverage = {t: {"strict": None, "loose": None} for t in targets}
        for c in order:
            for kind, hits in (("strict", index.strict(c)), ("loose", index.loose(c))):
                for t in hits & targets:
                    if coverage[t][kind] is None:
                        coverage[t][kind] = {"reccobeats_id": c["reccobeats_id"], "title": c["title"],
                                             "artist": c["artist"], "api_rank": c["api_rank"],
                                             "passes_english_filter": is_english(c)}

        # --- clean distractor stream
        clean, by_isrc, by_ta, dropped = [], {}, {}, defaultdict(int)
        for c in order:
            if index.loose(c):
                dropped["playlist_equivalent"] += 1
                continue
            if not is_english(c):
                dropped["non_english"] += 1
                continue
            core, _ = split_title(c["title"])
            ta = (core, c["artist_norm"][0] if c["artist_norm"] else "")
            key = c.get("isrc") or None
            dup_of = (by_isrc.get(key) if key else None) or by_ta.get(ta)
            if dup_of is not None:
                dropped["duplicate_recording"] += 1
                if c["popularity"] > clean[dup_of]["popularity"]:
                    clean[dup_of] = {**c, "api_rank": clean[dup_of]["api_rank"]}
                continue
            if key:
                by_isrc[key] = len(clean)
            by_ta[ta] = len(clean)
            clean.append(c)

        rng = np.random.default_rng([SEED, split_idx, 1])
        distractors, no_features = [], 0
        for i in rng.permutation(len(clean)):
            if len(distractors) == N_DISTRACTORS:
                break
            f = audio_features(clean[i]["reccobeats_id"])
            if f is None or any(f[k] is None for k in AUDIO_FEATURES):
                no_features += 1
                continue
            distractors.append({**clean[i], **f})

        # --- assemble candidates (features only) and labels (separately)
        # Candidate ids are plain ReccoBeats ids for everything, so an id never reveals
        # whether a candidate is an injected playlist song or a retrieved distractor.
        candidates, labels_fixed, live_ids, labels_live = {}, {}, [], {}
        for d in distractors:
            cid = d["reccobeats_id"]
            candidates[cid] = d
            labels_fixed[cid] = 0
            live_ids.append(cid)
            labels_live[cid] = 0
        target_of = {}
        for t in sorted(targets):
            f = feats[t]
            cid = f["reccobeats_id"]
            target_of[cid] = t
            candidates[cid] = {"reccobeats_id": f["reccobeats_id"], "title": f["title"], "artist": f["artist"],
                               "isrc": f["isrc"], "popularity": f["popularity"],
                               "spotify_url": matches[t]["spotify_url"], **{k: f[k] for k in AUDIO_FEATURES}}
            labels_fixed[cid] = 1
            hit = coverage[t]["strict"] or coverage[t]["loose"]
            if hit and hit["passes_english_filter"]:
                live_cid = hit["reccobeats_id"]
                if live_cid != cid:  # ReccoBeats returned another copy/version of the held-out song
                    hf = audio_features(live_cid)
                    if hf is None or any(hf[k] is None for k in AUDIO_FEATURES):
                        continue
                    raw_hit = next(c for c in order if c["reccobeats_id"] == live_cid)
                    candidates[live_cid] = {**raw_hit, **hf}
                    target_of[live_cid] = t
                live_ids.append(live_cid)
                labels_live[live_cid] = 1

        cand_rng = np.random.default_rng([SEED, split_idx, 2])
        cand_list = [{"cand_id": cid, **{k: v for k, v in c.items() if k not in ("api_rank", "call", "call_position", "artist_norm")}}
                     for cid, c in candidates.items()]
        cand_list = [cand_list[i] for i in cand_rng.permutation(len(cand_list))]
        write_json(POOL_DIR / f"{name}_candidates.json", cand_list)
        write_json(POOL_DIR / f"{name}_labels.json", {
            "fixed_pool": {"candidate_ids": sorted(labels_fixed), "relevant": sorted(k for k, v in labels_fixed.items() if v)},
            "live_pool": {"candidate_ids": sorted(live_ids), "relevant": sorted(k for k, v in labels_live.items() if v)},
            "relevant_candidate_to_apple_track": target_of,
        })
        api_rank = {c["reccobeats_id"]: c["api_rank"] for c in order}
        write_json(POOL_DIR / f"{name}_retrieval.json", {
            "split": name, "n_inputs": len(inputs), "n_targets": len(targets), "target_features_sent": target_feats,
            "calls": [{"seed_ids": c["seed_ids"], "status": c["status"], "n_returned": len(c["items"])} for c in calls],
            "n_raw_unique": len(order), "dropped": dict(dropped), "n_clean": len(clean),
            "n_without_features": no_features, "n_distractors": len(distractors),
            "api_rank": {cid: api_rank.get(cid) for cid in live_ids}, "coverage": coverage,
        })
        n_strict = sum(1 for v in coverage.values() if v["strict"])
        n_loose = sum(1 for v in coverage.values() if v["loose"])
        n_live = sum(labels_live.values())
        print(f"{name}: raw {len(order)} unique from {sum(len(c['items']) for c in calls)} returned | dropped {dict(dropped)} | "
              f"clean {len(clean)} -> {len(distractors)} distractors | targets {len(targets)}: retrieved strict {n_strict}, "
              f"loose {n_loose}, live-pool {n_live}  (live calls {stats['live_calls']})")


if __name__ == "__main__":
    main()
