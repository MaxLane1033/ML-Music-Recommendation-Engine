"""Exploration (not part of the initial comparison): retrieval with ONE seed per call and
no target features, cycling through every input song of dev_fold0, then ranking that
large live pool with our own methods.

Only dev_fold0 is used (inputs as seeds; its held-out songs as labels). Test songs are
never looked at.

Usage:  python -m experiments.exploration.single_seed_pool
"""

import numpy as np

from app import language_filter

from .. import methods as M
from ..build_pools import POOL_DIR, PlaylistIndex, load_playlist, summarize
from ..common import EXP_DIR, RECCOBEATS_BASE, SEED, cached_get, read_json, split_title, write_json
from ..features import Preprocessor
from ..match_reccobeats import AUDIO_FEATURES, audio_features, plausible
from ..run_experiments import metrics

OUT = EXP_DIR / "exploration" / "single_seed_pool_fold0.json"


def main() -> None:
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    sp = read_json(EXP_DIR / "splits.json")["splits"]["dev_fold0"]
    inputs, targets = sp["inputs"], set(sp["targets"])

    raw = {}
    for a in inputs:
        r = cached_get(RECCOBEATS_BASE + "/track/recommendation", [("size", 100), ("seeds", feats[a]["reccobeats_id"])],
                       tag="probe:single-seed-all")
        for t in (r["body"].get("content", []) if r["status"] == 200 else []):
            raw.setdefault(t["id"], summarize(t))

    # App-style cleaning: drop anything equivalent to an INPUT song, non-English, duplicate recordings.
    pool, label, seen_rec = [], [], set()
    for c in raw.values():
        eq = index.loose(c)
        if eq - targets:          # same song as an input (or another non-target playlist song): app would drop it
            if not (eq & targets):
                continue
        if not language_filter.is_english(c["title"], c["artist"]):
            continue
        rec = c["isrc"] or (split_title(c["title"])[0], c["artist_norm"][0] if c["artist_norm"] else "")
        if rec in seen_rec:
            continue
        seen_rec.add(rec)
        pool.append(c)
        label.append(bool(eq & targets))

    # Sequential on purpose: 4 parallel threads tripped ReccoBeats' (undocumented) rate limit.
    fs = []
    for i, c in enumerate(pool, 1):
        fs.append(audio_features(c["reccobeats_id"]))
        if i % 500 == 0:
            print(f"  features {i}/{len(pool)}", flush=True)
    keep = [i for i, f in enumerate(fs) if f and all(f[k] is not None for k in AUDIO_FEATURES) and plausible(f)]
    pool = [{**pool[i], **fs[i], "cand_id": pool[i]["reccobeats_id"]} for i in keep]
    rel = np.array([label[i] for i in keep])
    print(f"pool: {len(pool)} English candidates with features; held-out songs present: {int(rel.sum())} of {len(targets)}")

    # Same preprocessing as the main experiments: scaler fit on the dev A1 distractors.
    background, seen = [], set()
    for n in [f"dev_fold{k}" for k in range(5)]:
        lab = set(read_json(POOL_DIR / f"{n}_labels.json")["fixed_pool"]["relevant"])
        for c in read_json(POOL_DIR / f"{n}_candidates.json"):
            if c["cand_id"] not in lab and c["cand_id"] not in seen:
                seen.add(c["cand_id"])
                background.append(c)
    prep = Preprocessor.fit(background, "audio")
    in_tracks = [feats[a] for a in inputs]
    Xin, Xc = prep.transform(in_tracks), prep.transform(pool)
    tb = np.random.default_rng([SEED, 600]).random(len(pool))

    rankers = {
        "popularity": M.popularity(pool),
        "current app scoring (audio only)": M.current_app_scoring(in_tracks, pool, era=False, genre=False),
        "centroid [audio]": M.centroid(Xin, Xc),
        **{f"knn k={k} [audio]": M.knn(Xin, Xc, k) for k in (1, 3, 5, 13)},
        **{f"cosine k={k} [audio]": M.cosine(Xin, Xc, k) for k in (5, 13)},
    }
    out = {}
    for name, s in rankers.items():
        order = np.lexsort((tb, -s))
        ranks = sorted(int(np.where(order == i)[0][0]) + 1 for i in np.where(rel)[0])
        m = metrics(s, rel, tb, n_total_rel=len(targets))
        hits50 = sum(r <= 50 for r in ranks)
        out[name] = {**m, "held_out_ranks": ranks, "hits_in_top50": hits50}
        print(f"  {name:34s} P@10 {m['precision@10']:.2f}  R@10 {m['recall@10']:.3f}  top-50 hits {hits50}  "
              f"ranks of held-out songs (of {len(pool)}): {ranks}")
    write_json(OUT, {"pool_size": len(pool), "held_out_in_pool": int(rel.sum()), "n_targets": len(targets),
                     "results": out})


if __name__ == "__main__":
    main()
