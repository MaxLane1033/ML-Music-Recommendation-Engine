"""Step 5: run every ranking method on the cached pools and write machine-readable results.

Two fixed-pool experiments (same code path, same preprocessing):
  A1 realistic: 300 ReccoBeats candidates (retrieved from the split's inputs) + held-out
     songs injected. Pre-specified.
  A2 hard:      300 popular catalogue tracks by the input songs' artists + held-out songs
     injected. Added after a dry run showed A1 is near-saturated (see build_hard_pools.py).
For each experiment separately:
  1. DEV selection. Every setting in the grids below runs on the 5 dev-fold pools; per
     method family and feature set the setting with the best mean dev average precision is
     selected. Learned weights use nested CV (learned on 4 folds, scored on the 5th) to
     pick the regularization strength, then are re-learned on all 5 dev folds.
  2. TEST. Each selected setting runs once on the untouched test split (inputs = all dev
     songs). 95% bootstrap intervals resample held-out songs and distractors.
Then: LIVE / end-to-end (live pools, ReccoBeats' own order as a baseline), retrieval
coverage, GMM stability across seeds, data-quality checks, and the actual top-10
recommendations on the test split's live pool (settings selected on A2).

Metrics (per pool; K in {5, 10}):
  Precision@K = held-out playlist songs in the top K / K
  Recall@K    = held-out playlist songs in the top K / all held-out songs of that split
                (live pools: the denominator still counts songs ReccoBeats never returned)
  AP          = average precision over the full ranking (used for selection: less noisy
                than a top-10 count)
  runtime     = wall time to fit any playlist-specific model on the inputs and score every
                candidate (excludes API calls / data loading)
Ties in scores are broken by a fixed seeded random order that does not depend on labels.

Usage:  python -m experiments.run_experiments
"""

from __future__ import annotations

import csv
import os
import time
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from . import methods as M
from .build_pools import POOL_DIR, SPLITS_PATH, load_playlist
from .common import DATA_DIR, RESULTS_DIR, SEED, read_json, write_json
from .features import FEATURE_SETS, Preprocessor, group_names, groups
from .match_reccobeats import AUDIO_FEATURES

EXPERIMENTS = {"A1": "realistic distractors (ReccoBeats candidates)",
               "A2": "hard distractors (popular tracks by the input songs' artists)",
               "A1y": "A1 restricted to tracks with a known release year",
               "A2y": "A2 restricted to tracks with a known release year"}
# Why A1y/A2y: every playlist song has a MusicBrainz release year (and 82% have genre
# tags) but only ~59% of A1 distractors do (22% tags). On the full pools, "has a known
# year" is itself a giveaway: methods that impute a constant year can learn "imputed =
# distractor", and the app, which skips the era term when it's missing, hands every
# year-less distractor a free pass. Restricting to tracks with a known year removes the
# missing-data confound (it uses candidate data only, never labels); conclusions about
# whether release year helps come from these pools.
KS = (5, 10)
KNN_GRID = [1, 2, 3, 5, 8, 13]
COS_GRID = [1, 2, 3, 5, 8, 13]
KMEANS_GRID = [1, 2, 3, 4]
MIN_INPUTS_PER_CLUSTER = 20
GMM_GRID = [(n, cov, reg) for n in (1, 2, 3) for cov in ("diag", "tied") for reg in (0.01, 0.1)]
LAMBDA_GRID = [0.01, 0.1, 1.0]
N_RANDOM = 1000
N_BOOT = 1000
GMM_STABILITY_SEEDS = 5
TOP_RECS_FROM = "A2"


# ------------------------------------------------------------------ metrics

def metrics(scores: np.ndarray, rel: np.ndarray, tiebreak: np.ndarray, n_total_rel: int | None = None) -> dict:
    order = np.lexsort((tiebreak, -scores))
    r = rel[order].astype(float)
    n_rel = int(rel.sum()) if n_total_rel is None else n_total_rel
    out = {}
    for k in KS:
        hits = r[:k].sum()
        out[f"recall@{k}"] = hits / n_rel if n_rel else float("nan")
        out[f"precision@{k}"] = hits / k
    if r.sum():
        prec = np.cumsum(r) / np.arange(1, len(r) + 1)
        out["ap"] = float((prec * r).sum() / n_rel)
        out["mean_pct_rank"] = float((np.where(r)[0] / max(len(r) - 1, 1)).mean())
    else:
        out["ap"], out["mean_pct_rank"] = 0.0, float("nan")
    return out


def random_baseline(rel: np.ndarray, seed_parts, n_total_rel=None) -> dict:
    rng = np.random.default_rng(seed_parts)
    acc = defaultdict(list)
    for _ in range(N_RANDOM):
        s = rng.random(len(rel))
        for k, v in metrics(s, rel, np.zeros(len(rel)), n_total_rel).items():
            acc[k].append(v)
    return {k: (float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")) for k, v in acc.items()}


# ------------------------------------------------------------------ data

def load_everything():
    apple, matches, feats = load_playlist()
    mb_path = DATA_DIR / "musicbrainz_era_genre.json"
    if mb_path.exists():
        mb = read_json(mb_path)
    elif os.environ.get("DRY_RUN_WITHOUT_MUSICBRAINZ"):
        print("WARNING: dry run without MusicBrainz data -- era/genre missing everywhere; do not report these numbers")
        mb = {}
    else:
        raise SystemExit("Run `python -m experiments.enrich_musicbrainz` first.")

    def enrich(t):
        e = mb.get(t.get("isrc") or "", {})
        return {**t, "era": e.get("release_year"), "genre_tags": e.get("genre_tags") or {}}

    playlist = {aid: enrich(f) for aid, f in feats.items()}
    splits = read_json(SPLITS_PATH)
    episodes = {}
    for idx, (name, sp) in enumerate(splits["splits"].items()):
        retr = read_json(POOL_DIR / f"{name}_retrieval.json")
        sources = {"A1": (f"{name}_candidates.json", f"{name}_labels.json", "fixed_pool"),
                   "live": (f"{name}_candidates.json", f"{name}_labels.json", "live_pool"),
                   "A2": (f"{name}_hard_candidates.json", f"{name}_hard_labels.json", "fixed_pool")}
        pools, labels = {}, {}
        for key, (cfile, lfile, kind) in sources.items():
            cands = [enrich(c) for c in read_json(POOL_DIR / cfile)]
            lab = read_json(POOL_DIR / lfile)
            labels[key] = lab
            keep, rel = set(lab[kind]["candidate_ids"]), set(lab[kind]["relevant"])
            pool = [c for c in cands if c["cand_id"] in keep]  # candidate-file order (shuffled)
            pools[key] = (pool, np.array([c["cand_id"] in rel for c in pool]),
                          np.random.default_rng([SEED, idx, 3, len(key)]).random(len(pool)))
        for key in ("A1", "A2"):
            pool, rel, tb = pools[key]
            keep = np.array([c.get("era") is not None for c in pool])
            pools[key + "y"] = ([c for c, k in zip(pool, keep) if k], rel[keep], tb[keep])
        episodes[name] = {"idx": idx, "inputs": [playlist[a] for a in sp["inputs"]], "targets": sp["targets"],
                          "pools": pools, "retrieval": retr, "labels": labels}
    return apple, matches, playlist, splits, episodes, mb


# ------------------------------------------------------------------ methods

def label(spec: dict) -> str:
    fam = spec["family"]
    fs = f"[{spec['feature_set']}]" if "feature_set" in spec else ""
    params = {k: v for k, v in spec.items() if k not in ("family", "feature_set", "weights", "api_rank")}
    p = ",".join(f"{k}={v}" for k, v in params.items())
    return f"{fam}({p}){fs}" if p else f"{fam}{fs}"


def run(spec: dict, inputs: list[dict], cands: list[dict], preps: dict, seed: int = SEED):
    fam, info = spec["family"], {}
    t0 = time.perf_counter()
    if fam == "current_app_scoring":
        s = M.current_app_scoring(inputs, cands, spec["era"], spec["genre"])
    elif fam == "current_app_pipeline":
        s = M.current_app_pipeline(inputs, cands)
    elif fam == "popularity":
        s = M.popularity(cands)
    elif fam == "api_order":
        s = -np.array([spec["api_rank"].get(c["cand_id"]) or 10**6 for c in cands], dtype=float)
    else:
        prep = preps[spec["feature_set"]]
        Xin, Xc = prep.transform(inputs), prep.transform(cands)
        if fam == "centroid":
            s = M.centroid(Xin, Xc)
        elif fam == "knn":
            s = M.knn(Xin, Xc, spec["k"])
        elif fam == "cosine":
            s = M.cosine(Xin, Xc, spec["k"])
        elif fam == "kmeans":
            s = M.kmeans(Xin, Xc, spec["n_clusters"], seed)
        elif fam == "gmm":
            s, info = M.gmm(Xin, Xc, spec["n_components"], spec["cov"], spec["reg"], seed)
        elif fam == "learned_weights":
            s = M.weighted_centroid(Xin, Xc, np.array(spec["weights"]), groups(spec["feature_set"]))
        else:
            raise ValueError(fam)
    return s, (time.perf_counter() - t0) * 1000, info


def grid(n_inputs: int) -> list[dict]:
    specs = [{"family": "current_app_scoring", "era": True, "genre": True},
             {"family": "current_app_scoring", "era": True, "genre": False},
             {"family": "current_app_scoring", "era": False, "genre": False},
             {"family": "current_app_pipeline"},
             {"family": "popularity"}]
    for fs in FEATURE_SETS:
        specs.append({"family": "centroid", "feature_set": fs})
        specs += [{"family": "knn", "feature_set": fs, "k": k} for k in KNN_GRID]
        specs += [{"family": "cosine", "feature_set": fs, "k": k} for k in COS_GRID]
        specs += [{"family": "kmeans", "feature_set": fs, "n_clusters": n} for n in KMEANS_GRID
                  if n * MIN_INPUTS_PER_CLUSTER <= n_inputs]
        specs += [{"family": "gmm", "feature_set": fs, "n_components": n, "cov": c, "reg": r} for n, c, r in GMM_GRID
                  if n * MIN_INPUTS_PER_CLUSTER <= n_inputs]
    return specs


def episode_matrices(ep, prep, exp):
    pool, rel, _ = ep["pools"][exp]
    Xc = prep.transform(pool)
    return prep.transform(ep["inputs"]), Xc[rel], Xc[~rel]


def summarize_rows(rows, keys=("recall@5", "recall@10", "precision@5", "precision@10", "ap", "mean_pct_rank", "runtime_ms")):
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    out = []
    for m, rs in by.items():
        d = {"method": m, "family": rs[0]["family"], "feature_set": rs[0].get("feature_set", "app"), "n_splits": len(rs)}
        for k in keys:
            vals = np.array([r.get(k, np.nan) for r in rs], dtype=float)
            d[f"{k}_mean"] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
            d[f"{k}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 and not np.all(np.isnan(vals)) else 0.0
        out.append(d)
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ one fixed-pool experiment

def run_fixed_pool_experiment(exp: str, episodes: dict, preps: dict) -> dict:
    dev_names = [n for n in episodes if n.startswith("dev_")]
    test = episodes["test"]
    min_inputs = min(len(episodes[n]["inputs"]) for n in dev_names)
    specs = grid(min_inputs)

    dev_rows = []
    for spec in specs:
        for n in dev_names:
            ep = episodes[n]
            pool, rel, tb = ep["pools"][exp]
            s, ms, info = run(spec, ep["inputs"], pool, preps)
            dev_rows.append({"method": label(spec), "family": spec["family"], "feature_set": spec.get("feature_set", "app"),
                             "split": n, **metrics(s, rel, tb), "runtime_ms": ms,
                             **({"gmm_converged": info["converged"]} if info else {})})
    learned = {}
    for fs in FEATURE_SETS:
        mats = {n: episode_matrices(episodes[n], preps[fs], exp) for n in dev_names}
        G = groups(fs)
        lam_scores = {}
        for lam in LAMBDA_GRID:
            aps = []
            for n in dev_names:
                t0 = time.perf_counter()
                w = M.learn_weights([mats[o] for o in dev_names if o != n], G, lam)
                learn_ms = (time.perf_counter() - t0) * 1000
                spec = {"family": "learned_weights", "feature_set": fs, "lam": lam, "weights": list(w)}
                ep = episodes[n]
                pool, rel, tb = ep["pools"][exp]
                s, ms, _ = run(spec, ep["inputs"], pool, preps)
                m = metrics(s, rel, tb)
                aps.append(m["ap"])
                dev_rows.append({"method": label(spec), "family": "learned_weights", "feature_set": fs, "split": n,
                                 **m, "runtime_ms": ms, "learning_ms": learn_ms})
            lam_scores[lam] = float(np.mean(aps))
        best_lam = max(lam_scores, key=lam_scores.get)
        w_final = M.learn_weights(list(mats.values()), G, best_lam)
        learned[fs] = {"lambda_dev_ap": lam_scores, "chosen_lambda": best_lam,
                       "weights": dict(zip(group_names(fs), map(float, w_final)))}

    dev_summary = summarize_rows(dev_rows)
    rand_dev = [{"split": n, **random_baseline(episodes[n]["pools"][exp][1], [SEED, episodes[n]["idx"], 4])}
                for n in dev_names]

    best: dict[tuple, dict] = {}
    for row in dev_summary:
        key = (row["method"], row["feature_set"]) if row["family"] in ("current_app_scoring",) else (row["family"], row["feature_set"])
        if key not in best or row["ap_mean"] > best[key]["ap_mean"]:
            best[key] = row
    spec_by_label = {label(s): s for s in specs}
    selected = []
    for (_, fs), row in best.items():
        if row["family"] == "learned_weights":
            spec = {"family": "learned_weights", "feature_set": fs, "lam": learned[fs]["chosen_lambda"],
                    "weights": [learned[fs]["weights"][g] for g in group_names(fs)]}
        else:
            spec = spec_by_label[row["method"]]
        selected.append({"spec": spec, "label": label(spec), "dev": row})

    # ---- untouched test split: one run per selected setting
    pool, rel, tb = test["pools"][exp]
    rng = np.random.default_rng([SEED, 99, len(exp)])
    pos, neg = np.where(rel)[0], np.where(~rel)[0]
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(N_BOOT)]
    test_rows = []
    for sel in selected:
        s, ms, info = run(sel["spec"], test["inputs"], pool, preps)
        m = metrics(s, rel, tb)
        bs = defaultdict(list)
        for b in boots:
            for k, v in metrics(s[b], rel[b], tb[b]).items():
                bs[k].append(v)
        ci = {f"{k}_ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bs.items()}
        test_rows.append({"method": sel["label"], "family": sel["spec"]["family"],
                          "feature_set": sel["spec"].get("feature_set", "app"), **m, "runtime_ms": ms, **ci,
                          **({"gmm_converged": info["converged"]} if info else {})})
    test_rows.append({"method": "random", "family": "random", "feature_set": "-",
                      **random_baseline(rel, [SEED, test["idx"], 4]), "runtime_ms": 0.0})

    # ---- GMM stability across seeds (selected GMM settings, every split of this experiment)
    gmm_stab = {}
    for sel in selected:
        if sel["spec"]["family"] != "gmm":
            continue
        per_split = {}
        for n, ep in episodes.items():
            pool, rel, tb = ep["pools"][exp]
            runs = [run(sel["spec"], ep["inputs"], pool, preps, seed=SEED + i) for i in range(GMM_STABILITY_SEEDS)]
            corr = [spearmanr(runs[i][0], runs[j][0]).statistic for i in range(len(runs)) for j in range(i + 1, len(runs))]
            per_split[n] = {"mean_pairwise_spearman": float(np.mean(corr)), "min_pairwise_spearman": float(np.min(corr)),
                            "all_converged": all(r[2]["converged"] for r in runs),
                            "precision@10_across_seeds": [metrics(r[0], rel, tb)["precision@10"] for r in runs]}
        gmm_stab[sel["label"]] = per_split

    write_csv(RESULTS_DIR / f"dev_grid_{exp}.csv", dev_rows)
    write_csv(RESULTS_DIR / f"dev_summary_{exp}.csv", dev_summary)
    write_csv(RESULTS_DIR / f"test_{exp}.csv", test_rows)
    return {"description": EXPERIMENTS[exp], "dev_summary": dev_summary, "random_dev": rand_dev, "selected": selected,
            "learned_weights": learned, "test": test_rows, "gmm_stability": gmm_stab}


# ------------------------------------------------------------------ main

def main() -> None:
    apple, matches, playlist, splits, episodes, mb = load_everything()
    dev_names = [n for n in episodes if n.startswith("dev_")]
    test = episodes["test"]

    # Learned preprocessing: fit once on the development A1 distractors (a sample of
    # ReccoBeats' catalogue with no playlist songs), reused for every experiment and split.
    background, seen = [], set()
    for n in dev_names:
        pool, rel, _ = episodes[n]["pools"]["A1"]
        for c, is_rel in zip(pool, rel):
            if not is_rel and c["cand_id"] not in seen:
                seen.add(c["cand_id"])
                background.append(c)
    preps = {fs: Preprocessor.fit(background, fs) for fs in FEATURE_SETS}
    print(f"Scaler fit on {len(background)} unique dev distractors")

    results = {exp: run_fixed_pool_experiment(exp, episodes, preps) for exp in EXPERIMENTS}

    # ---- live pools (retrieval x ranking) + coverage, with settings selected on TOP_RECS_FROM
    selected_specs = [s["spec"] for s in results[TOP_RECS_FROM]["selected"]]
    live_rows, coverage_rows = [], []
    for n, ep in episodes.items():
        lpool, lrel, ltb = ep["pools"]["live"]
        n_targets = len(ep["targets"])
        cov = ep["retrieval"]["coverage"]
        n_strict = sum(1 for v in cov.values() if v["strict"])
        n_loose = sum(1 for v in cov.values() if v["loose"])
        coverage_rows.append({"split": n, "n_targets": n_targets, "n_inputs": len(ep["inputs"]),
                              "calls": len(ep["retrieval"]["calls"]),
                              "tracks_returned": sum(c["n_returned"] for c in ep["retrieval"]["calls"]),
                              "raw_unique_retrieved": ep["retrieval"]["n_raw_unique"],
                              "dropped_non_english": ep["retrieval"]["dropped"].get("non_english", 0),
                              "targets_retrieved_strict": n_strict, "targets_retrieved_any_version": n_loose,
                              "targets_retrieved_and_pass_english_filter": int(lrel.sum()),
                              "coverage_strict": n_strict / n_targets, "coverage_any_version": n_loose / n_targets})
        for spec in selected_specs + [{"family": "api_order", "api_rank": ep["retrieval"]["api_rank"]}]:
            s, ms, _ = run(spec, ep["inputs"], lpool, preps)
            live_rows.append({"split": n, "method": label(spec), "family": spec["family"],
                              **metrics(s, lrel, ltb, n_total_rel=n_targets), "runtime_ms": ms})
        live_rows.append({"split": n, "method": "random", "family": "random",
                          **random_baseline(lrel, [SEED, ep["idx"], 5], n_total_rel=n_targets)})
    write_csv(RESULTS_DIR / "live_pool_results.csv", live_rows)
    write_csv(RESULTS_DIR / "retrieval_coverage.csv", coverage_rows)

    # ---- actual top-10 recommendations on the test split's live pool
    lpool, lrel, ltb = test["pools"]["live"]
    target_of = test["labels"]["live"]["relevant_candidate_to_apple_track"]
    top_rows = []
    for spec in selected_specs + [{"family": "api_order", "api_rank": test["retrieval"]["api_rank"]}]:
        s, _, _ = run(spec, test["inputs"], lpool, preps)
        order = np.lexsort((ltb, -s))
        for rank, i in enumerate(order[:10], 1):
            c = lpool[i]
            top_rows.append({"method": label(spec), "rank": rank, "title": c["title"], "artist": c["artist"],
                             "spotify_url": c.get("spotify_url"), "popularity": c.get("popularity"),
                             "release_year": c.get("era"), "reccobeats_id": c["cand_id"],
                             "is_held_out_playlist_song": bool(lrel[i]), "playlist_song": target_of.get(c["cand_id"], "")})
    write_csv(RESULTS_DIR / "top_recommendations_test.csv", top_rows)

    # ---- data quality
    def quality(tracks):
        tracks = list(tracks)
        q = {"n": len(tracks),
             "missing_audio_values": {f: sum(t.get(f) is None for t in tracks) for f in AUDIO_FEATURES},
             "key_undetected(-1)": sum(t.get("key") == -1 for t in tracks),
             "missing_release_year": sum(not t.get("era") for t in tracks),
             "missing_genre_tags": sum(not t.get("genre_tags") for t in tracks),
             "loudness_below_-60dB": sum(t["loudness"] < -60 for t in tracks),
             "tempo_above_250_or_zero": sum(t["tempo"] > 250 or t["tempo"] <= 0 for t in tracks),
             "unit_features_outside_0_1": sum(any(not (0 <= t[f] <= 1) for f in ("acousticness", "danceability", "energy",
                                              "instrumentalness", "liveness", "speechiness", "valence")) for t in tracks),
             "duplicate_isrcs": len(tracks) - len({t.get("isrc") or t.get("reccobeats_id") for t in tracks}),
             "popularity_quartiles": [float(x) for x in np.percentile([t.get("popularity", 0) for t in tracks], [10, 25, 50, 75, 90])],
             "tempo_quartiles": [float(x) for x in np.percentile([t["tempo"] for t in tracks], [10, 25, 50, 75, 90])]}
        years = [t["era"] for t in tracks if t.get("era")]
        if years:
            q["release_year_quartiles"] = [float(x) for x in np.percentile(years, [0, 25, 50, 75, 100])]
        return q

    def distractors(key):
        out = {}
        for ep in episodes.values():
            pool, rel, _ = ep["pools"][key]
            for c, r in zip(pool, rel):
                if not r:
                    out[c["cand_id"]] = c
        return out.values()
    pl_ids = {t["reccobeats_id"] for t in playlist.values()}
    pl_isrcs = {t["isrc"] for t in playlist.values() if t.get("isrc")}
    data_quality = {
        "playlist_dataset": quality(playlist.values()),
        "A1_distractors_all_splits": quality(distractors("A1")),
        "A2_distractors_all_splits": quality(distractors("A2")),
        "distractors_sharing_isrc_or_id_with_playlist": sum(
            1 for key in ("A1", "A2") for c in distractors(key) if c["cand_id"] in pl_ids or c.get("isrc") in pl_isrcs),
        "scalers": {fs: p.describe() for fs, p in preps.items()}, "n_scaler_background": len(background),
        "hard_pool_construction": {n: ep["labels"]["A2"]["construction"] for n, ep in episodes.items()},
    }

    write_json(RESULTS_DIR / "selected_configs.json",
               {exp: {"selection_metric": "mean dev average precision", "selected": r["selected"],
                      "learned_weights": r["learned_weights"]} for exp, r in results.items()})
    write_json(RESULTS_DIR / "summary.json", {
        "seed": SEED,
        "splits": {n: {"n_inputs": len(ep["inputs"]), "n_targets": len(ep["targets"]),
                       **{f"{k}_pool_size": len(ep["pools"][k][0]) for k in ("A1", "A2", "A1y", "A2y", "live")},
                       **{f"{k}_targets": int(ep["pools"][k][1].sum()) for k in ("A1", "A2", "A1y", "A2y")}}
                   for n, ep in episodes.items()},
        "experiments": results, "live_pool": live_rows, "coverage": coverage_rows, "data_quality": data_quality,
        "top_recommendations_settings_from": TOP_RECS_FROM,
    })
    for exp, r in results.items():
        print(f"\n=== {exp}: {r['description']} ===")
        for sel in sorted(r["selected"], key=lambda s: -s["dev"]["ap_mean"]):
            print(f"  dev  {sel['label']:52s} AP {sel['dev']['ap_mean']:.3f}  P@10 {sel['dev']['precision@10_mean']:.3f}")
        for t in sorted(r["test"], key=lambda t: -t["ap"]):
            print(f"  TEST {t['method']:52s} AP {t['ap']:.3f}  P@5 {t['precision@5']:.2f}  P@10 {t['precision@10']:.2f}  R@10 {t['recall@10']:.3f}")


if __name__ == "__main__":
    main()
