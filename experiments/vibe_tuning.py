"""Development/test tuning on the 100-song hand-labeled "ML project" playlist.

Closed pool: only playlist songs can be recommended. The usable songs (those ReccoBeats has
audio features for) are split 50/50 within each vibe into a development half and a test
half, once, with a fixed seed.

Each draw: pick 5 random songs of one vibe (from one half) as the seeds, rank every other
song in that same half, and count how many of the top 5 share the seeds' vibe.

1. Development: every combination of settings below is scored on the development half.
   The best version of each method family is chosen there.
2. Test: the chosen versions (plus the app exactly as shipped and two baselines) are run
   once on the test half. Those are the numbers to report.

Settings tried (the app's ranker family):
  profile         centroid of the seeds, or nearest-k seeds (k = 1, 2, 3)
  weights         the app's learned weights, equal weights, or weights learned from the
                  vibe labels (regularization 0.01 or 1.0). On the development half each
                  vibe is scored with weights learned only from the other three vibes.
  year weight     x0, x0.5, x1 (multiplies the release-year weight)
  popularity      boost strength 0, 0.1, 0.25 (app default), 0.5
  features        all, or a core set without key / mode / liveness / instrumentalness
Cosine family: k = 1, 2, 3, 5; with or without release year; all or core features.

ReccoBeats is used only for audio features and popularity, MusicBrainz only for years.

Usage:  python -m experiments.vibe_tuning
Output: experiments/vibe_tuning/
"""

import csv
import itertools
import json
import random
import re
import statistics as st

import numpy as np

from app import musicbrainz_client, ranker_v2

from . import methods
from .common import ROOT, cached_get
from .match_reccobeats import audio_features, match_one

PLAYLIST_URL = "https://music.apple.com/us/playlist/ml-project/pl.u-e98lMR9uagyRagm"
LABEL_BLOCKS = [("late night drive", 15), ("dancing on the beach", 10), ("workout", 13), ("morning groove", 25),
                ("late night drive", 10), ("dancing on the beach", 15), ("workout", 12)]
VIBES = ["late night drive", "dancing on the beach", "workout", "morning groove"]
N_SEEDS, TOP_K = 5, 5
DEV_DRAWS = TEST_DRAWS = 200
LEARN_EPISODES = 100
SPLIT_SEED, DEV_SEED, TEST_SEED = 1261, 1262, 1263
OUT_DIR = ROOT / "experiments" / "vibe_tuning"
YEAR_CACHE = OUT_DIR / "release_years.json"

FEATURES = ranker_v2.FEATURE_NAMES  # 12 groups: 9 audio, key, mode, era
CORE = ["acousticness", "danceability", "energy", "loudness", "speechiness", "tempo", "valence", "era"]
APP_W = np.array([ranker_v2.LEARNED_WEIGHTS[g] for g in FEATURES])


# ------------------------------------------------------------------ data

def fetch_songs(blocks=LABEL_BLOCKS, page_tag="apple-page-100") -> list[dict]:
    """blocks: the playlist's label layout, in order. page_tag: cache key for this version of the page."""
    page = cached_get(PLAYLIST_URL, tag=page_tag, as_text=True)
    m = re.search(r'<script[^>]*id="serialized-server-data"[^>]*>(.*?)</script>', page["body"], re.S)
    sections = json.loads(m.group(1))["data"][0]["data"]["sections"]
    items = {s.get("itemKind"): s for s in sections}["trackLockup"]["items"]
    labels = [name for name, n in blocks for _ in range(n)]
    if len(items) != len(labels):
        raise SystemExit(f"Playlist has {len(items)} songs but the labels cover {len(labels)}")

    songs = []
    for pos, (it, label) in enumerate(zip(items, labels), start=1):
        row = {"positions": str(pos), "title": it["title"],
               "artist": it.get("artistName") or ", ".join(l["title"] for l in it.get("subtitleLinks") or []),
               "artist_links": " | ".join(l["title"] for l in it.get("subtitleLinks") or []),
               "album": "", "apple_track_id": it["contentDescriptor"]["identifiers"]["storeAdamID"],
               "duration_ms": it.get("duration") or 0}
        out, extra = match_one(row)
        song = {"position": pos, "label": label, "title": row["title"], "artist": row["artist"],
                "reccobeats_id": out["reccobeats_id"], "isrc": out["isrc"], "match_status": out["status"],
                "spotify_url": out["spotify_url"] or None}
        if out["reccobeats_id"]:
            song.update(extra["features"] or audio_features(out["reccobeats_id"]))
            song["popularity"] = out["rb_popularity"] or 0
        songs.append(song)

    years = json.loads(YEAR_CACHE.read_text()) if YEAR_CACHE.exists() else {}
    missing = [s["isrc"] for s in songs if s["isrc"] and s["isrc"] not in years]
    for k in range(0, len(missing), musicbrainz_client.BATCH_SIZE):
        for isrc, r in musicbrainz_client.get_genre_and_era_batch(missing[k:k + musicbrainz_client.BATCH_SIZE]).items():
            years[isrc] = r["release_year"]
    if any(isrc not in years for isrc in missing):
        raise SystemExit("MusicBrainz lookup failed (results would have no release years). Try again in a minute.")
    YEAR_CACHE.write_text(json.dumps(years, indent=1))
    for s in songs:
        s["era"] = years.get(s["isrc"])
    return songs


def split(songs: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SPLIT_SEED)
    dev, test = [], []
    for vibe in VIBES:
        members = [s for s in songs if s["label"] == vibe]
        rng.shuffle(members)
        half = len(members) // 2
        dev += members[:half]
        test += members[half:]
    for s in dev:
        s["split"] = "dev"
    for s in test:
        s["split"] = "test"
    return dev, test


# ------------------------------------------------------------------ scoring

def _seed_X(seeds):
    """Seeds without a year take the seeds' mean year (as the app does)."""
    years = [t["era"] for t in seeds if t.get("era")]
    fill = float(np.mean(years)) if years else float(ranker_v2._CONST["mean"]["era"])
    return ranker_v2.vectorize([{**t, "era": t.get("era") or fill} for t in seeds])


def _cand_X(cands):
    return ranker_v2.vectorize(cands)  # unknown year -> 1950, as the app does


def _group_sq(X, centre):
    return ranker_v2._group_sq(X, centre)


def weight_vector(base: np.ndarray, era_mult: float, feats: str) -> np.ndarray:
    w = base.copy()
    w[FEATURES.index("era")] *= era_mult
    if feats == "core":
        w = np.array([w[i] if g in CORE else 0.0 for i, g in enumerate(FEATURES)])
    return w


def ranker_scores(seeds, cands, w, profile, beta):
    Xs, Xc = _seed_X(seeds), _cand_X(cands)
    if profile == "centroid":
        dist = np.sqrt(_group_sq(Xc, Xs.mean(0)) @ w)
    else:
        k = int(profile[-1])
        d = np.stack([np.sqrt(_group_sq(Xc, p) @ w) for p in Xs], axis=1)
        dist = np.sort(d, axis=1)[:, :k].mean(1)
    pop = np.array([float(c["popularity"]) for c in cands])
    return ranker_v2._z(-dist) + beta * ranker_v2._z(pop)


def cosine_scores(seeds, cands, k, era, feats):
    cols = [i for g in FEATURES if (feats == "all" or g in CORE) and (era or g != "era")
            for i in ranker_v2.GROUPS[g]]
    return methods.cosine(_seed_X(seeds)[:, cols], _cand_X(cands)[:, cols], k)


def learn(pool: list[dict], vibes: list[str], feats: str, lam: float, seed: int) -> np.ndarray:
    """Weights learned from 5-seed episodes of the given vibes, using only songs of those vibes."""
    rng = random.Random(seed)
    pool = [s for s in pool if s["label"] in vibes]
    groups_used = [g for g in FEATURES if feats == "all" or g in CORE]
    episodes = []
    for vibe in vibes:
        members = [s for s in pool if s["label"] == vibe]
        others = _cand_X([s for s in pool if s["label"] != vibe])
        for _ in range(LEARN_EPISODES):
            seeds = rng.sample(members, N_SEEDS)
            rest = [s for s in members if s not in seeds]
            episodes.append((_seed_X(seeds), _cand_X(rest), others))
    w_used = methods.learn_weights(episodes, [ranker_v2.GROUPS[g] for g in groups_used], lam)
    full = dict(zip(groups_used, w_used))
    return np.array([full.get(g, 0.0) for g in FEATURES])


# ------------------------------------------------------------------ configs

def ranker_configs():
    for profile, weights, era, beta, feats in itertools.product(
            ["centroid", "nearest-1", "nearest-2", "nearest-3"],
            ["app", "equal", "learned(0.01)", "learned(1.0)"],
            [0.0, 0.5, 1.0], [0.0, 0.1, 0.25, 0.5], ["all", "core"]):
        yield {"family": "ranker", "profile": profile, "weights": weights, "year": era, "popularity": beta,
               "features": feats}


def cosine_configs():
    for k, era, feats in itertools.product([1, 2, 3, 5], [False, True], ["all", "core"]):
        yield {"family": "cosine", "k": k, "year": era, "features": feats}


APP_AS_SHIPPED = {"family": "ranker", "profile": "centroid", "weights": "app", "year": 1.0, "popularity": 0.25,
                  "features": "all"}


def label(cfg) -> str:
    if cfg["family"] == "ranker":
        return (f"{cfg['profile']}, {cfg['weights']} weights, year x{cfg['year']}, "
                f"popularity {cfg['popularity']}, {cfg['features']} features")
    if cfg["family"] == "cosine":
        return f"cosine k={cfg['k']}, {'with' if cfg['year'] else 'no'} year, {cfg['features']} features"
    return cfg["family"]


class Scorer:
    """Scores one config; learned weights are looked up per (held-out vibe or 'all', feats, lam)."""

    def __init__(self, pool, learned_for_vibe):
        self.pool = pool
        self.learned_for_vibe = learned_for_vibe  # callable(vibe, feats, lam) -> weights

    def __call__(self, cfg, vibe, seeds, cands, rng):
        fam = cfg["family"]
        if fam == "popularity":
            return np.array([float(c["popularity"]) for c in cands])
        if fam == "random":
            return np.array([rng.random() for _ in cands])
        if fam == "cosine":
            return cosine_scores(seeds, cands, cfg["k"], cfg["year"], cfg["features"])
        if cfg["weights"] == "app":
            base = APP_W
        elif cfg["weights"] == "equal":
            base = np.ones(len(FEATURES))
        else:
            lam = float(cfg["weights"][len("learned("):-1])
            base = self.learned_for_vibe(vibe, cfg["features"], lam)
        w = weight_vector(base, cfg["year"], cfg["features"])
        return ranker_scores(seeds, cands, w, cfg["profile"], cfg["popularity"])


def make_draws(pool, n, seed):
    rng = random.Random(seed)
    draws = []
    for vibe in VIBES:
        members = [s for s in pool if s["label"] == vibe]
        for _ in range(n):
            seeds = rng.sample(members, N_SEEDS)
            ids = {s["reccobeats_id"] for s in seeds}
            draws.append((vibe, seeds, [s for s in pool if s["reccobeats_id"] not in ids]))
    return draws


def evaluate(cfg, draws, scorer, seed):
    rng = random.Random(seed)
    hits = {v: [] for v in VIBES}
    tops = []
    for vibe, seeds, cands in draws:
        scores = scorer(cfg, vibe, seeds, cands, rng)
        top = [cands[i] for i in np.argsort(-scores, kind="stable")[:TOP_K]]
        hits[vibe].append(sum(t["label"] == vibe for t in top))
        tops.append(top)
    return hits, tops


def summarize(hits):
    out = {v: round(st.mean(h), 3) for v, h in hits.items()}
    allh = [x for h in hits.values() for x in h]
    out["all"] = round(st.mean(allh), 3)
    out["se"] = round(st.stdev(allh) / len(allh) ** 0.5, 3)
    return out


# ------------------------------------------------------------------ main

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    songs = fetch_songs()
    usable = [s for s in songs if s["reccobeats_id"]]
    dev, test = split(usable)
    with (OUT_DIR / "songs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["position", "label", "title", "artist", "match_status", "split",
                                          "reccobeats_id", "isrc", "era", "popularity"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(songs, key=lambda s: s["position"]))

    # sanity check: the generic scorer reproduces the app's own ranker_v2.score exactly
    chk = random.Random(0).sample([s for s in dev if s["label"] == VIBES[0]], N_SEEDS)
    rest = [s for s in dev if s not in chk]
    ours = ranker_scores(chk, rest, weight_vector(APP_W, 1.0, "all"), "centroid", 0.25)
    assert np.allclose(ours, ranker_v2.score(chk, rest)[0]), "generic scorer differs from the app's ranker"

    # ---- development
    learned_cache = {}

    def dev_learned(vibe, feats, lam):  # leave the scored vibe out
        key = (vibe, feats, lam)
        if key not in learned_cache:
            learned_cache[key] = learn(dev, [v for v in VIBES if v != vibe], feats, lam, SPLIT_SEED)
        return learned_cache[key]

    dev_scorer = Scorer(dev, dev_learned)
    dev_draws = make_draws(dev, DEV_DRAWS, DEV_SEED)
    configs = list(ranker_configs()) + list(cosine_configs()) + [{"family": "popularity"}, {"family": "random"}]
    grid = []
    for i, cfg in enumerate(configs):
        hits, _ = evaluate(cfg, dev_draws, dev_scorer, DEV_SEED)
        grid.append({"config": label(cfg), "spec": cfg, **summarize(hits)})
        if (i + 1) % 100 == 0:
            print(f"  development: {i + 1}/{len(configs)} settings scored", flush=True)
    grid.sort(key=lambda r: -r["all"])
    with (OUT_DIR / "dev_grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config"] + VIBES + ["all", "se"], extrasaction="ignore")
        w.writeheader()
        w.writerows(grid)

    def best(pred):
        return next(r for r in grid if pred(r["spec"]))

    chosen = {
        "App as shipped": APP_AS_SHIPPED,
        "Best overall (dev)": grid[0]["spec"],
        "Best app ranker, app's own weights": best(lambda c: c["family"] == "ranker" and c["weights"] == "app")["spec"],
        "Best with equal weights": best(lambda c: c["family"] == "ranker" and c["weights"] == "equal")["spec"],
        "Best with learned weights": best(lambda c: c["family"] == "ranker" and c["weights"].startswith("learned"))["spec"],
        "Best cosine": best(lambda c: c["family"] == "cosine")["spec"],
        "Worst setting (dev)": grid[-1]["spec"] if grid[-1]["spec"]["family"] not in ("random", "popularity")
        else next(r for r in reversed(grid) if r["spec"]["family"] in ("ranker", "cosine"))["spec"],
        "Popularity only": {"family": "popularity"},
        "Random": {"family": "random"},
    }

    # ---- test (run once)
    learned_all = {}

    def test_learned(vibe, feats, lam):  # learned on the whole development half
        key = (feats, lam)
        if key not in learned_all:
            learned_all[key] = learn(dev, VIBES, feats, lam, SPLIT_SEED)
        return learned_all[key]

    test_scorer = Scorer(test, test_learned)
    test_draws = make_draws(test, TEST_DRAWS, TEST_SEED)
    dev_by_label = {r["config"]: r for r in grid}
    results, draw_rows = [], []
    for name, cfg in chosen.items():
        hits, tops = evaluate(cfg, test_draws, test_scorer, TEST_SEED)
        dev_row = dev_by_label.get(label(cfg), {})
        results.append({"method": name, "config": label(cfg), "dev_all": dev_row.get("all"), **summarize(hits)})
        for (vibe, seeds, _), top in zip(test_draws, tops):
            draw_rows.append({"method": name, "vibe": vibe, "hits": sum(t["label"] == vibe for t in top),
                              "seeds": " | ".join(s["title"] for s in seeds),
                              "top5": " | ".join(f"{t['title']} [{t['label']}]" for t in top)})

    n_test_cands = {v: sum(s["label"] == v for s in test) for v in VIBES}
    random_expect = {v: round(TOP_K * (n - N_SEEDS) / (len(test) - N_SEEDS), 2) for v, n in n_test_cands.items()}
    with (OUT_DIR / "test_draws.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(draw_rows[0]))
        w.writeheader()
        w.writerows(draw_rows)
    weights_report = {f"{feats}, lam {lam}": dict(zip(FEATURES, [round(float(x), 3) for x in wv]))
                      for (feats, lam), wv in learned_all.items()}
    (OUT_DIR / "summary.json").write_text(json.dumps({
        "songs": {"usable": len(usable), "dev": len(dev), "test": len(test),
                  "dev_per_vibe": {v: sum(s["label"] == v for s in dev) for v in VIBES},
                  "test_per_vibe": n_test_cands},
        "draws_per_vibe": {"dev": DEV_DRAWS, "test": TEST_DRAWS}, "seeds": N_SEEDS, "top_k": TOP_K,
        "settings_tried": len(configs), "random_expected_hits_test": random_expect,
        "test_results": results, "chosen_configs": {k: label(v) for k, v in chosen.items()},
        "learned_weights_from_dev": weights_report,
        "dev_top10": grid[:10], "dev_bottom10": grid[-10:]}, indent=1, ensure_ascii=False))

    print(f"\n{len(usable)} usable songs: {len(dev)} development, {len(test)} test; {len(configs)} settings tried")
    print("Test songs per vibe:", n_test_cands, "| random expects:", random_expect)
    print("\nDEV top 5:")
    for r in grid[:5]:
        print(f"  {r['all']:.2f}  {r['config']}")
    print("DEV bottom 5:")
    for r in grid[-5:]:
        print(f"  {r['all']:.2f}  {r['config']}")
    print(f"\nTEST (mean same-vibe hits in top 5, {TEST_DRAWS} draws per vibe)")
    print(f"{'method':38s}" + "".join(f"{v[:12]:>14s}" for v in VIBES) + f"{'all':>14s}{'dev all':>10s}")
    for r in results:
        print(f"{r['method']:38s}" + "".join(f"{r[v]:>14.2f}" for v in VIBES)
              + f"{r['all']:>9.2f}±{r['se']:.2f}{(r['dev_all'] or float('nan')):>10.2f}")
        print(f"{'':38s}  {r['config']}")


if __name__ == "__main__":
    main()
