"""Every setting from vibe_tuning, run on all 85 usable songs at once (no development/test split).

Each draw: 5 random songs of one vibe as seeds, every other usable song (all vibes) as
candidates, count same-vibe songs in the top 5. 500 draws per vibe; every setting sees the
same draws. Learned weights for a vibe are learned only from the other three vibes.

Because nothing is held out, the top-scoring setting here is chosen on the same songs it
is scored on: treat the ranking as a description of this playlist, not a guarantee.

Usage:  python -m experiments.vibe_all_songs
Output: experiments/vibe_all_songs/
"""

import csv
import json
import statistics as st

from app import ranker_v2

from .common import ROOT
from .vibe_tuning import (APP_AS_SHIPPED, N_SEEDS, SPLIT_SEED, TOP_K, VIBES, Scorer, cosine_configs, evaluate,
                          fetch_songs, label, learn, make_draws, ranker_configs, summarize)

DRAWS = 500
DRAW_SEED = 1264
OUT_DIR = ROOT / "experiments" / "vibe_all_songs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    songs = [s for s in fetch_songs() if s["reccobeats_id"]]

    learned = {}

    def learned_for(vibe, feats, lam):  # leave the scored vibe out
        key = (vibe, feats, lam)
        if key not in learned:
            learned[key] = learn(songs, [v for v in VIBES if v != vibe], feats, lam, SPLIT_SEED)
        return learned[key]

    scorer = Scorer(songs, learned_for)
    draws = make_draws(songs, DRAWS, DRAW_SEED)
    configs = list(ranker_configs()) + list(cosine_configs()) + [{"family": "popularity"}, {"family": "random"}]
    rows = []
    for i, cfg in enumerate(configs):
        hits, _ = evaluate(cfg, draws, scorer, DRAW_SEED)
        rows.append({"config": label(cfg), "spec": cfg, **summarize(hits)})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(configs)} settings scored", flush=True)
    rows.sort(key=lambda r: -r["all"])
    with (OUT_DIR / "all_settings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config"] + VIBES + ["all", "se"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Average score of every setting that shares one choice (e.g. all settings with popularity 0).
    ranker = [r for r in rows if r["spec"]["family"] == "ranker"]
    effects = {}
    for dim in ["profile", "weights", "year", "popularity", "features"]:
        effects[dim] = {}
        for val in sorted({r["spec"][dim] for r in ranker}, key=str):
            group = [r for r in ranker if r["spec"][dim] == val]
            effects[dim][str(val)] = {v: round(st.mean(r[v] for r in group), 3) for v in VIBES + ["all"]}

    by_label = {r["config"]: r for r in rows}
    per_vibe_best = {v: max(rows, key=lambda r: r[v]) for v in VIBES}
    n = {v: sum(s["label"] == v for s in songs) for v in VIBES}
    random_expect = {v: round(TOP_K * (n[v] - N_SEEDS) / (len(songs) - N_SEEDS), 2) for v in VIBES}
    summary = {
        "songs": len(songs), "per_vibe": n, "draws_per_vibe": DRAWS, "settings": len(configs),
        "random_expected_hits": random_expect,
        "app_as_shipped": by_label[label(APP_AS_SHIPPED)],
        "popularity_only": by_label["popularity"], "random": by_label["random"],
        "top10": rows[:10], "bottom10": rows[-10:],
        "best_per_vibe": {v: {"config": r["config"], "hits": r[v]} for v, r in per_vibe_best.items()},
        "setting_effects": effects,
        "learned_weights": {f"without {k[0]}, {k[1]}, lam {k[2]}": dict(zip(
            ranker_v2.FEATURE_NAMES, [round(float(x), 3) for x in v])) for k, v in learned.items()},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    def line(r):
        return "".join(f"{r[v]:>9.2f}" for v in VIBES) + f"{r['all']:>9.2f}±{r['se']:.2f}  {r['config']}"

    print(f"\n{len(songs)} songs {n}, {DRAWS} draws per vibe, {len(configs)} settings")
    print("random expects:", random_expect)
    print(f"\n{'':9s}" + "".join(f"{v[:8]:>9s}" for v in VIBES) + f"{'all':>9s}")
    print("TOP 10")
    for r in rows[:10]:
        print("         " + line(r))
    print("BOTTOM 10")
    for r in rows[-10:]:
        print("         " + line(r))
    print("REFERENCE")
    for name in [label(APP_AS_SHIPPED), "popularity", "random"]:
        print("         " + line(by_label[name]))
    print("\nBEST PER VIBE")
    for v, r in per_vibe_best.items():
        print(f"  {v}: {r[v]:.2f}  ({r['config']})")
    print("\nSETTING EFFECTS (average over all ranker settings with that choice)")
    for dim, vals in effects.items():
        print(f"  {dim}: " + "; ".join(f"{k} -> {e['all']:.2f}" for k, e in vals.items()))


if __name__ == "__main__":
    main()
