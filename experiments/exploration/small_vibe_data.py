"""Phase-2 data for realistic-size vibe simulations (dev songs only; test songs untouched).

For every development song: one ReccoBeats recommendation call with that song as the
only seed and NO target features (the retrieval design found in probe_retrieval.py),
size 100. Any small "vibe" of dev songs can then be simulated offline: its candidate
pool is the union of its seeds' cached responses -- exactly what the app would get by
calling once per seed.

Then, for every candidate the adopted English filter (v7) accepts: audio features
(ReccoBeats, sequential) and release year / tags (MusicBrainz batched search).

Writes experiments/exploration/small_vibe_candidates.json:
  {seed reccobeats_id: [candidate summary + api_rank, ...]}, plus features/years by id.

Usage:  python -m experiments.exploration.small_vibe_data
"""

from ..build_pools import load_playlist, summarize
from ..common import EXP_DIR, RECCOBEATS_BASE, cached_get, read_json, stats, write_json
from ..match_reccobeats import AUDIO_FEATURES, audio_features, plausible
from .enrich_exploration import BATCH, batch_lookup
from .lang_filter_v5 import is_english_v6 as is_english_v7

OUT = EXP_DIR / "exploration" / "small_vibe_candidates.json"


def main() -> None:
    apple, matches, feats = load_playlist()
    dev = read_json(EXP_DIR / "splits.json")["dev"]
    responses = {}
    for i, a in enumerate(dev, 1):
        rid = feats[a]["reccobeats_id"]
        r = cached_get(RECCOBEATS_BASE + "/track/recommendation", [("size", 100), ("seeds", rid)],
                       tag="probe:single-seed-all")
        content = r["body"].get("content", []) if r["status"] == 200 and isinstance(r["body"], dict) else []
        responses[rid] = [{**summarize(t), "api_rank": k + 1} for k, t in enumerate(content)]
    print(f"{len(dev)} dev seeds -> {sum(len(v) for v in responses.values())} results "
          f"(live calls {stats['live_calls']})", flush=True)

    uniq = {c["reccobeats_id"]: c for lst in responses.values() for c in lst}
    english = {cid: bool(is_english_v7(c["title"], c["artist"])) for cid, c in uniq.items()}
    todo = [cid for cid, ok in english.items() if ok]
    print(f"{len(uniq)} unique candidates, {len(todo)} pass the v7 English filter; fetching audio features", flush=True)
    features = {}
    for i, cid in enumerate(todo, 1):
        f = audio_features(cid)
        if f and all(f[k] is not None for k in AUDIO_FEATURES) and plausible(f):
            features[cid] = f
        if i % 500 == 0:
            print(f"  features {i}/{len(todo)} (live {stats['live_calls']})", flush=True)

    isrcs = sorted({uniq[c]["isrc"] for c in features if uniq[c].get("isrc")})
    mb_path = EXP_DIR / "exploration" / "musicbrainz_exploration.json"
    mb = read_json(mb_path) if mb_path.exists() else {}
    missing = [i for i in isrcs if i not in mb]
    print(f"MusicBrainz: {len(missing)} of {len(isrcs)} ISRCs still to look up", flush=True)
    for k in range(0, len(missing), BATCH):
        mb.update(batch_lookup(missing[k:k + BATCH]))
    write_json(mb_path, mb)

    write_json(OUT, {"responses": responses, "english": english, "features": features,
                     "years": {c: (mb.get(uniq[c].get("isrc") or "", {}) or {}).get("release_year") for c in features},
                     "tags": {c: (mb.get(uniq[c].get("isrc") or "", {}) or {}).get("genre_tags") or {} for c in features}})
    print(f"done: {len(features)} candidates with features; "
          f"{sum(1 for c in features if (mb.get(uniq[c].get('isrc') or '', {}) or {}).get('release_year'))} with a release year",
          flush=True)


if __name__ == "__main__":
    main()
