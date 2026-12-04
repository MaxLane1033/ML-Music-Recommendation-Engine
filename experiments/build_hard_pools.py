"""Step 3b: a second, harder fixed pool per split ("A2: hard distractors").

Why it exists: a dry run showed the realistic pool (A1, ReccoBeats candidates) is nearly
saturated -- held-out playlist hits (median ReccoBeats popularity 70) stand out from
ReccoBeats' candidates (median 44; only 12 of ~1,200 dev distractors reach 60) and
sound systematically different, so almost every method scores near the ceiling and the
comparison can't separate them. This was visible on dev data alone; no method or setting
is chosen from test numbers.

Hard distractors = popular catalogue tracks by the artists credited on the split's INPUT
songs (same era, same artists, similar production and popularity), excluding every
version of every playlist song, English-filtered, de-duplicated, popularity >= MIN_POP.
Only input-song artists are used, and only artists of development songs are ever fetched,
so test songs never influence any pool. ReccoBeats' /artist/{id}/track endpoint cannot
sort, so each artist's catalogue is paged (up to MAX_PAGES x 50 tracks).

Caveat (also in the report): some of these songs may fit the vibe just as well as the
playlist's own -- Max just didn't add them -- so they are "hard" partly because some are
unlabeled positives. Membership is an incomplete relevance signal, here more than in A1.

Usage:  python -m experiments.build_hard_pools
"""

from collections import defaultdict

import numpy as np

from app import language_filter

from .build_pools import POOL_DIR, SPLITS_PATH, PlaylistIndex, load_playlist, summarize
from .common import RECCOBEATS_BASE, SEED, cached_get, read_json, split_title, stats, write_json
from .match_reccobeats import AUDIO_FEATURES, audio_features, plausible

MAX_PAGES = 20
PAGE_SIZE = 50
MIN_POP = 40
N_HARD = 300


def artist_ids_of(reccobeats_id: str) -> list[tuple[str, str]]:
    r = cached_get(f"{RECCOBEATS_BASE}/track/{reccobeats_id}", tag="track-detail")
    if r["status"] != 200 or not isinstance(r["body"], dict):
        return []
    return [(a["id"], a["name"]) for a in r["body"].get("artists", [])]


def catalogue(artist_id: str) -> list[dict]:
    items, page = [], 0
    while page < MAX_PAGES:
        r = cached_get(f"{RECCOBEATS_BASE}/artist/{artist_id}/track", {"size": PAGE_SIZE, "page": page},
                       tag="artist-tracks")
        body = r["body"] if isinstance(r["body"], dict) else {}
        content = body.get("content", []) if r["status"] == 200 else []
        items += content
        total_pages = body.get("totalPages") or 0
        page += 1
        if not content or page >= total_pages:
            break
    return items


def main() -> None:
    apple, matches, feats = load_playlist()
    index = PlaylistIndex(apple, matches)
    splits = read_json(SPLITS_PATH)

    artists_of = {a: artist_ids_of(feats[a]["reccobeats_id"]) for a in splits["dev"]}
    all_artists = sorted({aid for lst in artists_of.values() for aid, _ in lst})
    print(f"{len(all_artists)} artists credited on dev songs; fetching catalogues (<= {MAX_PAGES} pages each)")
    catalogues = {}
    for i, aid in enumerate(all_artists, 1):
        catalogues[aid] = catalogue(aid)
        if i % 20 == 0:
            print(f"  {i}/{len(all_artists)} artists (live calls {stats['live_calls']})", flush=True)

    english: dict[str, bool] = {}
    for split_idx, (name, sp) in enumerate(splits["splits"].items()):
        input_artists = sorted({aid for a in sp["inputs"] for aid, _ in artists_of[a]})
        seen, clean, by_isrc, by_ta, dropped = set(), [], {}, {}, defaultdict(int)
        for aid in input_artists:
            for raw in catalogues[aid]:
                if raw["id"] in seen:
                    continue
                seen.add(raw["id"])
                c = summarize(raw)
                if c["popularity"] < MIN_POP:
                    dropped["below_min_popularity"] += 1
                    continue
                if index.loose(c):
                    dropped["playlist_equivalent"] += 1
                    continue
                if c["reccobeats_id"] not in english:
                    english[c["reccobeats_id"]] = language_filter.is_english_v1(c["title"], c["artist"])
                if not english[c["reccobeats_id"]]:
                    dropped["non_english"] += 1
                    continue
                core, _ = split_title(c["title"])
                ta = (core, c["artist_norm"][0] if c["artist_norm"] else "")
                dup = (by_isrc.get(c["isrc"]) if c["isrc"] else None) or by_ta.get(ta)
                if dup is not None:
                    dropped["duplicate_recording"] += 1
                    if c["popularity"] > clean[dup]["popularity"]:
                        clean[dup] = c
                    continue
                if c["isrc"]:
                    by_isrc[c["isrc"]] = len(clean)
                by_ta[ta] = len(clean)
                clean.append(c)

        rng = np.random.default_rng([SEED, split_idx, 7])
        hard, skipped = [], 0
        for i in rng.permutation(len(clean)):
            if len(hard) == N_HARD:
                break
            f = audio_features(clean[i]["reccobeats_id"])
            if f is None or any(f[k] is None for k in AUDIO_FEATURES) or not plausible(f):
                skipped += 1
                continue
            hard.append({**clean[i], **f})

        candidates, labels, target_of = {}, {}, {}
        for d in hard:
            candidates[d["reccobeats_id"]] = d
            labels[d["reccobeats_id"]] = 0
        for t in sp["targets"]:
            f = feats[t]
            candidates[f["reccobeats_id"]] = {"reccobeats_id": f["reccobeats_id"], "title": f["title"],
                                              "artist": f["artist"], "isrc": f["isrc"], "popularity": f["popularity"],
                                              "spotify_url": matches[t]["spotify_url"],
                                              **{k: f[k] for k in AUDIO_FEATURES}}
            labels[f["reccobeats_id"]] = 1
            target_of[f["reccobeats_id"]] = t
        cand_rng = np.random.default_rng([SEED, split_idx, 8])
        cand_list = [{"cand_id": cid, **{k: v for k, v in c.items() if k != "artist_norm"}} for cid, c in candidates.items()]
        cand_list = [cand_list[i] for i in cand_rng.permutation(len(cand_list))]
        write_json(POOL_DIR / f"{name}_hard_candidates.json", cand_list)
        write_json(POOL_DIR / f"{name}_hard_labels.json", {
            "fixed_pool": {"candidate_ids": sorted(labels), "relevant": sorted(k for k, v in labels.items() if v)},
            "relevant_candidate_to_apple_track": target_of,
            "construction": {"input_artists": len(input_artists), "catalogue_tracks_seen": len(seen),
                             "dropped": dict(dropped), "n_clean": len(clean), "skipped_no_or_bad_features": skipped,
                             "n_hard_distractors": len(hard), "min_popularity": MIN_POP, "max_pages_per_artist": MAX_PAGES},
        })
        pops = [d["popularity"] for d in hard]
        print(f"{name}: {len(input_artists)} input artists, {len(seen)} catalogue tracks -> dropped {dict(dropped)} -> "
              f"clean {len(clean)} -> {len(hard)} hard distractors (popularity median {np.median(pops) if pops else '-'})"
              f" | live calls {stats['live_calls']}", flush=True)


if __name__ == "__main__":
    main()
