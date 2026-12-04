"""Step 2: match every playlist song to a ReccoBeats track and fetch its audio features.

Decision rules (applied mechanically -- nothing is resolved by judgment call):

A ReccoBeats search result is a *verified candidate* for an Apple track when ALL hold:
  1. Same core title (normalized; featured-artist credits removed).
  2. At least one artist in common (normalized names).
  3. Exactly the same title qualifiers, e.g. "(Seeb Remix)", "- Single Mix",
     "(2021 Master)" (normalized; featured-artist credits ignored). Any extra or missing
     qualifier -- "A Cappella", "Re-Recorded", "Bunker Sessions", a differently named
     remix -- means a different version. (A first pass compared only coarse version
     keywords and let several of those through; exact qualifiers are stricter.)
  4. Duration within DURATION_TOL_MS of the Apple track's duration
     (entries for one recording vary by ~1-2 s across catalog copies).
  5. A physically plausible analysis: copies with loudness below -30 dB or a
     non-positive tempo are analyses of silence/broken audio and are skipped
     (observed e.g. for one copy each of "Shake It Off" and "Wildest Dreams").

Verified candidates are grouped by ISRC (the industry-standard recording id).
  * one ISRC group                     -> "matched"
  * several ISRC groups whose audio features are practically identical
    (see FEATURES_EQUIVALENT)          -> "matched_equivalent" (same audio, picked the
                                           most popular copy; reported)
  * several groups with different audio features -> "ambiguous_popular_copy": every
    copy passes the title/artist/version/length checks, only ReccoBeats' analyses
    disagree. Policy chosen by the playlist owner (Max, 2026-12-03) rather than by this
    script: use the most popular copy (usually the canonical studio release) and report
    the disagreement as feature noise (copies_max_* columns).
When nothing verifies, the closest reason is recorded instead of guessing:
  "version_mismatch"  -- the song exists but only as other versions
  "duration_mismatch" -- same title/artist/version but a clearly different length
  "not_found"         -- no result with the same title and artist
Within the chosen ISRC group the most popular entry is used; if it has no audio
features, the next entry of the *same recording* is tried.

Usage:  python -m experiments.match_reccobeats
"""

import csv
from collections import defaultdict

from .common import (
    DATA_DIR, RECCOBEATS_BASE, artist_names, cached_get, norm_text, split_title,
    stats, version_class, version_tags, write_json,
)

PLAYLIST_CSV = DATA_DIR / "early_2010s_pop.csv"
MATCHES_CSV = DATA_DIR / "reccobeats_matches.csv"
FEATURES_CSV = DATA_DIR / "playlist_features.csv"
AUDIT_JSON = DATA_DIR / "raw" / "matching_candidates.json"

DURATION_TOL_MS = 3500
SEARCH_SIZE = 50  # endpoint maximum (size=100 returns HTTP 400)
AUDIO_FEATURES = ["acousticness", "danceability", "energy", "instrumentalness", "key", "liveness",
                  "loudness", "mode", "speechiness", "tempo", "valence"]


def search(text: str, artist: str | None) -> list[dict]:
    params = {"searchText": text, "size": SEARCH_SIZE}
    if artist:
        params["artist"] = artist
    r = cached_get(RECCOBEATS_BASE + "/track/search", params, tag="match")
    if r["status"] != 200 or not isinstance(r["body"], dict):
        return []
    return r["body"].get("content", [])


def audio_features(reccobeats_id: str) -> dict | None:
    r = cached_get(f"{RECCOBEATS_BASE}/track/{reccobeats_id}/audio-features", tag="features")
    if r["status"] != 200 or not isinstance(r["body"], dict):
        return None
    return {k: r["body"].get(k) for k in AUDIO_FEATURES}


def features_equivalent(a: dict, b: dict) -> bool:
    """Same recording re-issued under another ISRC: analysis should be near-identical."""
    for k in ["acousticness", "danceability", "energy", "instrumentalness", "liveness", "speechiness", "valence"]:
        if abs(a[k] - b[k]) > 0.03:
            return False
    return (abs(a["tempo"] - b["tempo"]) <= 2.0 and abs(a["loudness"] - b["loudness"]) <= 1.0
            and a["key"] == b["key"] and a["mode"] == b["mode"])


def plausible(f: dict) -> bool:
    return f["loudness"] >= -30 and f["tempo"] > 0


def describe(t: dict) -> dict:
    core, quals = split_title(t["trackTitle"])
    tags = version_tags(quals)
    return {
        "reccobeats_id": t["id"], "title": t["trackTitle"],
        "artists": ", ".join(a["name"] for a in t.get("artists", [])),
        "isrc": t.get("isrc"), "duration_ms": t.get("durationMs"), "popularity": t.get("popularity", 0),
        "spotify_url": t.get("href"), "core": core, "qualifiers": sorted(quals), "version_tags": tags,
        "artist_norm": [norm_text(a["name"]) for a in t.get("artists", [])],
    }


def match_one(row: dict) -> tuple[dict, dict]:
    core, quals = split_title(row["title"])
    tags = version_tags(quals)
    apple_artists = set(artist_names(row["artist"])) | {norm_text(a) for a in row["artist_links"].split(" | ")}
    primary = row["artist_links"].split(" | ")[0]
    apple_dur = int(row["duration_ms"])

    # Query with the plain title + primary artist; fall back to no artist filter (catches
    # "USHER" vs "Usher", accents). The title text keeps any non-feat qualifier off.
    search_text = core if len(core) >= 3 else norm_text(row["title"])
    raw = search(search_text, primary)
    if not any(norm_text(a) in apple_artists for t in raw for a in [x["name"] for x in t.get("artists", [])]):
        raw = raw + search(search_text, None)
    seen, cands = set(), []
    for t in raw:
        if t["id"] not in seen:
            seen.add(t["id"])
            cands.append(describe(t))

    title_artist = [c for c in cands if c["core"] == core and apple_artists & set(c["artist_norm"])]
    same_version = [c for c in title_artist if c["qualifiers"] == sorted(quals)]
    verified = [c for c in same_version if c["duration_ms"] and abs(c["duration_ms"] - apple_dur) <= DURATION_TOL_MS]

    out = {
        "positions": row["positions"], "apple_track_id": row["apple_track_id"], "title": row["title"],
        "artist": row["artist"], "album": row["album"], "apple_duration_ms": apple_dur,
        "apple_version_class": version_class(tags), "status": "", "note": "",
        "reccobeats_id": "", "rb_title": "", "rb_artists": "", "isrc": "", "rb_duration_ms": "",
        "duration_diff_ms": "", "rb_popularity": "", "spotify_url": "", "n_isrc_groups": 0,
        "n_entries_same_recording": 0, "copies_max_unit_diff": "", "copies_max_tempo_diff": "",
        "copies_key_mode_agree": "",
    }
    audit = {"apple": row, "core": core, "version_tags": tags, "candidates": cands}
    features = None

    if not verified:
        if same_version:
            best = min(same_version, key=lambda c: abs((c["duration_ms"] or 0) - apple_dur))
            out["status"] = "duration_mismatch"
            out["note"] = f"closest same-version entry differs by {abs((best['duration_ms'] or 0) - apple_dur) / 1000:.1f}s ({best['title']} / {best['artists']})"
        elif title_artist:
            versions = sorted({version_class(c["version_tags"]) for c in title_artist})
            out["status"] = "version_mismatch"
            out["note"] = f"ReccoBeats only has versions: {', '.join(versions)}; playlist has {version_class(tags)}"
        else:
            out["status"] = "not_found"
            out["note"] = f"{len(cands)} search results, none with the same title and artist"
        return out, {"audit": audit, "features": None}

    groups: dict[str, list[dict]] = defaultdict(list)
    for c in verified:
        groups[c["isrc"] or f"noisrc:{c['reccobeats_id']}"].append(c)
    out["n_isrc_groups"] = len(groups)

    # Best entry per recording (by popularity) that actually has audio features.
    group_choice, implausible = {}, 0
    for isrc, members in groups.items():
        for c in sorted(members, key=lambda c: -c["popularity"]):
            f = audio_features(c["reccobeats_id"])
            if f is None or any(f[k] is None for k in AUDIO_FEATURES):
                continue
            if not plausible(f):
                implausible += 1
                continue
            group_choice[isrc] = (c, f)
            break
    audit["implausible_copies_skipped"] = implausible
    if not group_choice:
        out["status"] = "missing_features"
        out["note"] = "verified entries exist but ReccoBeats has no audio features for any of them"
        return out, {"audit": audit, "features": None}

    chosen_isrc = max(group_choice, key=lambda i: group_choice[i][0]["popularity"])
    chosen, features = group_choice[chosen_isrc]
    others = [group_choice[i][1] for i in group_choice if i != chosen_isrc]
    unit = ["acousticness", "danceability", "energy", "instrumentalness", "liveness", "speechiness", "valence"]
    if others:
        out["copies_max_unit_diff"] = round(max(abs(features[k] - f[k]) for f in others for k in unit), 3)
        out["copies_max_tempo_diff"] = round(max(abs(features["tempo"] - f["tempo"]) for f in others), 1)
        out["copies_key_mode_agree"] = all(f["key"] == features["key"] and f["mode"] == features["mode"] for f in others)
        audit["copies"] = {i: {"title": group_choice[i][0]["title"], "popularity": group_choice[i][0]["popularity"],
                               "reccobeats_id": group_choice[i][0]["reccobeats_id"], "features": group_choice[i][1]}
                           for i in group_choice}
    if others and not all(features_equivalent(features, f) for f in others):
        out["status"] = "ambiguous_popular_copy"
        out["note"] = (f"{len(group_choice)} copies (different ISRCs) pass every check but their audio analyses differ; "
                       "using the most popular per owner's decision: "
                       + "; ".join(f"{group_choice[i][0]['title']} [{i}] pop {group_choice[i][0]['popularity']}" for i in group_choice))
    else:
        out["status"] = "matched_equivalent" if others else "matched"
        if others:
            out["note"] = f"{len(group_choice)} ISRCs with near-identical audio features; used the most popular"

    out.update({
        "reccobeats_id": chosen["reccobeats_id"], "rb_title": chosen["title"], "rb_artists": chosen["artists"],
        "isrc": chosen["isrc"] or "", "rb_duration_ms": chosen["duration_ms"],
        "duration_diff_ms": chosen["duration_ms"] - apple_dur, "rb_popularity": chosen["popularity"],
        "spotify_url": chosen["spotify_url"] or "", "n_entries_same_recording": len(groups[chosen_isrc]),
    })
    return out, {"audit": audit, "features": features}


def main() -> None:
    with PLAYLIST_CSV.open() as f:
        rows = list(csv.DictReader(f))
    # One match per unique Apple track; keep every playlist position it occupies.
    unique: dict[str, dict] = {}
    for r in rows:
        if r["apple_track_id"] in unique:
            unique[r["apple_track_id"]]["positions"] += f";{r['position']}"
        else:
            unique[r["apple_track_id"]] = {**r, "positions": r["position"]}

    usable = ("matched", "matched_equivalent", "ambiguous_popular_copy")
    results, audits, features_by_id = [], [], {}
    for i, row in enumerate(unique.values(), 1):
        out, extra = match_one(row)
        results.append(out)
        audits.append({**extra["audit"], "status": out["status"]})
        if extra["features"] and out["status"] in usable:
            features_by_id[out["apple_track_id"]] = extra["features"]
        if i % 25 == 0:
            print(f"  {i}/{len(unique)} matched (live calls so far: {stats['live_calls']})")

    # The same song can sit in the playlist more than once under different Apple ids
    # (e.g. "Glad You Came" and "Glad You Came (2021 Master)"). If one copy became an
    # input and another a held-out target, the evaluation would be trivially easy -- so
    # equivalent entries (shared ISRC, or same core title + a shared artist) are grouped
    # and only the earliest playlist position represents the song in the dataset.
    matched = [r for r in results if r["status"] in usable]
    rep_of: dict[str, str] = {}
    for r in sorted(matched, key=lambda r: int(r["positions"].split(";")[0])):
        core, _ = split_title(r["title"])
        artists = set(artist_names(r["artist"]))
        for s in matched:
            if s["apple_track_id"] in rep_of and rep_of[s["apple_track_id"]] == s["apple_track_id"]:
                s_core, _ = split_title(s["title"])
                if (r["isrc"] and r["isrc"] == s["isrc"]) or (core == s_core and artists & set(artist_names(s["artist"]))):
                    rep_of[r["apple_track_id"]] = s["apple_track_id"]
                    break
        rep_of.setdefault(r["apple_track_id"], r["apple_track_id"])
    feature_rows = []
    for r in results:
        aid = r["apple_track_id"]
        if r["status"] not in usable:
            r["dataset_role"] = f"excluded ({r['status']})"
        elif rep_of[aid] != aid:
            r["dataset_role"] = f"same song as apple id {rep_of[aid]} (excluded to avoid input/target leakage)"
        else:
            r["dataset_role"] = "included"
            feature_rows.append({"apple_track_id": aid, "reccobeats_id": r["reccobeats_id"], "isrc": r["isrc"],
                                 "title": r["title"], "artist": r["artist"], "popularity": r["rb_popularity"],
                                 "match_status": r["status"], **features_by_id[aid]})

    with MATCHES_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    with FEATURES_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(feature_rows[0]))
        w.writeheader()
        w.writerows(feature_rows)
    write_json(AUDIT_JSON, audits)

    counts = defaultdict(int)
    for r in results:
        counts[r["status"]] += 1
    print("Status counts:", dict(counts))
    print("Dataset roles:", dict(_count(r["dataset_role"].split(" (")[0] for r in results)))
    for r in results:
        if r["dataset_role"].startswith("same song"):
            print(f"  pos {r['positions']}: {r['title']} -> {r['dataset_role']}")
    print("Version classes in playlist:", dict(_count(r["apple_version_class"] for r in results)))
    print(f"Feature rows written: {len(feature_rows)}  | cache hits {stats['cache_hits']}, live calls {stats['live_calls']}")


def _count(it):
    c = defaultdict(int)
    for x in it:
        c[x] += 1
    return c


if __name__ == "__main__":
    main()
