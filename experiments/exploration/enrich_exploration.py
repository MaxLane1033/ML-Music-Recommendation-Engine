"""Exploration helper: MusicBrainz release year (+ tags) for the large exploration pools.

Uses MusicBrainz's search endpoint with up to BATCH ISRCs per request
(query = "isrc:A OR isrc:B OR ..."), instead of one /isrc/{isrc} lookup per track. Checked
against the per-ISRC lookups used in the initial comparison: 40/40 release years agreed.
That makes ~3,000 tracks a few minutes instead of hours (MusicBrainz's ~1 req/s limit
plus frequent "busy" responses made the one-by-one route ~0.2 req/s).

When several recordings carry the same ISRC, the earliest first-release year is used.

Usage:  python -m experiments.exploration.enrich_exploration
"""

import json
import re

from ..common import CACHE_DIR, EXP_DIR, MUSICBRAINZ_BASE, cached_get, read_json, write_json

OUT = EXP_DIR / "exploration" / "musicbrainz_exploration.json"
BATCH = 40
_YEAR = re.compile(r"^(\d{4})")


def batch_lookup(isrcs: list[str]) -> dict:
    q = " OR ".join(f"isrc:{i}" for i in isrcs)
    try:
        r = cached_get(MUSICBRAINZ_BASE + "/recording", {"query": q, "limit": 100, "fmt": "json"}, tag="mb-search")
    except Exception as exc:
        print(f"  batch failed ({type(exc).__name__}); will retry on next run", flush=True)
        return {}
    if r["status"] != 200 or not isinstance(r["body"], dict):
        return {}
    wanted, out = set(isrcs), {}
    for rec in r["body"].get("recordings", []):
        m = _YEAR.match(rec.get("first-release-date") or "")
        year = int(m.group(1)) if m else None
        tags = {t["name"]: t.get("count", 1) for t in rec.get("tags", []) if t.get("count", 1) > 0}
        for i in rec.get("isrcs", []):
            if i not in wanted:
                continue
            cur = out.setdefault(i, {"release_year": None, "genre_tags": {}, "found": True})
            if year and (cur["release_year"] is None or year < cur["release_year"]):
                cur["release_year"] = year
            for t, c in tags.items():
                cur["genre_tags"][t] = max(cur["genre_tags"].get(t, 0), c)
    for i in isrcs:  # searched but not in MusicBrainz
        out.setdefault(i, {"release_year": None, "genre_tags": {}, "found": False})
    return out


def collect_isrcs(tag_prefixes: tuple[str, ...]) -> list[str]:
    from app import language_filter
    isrcs = set()
    for p in CACHE_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        if any(d.get("tag", "").startswith(t) for t in tag_prefixes) and isinstance(d["body"], dict):
            for t in d["body"].get("content", []):
                artist = ", ".join(a["name"] for a in t.get("artists", []))
                if t.get("isrc") and language_filter.is_english(t["trackTitle"], artist):
                    isrcs.add(t["isrc"])
    return sorted(isrcs)


def main(tag_prefixes: tuple[str, ...] = ("probe:single-seed",)) -> None:
    out = read_json(OUT) if OUT.exists() else {}
    known = read_json(EXP_DIR.parent / "data" / "musicbrainz_era_genre.json")
    todo = [i for i in collect_isrcs(tag_prefixes) if i not in out]
    print(f"{len(todo)} ISRCs to look up in batches of {BATCH}", flush=True)
    for k in range(0, len(todo), BATCH):
        out.update(batch_lookup(todo[k:k + BATCH]))
        if (k // BATCH) % 10 == 9:
            write_json(OUT, out)
            print(f"  {min(k + BATCH, len(todo))}/{len(todo)}", flush=True)
    write_json(OUT, out)
    overlap = [i for i in out if i in known and known[i]["release_year"] and out[i]["release_year"]]
    agree = sum(out[i]["release_year"] == known[i]["release_year"] for i in overlap)
    print(f"done: {len(out)} ISRCs, {sum(v['release_year'] is not None for v in out.values())} with a year | "
          f"agreement with per-ISRC lookups on {len(overlap)} overlapping tracks: {agree}", flush=True)


if __name__ == "__main__":
    main()
