"""Step 4: release year ("era") and genre tags from MusicBrainz for every track with an ISRC
(playlist songs + every pool candidate). Same lookup the app uses
(app/musicbrainz_client.py: /isrc/{isrc}?inc=tags), but disk-cached here.

MusicBrainz allows ~1 request/second for anonymous clients, so a cold run over ~2,000
ISRCs takes ~35-40 minutes; re-runs are instant from the cache.

Usage:  python -m experiments.enrich_musicbrainz
"""

import csv
import json
import re

from .common import DATA_DIR, EXP_DIR, MUSICBRAINZ_BASE, cached_get, stats, write_json

OUT = DATA_DIR / "musicbrainz_era_genre.json"
_YEAR = re.compile(r"^(\d{4})")


def lookup(isrc: str) -> dict | None:
    """None = lookup failed (network/HTTP); not cached, so a re-run retries it."""
    try:
        r = cached_get(f"{MUSICBRAINZ_BASE}/isrc/{isrc}", {"inc": "tags", "fmt": "json"}, tag="mb")
    except Exception as exc:  # network outage outlasting the retries: skip, keep going
        print(f"  lookup failed for {isrc}: {type(exc).__name__}", flush=True)
        return None
    if r["status"] == 404:
        return {"release_year": None, "genre_tags": {}, "found": False}
    if r["status"] != 200 or not isinstance(r["body"], dict):
        return None
    recs = r["body"].get("recordings", [])
    if not recs:
        return {"release_year": None, "genre_tags": {}, "found": False}
    rec = recs[0]
    m = _YEAR.match(rec.get("first-release-date") or "")
    return {"release_year": int(m.group(1)) if m else None,
            "genre_tags": {t["name"]: t["count"] for t in rec.get("tags", []) if t.get("count", 0) > 0},
            "found": True}


def main() -> None:
    with (DATA_DIR / "playlist_features.csv").open() as f:
        isrcs = {r["isrc"] for r in csv.DictReader(f) if r["isrc"]}
    for path in sorted((EXP_DIR / "pools").glob("*_candidates.json")):
        isrcs |= {c["isrc"] for c in json.loads(path.read_text()) if c.get("isrc")}
    isrcs = sorted(isrcs)
    print(f"{len(isrcs)} ISRCs to look up")
    out = {}
    for i, isrc in enumerate(isrcs, 1):
        res = lookup(isrc)
        if res is not None:
            out[isrc] = res
        if i % 100 == 0:
            print(f"  {i}/{len(isrcs)} (live {stats['live_calls']}, cached {stats['cache_hits']})", flush=True)
    write_json(OUT, out)
    found = sum(v["found"] for v in out.values())
    with_year = sum(v["release_year"] is not None for v in out.values())
    with_tags = sum(bool(v["genre_tags"]) for v in out.values())
    print(f"Done: {len(out)} results | found in MusicBrainz {found} | with year {with_year} | with genre tags {with_tags}"
          f" | failed lookups {len(isrcs) - len(out)}")


if __name__ == "__main__":
    main()
