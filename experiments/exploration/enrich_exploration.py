"""Exploration helper: MusicBrainz release year + tags for the single-seed exploration pool
(same cached lookup as experiments/enrich_musicbrainz.py). Writes
experiments/exploration/musicbrainz_exploration.json.

Usage:  python -m experiments.exploration.enrich_exploration
"""

import json

from ..common import CACHE_DIR, EXP_DIR, write_json
from ..enrich_musicbrainz import lookup

OUT = EXP_DIR / "exploration" / "musicbrainz_exploration.json"


def main() -> None:
    from app import language_filter
    isrcs = set()
    for p in CACHE_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        if d.get("tag") == "probe:single-seed-all" and isinstance(d["body"], dict):
            for t in d["body"].get("content", []):
                artist = ", ".join(a["name"] for a in t.get("artists", []))
                if t.get("isrc") and language_filter.is_english(t["trackTitle"], artist):
                    isrcs.add(t["isrc"])
    isrcs = sorted(isrcs)
    print(f"{len(isrcs)} exploration ISRCs", flush=True)
    out = {}
    for i, isrc in enumerate(isrcs, 1):
        res = lookup(isrc)
        if res is not None:
            out[isrc] = res
        if i % 250 == 0:
            print(f"  {i}/{len(isrcs)}", flush=True)
            write_json(OUT, out)
    write_json(OUT, out)
    print(f"done: {len(out)} results, {sum(v['release_year'] is not None for v in out.values())} with a year", flush=True)


if __name__ == "__main__":
    main()
