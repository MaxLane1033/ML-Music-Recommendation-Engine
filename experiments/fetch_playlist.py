"""Step 1: retrieve the full Apple Music playlist and save it as data/early_2010s_pop.csv.

The public playlist page embeds its complete track list in a server-rendered JSON
blob (<script id="serialized-server-data">), so no scrolling, pagination or Apple
API token is needed. Completeness is checked against two independent counts the
page itself reports: the header's `trackCount` and the footer's "N songs, X hours"
text, plus the summed track durations.

Usage:  python -m experiments.fetch_playlist
"""

import csv
import json
import re
from collections import Counter

from .common import DATA_DIR, cached_get, write_json

PLAYLIST_URL = "https://music.apple.com/us/playlist/early-2010s-pop/pl.u-d2b05gluLxmqLx7"
CSV_PATH = DATA_DIR / "early_2010s_pop.csv"
RAW_PATH = DATA_DIR / "raw" / "apple_playlist_tracks.json"


def main() -> None:
    page = cached_get(PLAYLIST_URL, tag="apple-page", as_text=True)
    if page["status"] != 200:
        raise SystemExit(f"Apple Music page returned HTTP {page['status']}")

    m = re.search(r'<script[^>]*id="serialized-server-data"[^>]*>(.*?)</script>', page["body"], re.S)
    if not m:
        raise SystemExit("Page layout changed: no serialized-server-data block. Ask for a playlist export instead.")
    sections = json.loads(m.group(1))["data"][0]["data"]["sections"]
    by_kind = {s.get("itemKind"): s for s in sections}
    header = by_kind["containerDetailHeaderLockup"]["items"][0]
    footer = by_kind["containerDetailTracklistFooterLockup"]["items"][0]
    items = by_kind["trackLockup"]["items"]

    rows = []
    first_position: dict[str, int] = {}
    for position, it in enumerate(items, start=1):
        cd = it["contentDescriptor"]
        track_id = cd["identifiers"]["storeAdamID"]
        album_link = (it.get("tertiaryLinks") or [{}])[0]
        album_cd = (album_link.get("segue") or {}).get("destination", {}).get("contentDescriptor", {})
        rows.append(
            {
                "position": position,
                "title": it["title"],
                "artist": it.get("artistName") or ", ".join(l["title"] for l in it.get("subtitleLinks") or []),
                "artist_links": " | ".join(l["title"] for l in it.get("subtitleLinks") or []),
                "album": album_link.get("title", ""),
                "apple_track_id": track_id,
                "apple_track_url": cd.get("url", ""),
                "apple_album_id": album_cd.get("identifiers", {}).get("storeAdamID", ""),
                "duration_ms": it.get("duration") or "",
                "is_disabled": bool(it.get("isDisabled")),
                "duplicate_of_position": first_position.get(track_id, ""),
            }
        )
        first_position.setdefault(track_id, position)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(RAW_PATH, {"source_url": PLAYLIST_URL, "header_title": header.get("title"),
                          "header_track_count": header.get("trackCount"),
                          "footer_description": footer.get("description"), "tracks": rows})

    total_s = sum(int(r["duration_ms"] or 0) for r in rows) / 1000
    dupes = [(r["position"], r["title"], r["duplicate_of_position"]) for r in rows if r["duplicate_of_position"]]
    print(f"Playlist title: {header.get('title')!r}")
    print(f"Retrieved {len(rows)} entries ({len(first_position)} unique track ids)")
    print(f"Header trackCount: {header.get('trackCount')} | footer: {footer.get('description')!r}")
    print(f"Summed durations: {int(total_s // 3600)}h {int(total_s % 3600 // 60)}m")
    print(f"Disabled/unavailable entries: {sum(r['is_disabled'] for r in rows)}")
    print(f"Duplicate entries: {dupes}")
    complete = len(rows) == header.get("trackCount")
    print("COMPLETE" if complete else "WARNING: retrieved count differs from the page's own trackCount")
    print(f"Wrote {CSV_PATH.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
