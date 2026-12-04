"""Thin wrapper around the MusicBrainz API (no API key required, but rate-limited).

Used for the two pieces of metadata ReccoBeats doesn't have at all: a track's release
date (for the "era" feature) and its genre tags (for the "genre" feature). MusicBrainz
gives us BOTH from a single lookup -- querying a recording by ISRC with `inc=tags`
returns `first-release-date` unconditionally alongside genre-ish free-text tags,
verified live while building this client.

Rate limit: MusicBrainz enforces roughly 1 request/second for unauthenticated clients
and returns a 503 ("server is currently busy") if that's exceeded -- also verified live.
So, unlike reccobeats_client, calls here are always sequential, never pooled with a
ThreadPoolExecutor, with a minimum spacing enforced before every request.

A descriptive User-Agent is mandatory -- MusicBrainz blocks requests without one.
"""

import logging
import re
import threading
import time
from typing import Any

import httpx

BASE_URL = "https://musicbrainz.org/ws/2"
TIMEOUT = 15.0
MIN_REQUEST_INTERVAL = 1.05  # seconds -- MusicBrainz's ~1 req/sec limit, with a small margin
USER_AGENT = "VibeRecommendationEngine/1.0 (local dev project, no public deployment)"

_client = httpx.Client(
    base_url=BASE_URL, timeout=TIMEOUT, headers={"Accept": "application/json", "User-Agent": USER_AGENT}
)

_rate_lock = threading.Lock()
_last_request_at = 0.0

_log = logging.getLogger("vibe.musicbrainz")
BATCH_RETRIES = 3

_YEAR_PATTERN = re.compile(r"^(\d{4})")


def _throttle() -> None:
    global _last_request_at
    with _rate_lock:
        wait = MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request_at)
        if wait > 0:
            time.sleep(wait)
        _last_request_at = time.monotonic()


def get_genre_and_era(isrc: str) -> dict[str, Any] | None:
    """Returns {"release_year": int | None, "genre_tags": {tag: count, ...}} for the
    given ISRC, or None if the lookup itself failed (network/HTTP error).

    A dict with an empty/None release_year and empty genre_tags is a valid, cacheable
    result -- it means MusicBrainz has no recording for this ISRC, which is distinct
    from "couldn't check" and shouldn't be retried on every call.
    """
    _throttle()
    try:
        response = _client.get(f"/isrc/{isrc}", params={"inc": "tags", "fmt": "json"})
    except httpx.HTTPError:
        return None
    if response.status_code >= 400:
        return None

    recordings = response.json().get("recordings", [])
    if not recordings:
        return {"release_year": None, "genre_tags": {}}

    recording = recordings[0]
    release_year = None
    date = recording.get("first-release-date")
    if date:
        match = _YEAR_PATTERN.match(date)
        if match:
            release_year = int(match.group(1))

    genre_tags = {tag["name"]: tag["count"] for tag in recording.get("tags", []) if tag.get("count", 0) > 0}
    return {"release_year": release_year, "genre_tags": genre_tags}


BATCH_SIZE = 40


def get_genre_and_era_batch(isrcs: list[str]) -> dict[str, dict[str, Any]]:
    """Release year + tags for up to BATCH_SIZE ISRCs in ONE request (phase 2).

    Uses MusicBrainz's recording search ("isrc:A OR isrc:B ...") instead of one /isrc/
    lookup per track -- checked against per-ISRC lookups: 40/40 years agreed on a test
    batch, 117/124 on a larger overlap (differences come from recordings with several
    releases; the earliest first-release year is used). Hundreds of candidates now take a
    handful of rate-limited requests instead of minutes. ISRCs MusicBrainz doesn't know map
    to an empty result (cacheable); a failed request returns {} (retry later).
    """
    isrcs = [i for i in dict.fromkeys(isrcs) if i][:BATCH_SIZE]
    if not isrcs:
        return {}
    params = {"query": " OR ".join(f"isrc:{i}" for i in isrcs), "limit": 100, "fmt": "json"}
    response = None
    for attempt in range(BATCH_RETRIES + 1):  # MusicBrainz answers 503 when busy; brief waits usually clear it
        _throttle()
        try:
            response = _client.get("/recording", params=params)
        except httpx.HTTPError:
            response = None
        if response is not None and response.status_code < 500:
            break
        if attempt < BATCH_RETRIES:
            time.sleep(1.5 * (attempt + 1))
    if response is None or response.status_code >= 400:
        _log.warning("MusicBrainz batch of %d ISRCs failed (%s); their release years count as unknown this round",
                     len(isrcs), "network error" if response is None else f"HTTP {response.status_code}")
        return {}
    wanted, out = set(isrcs), {}
    for rec in response.json().get("recordings", []):
        match = _YEAR_PATTERN.match(rec.get("first-release-date") or "")
        year = int(match.group(1)) if match else None
        tags = {t["name"]: t.get("count", 1) for t in rec.get("tags", []) if t.get("count", 1) > 0}
        for isrc in rec.get("isrcs", []):
            if isrc not in wanted:
                continue
            cur = out.setdefault(isrc, {"release_year": None, "genre_tags": {}})
            if year and (cur["release_year"] is None or year < cur["release_year"]):
                cur["release_year"] = year
            for name, count in tags.items():
                cur["genre_tags"][name] = max(cur["genre_tags"].get(name, 0), count)
    for isrc in isrcs:
        out.setdefault(isrc, {"release_year": None, "genre_tags": {}})
    return out
