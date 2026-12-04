"""Shared paths, cached HTTP access, and text normalization for the experiments.

Every external call (Apple Music page, ReccoBeats, MusicBrainz) goes through
`cached_get`, which stores the response on disk under experiments/cache/http/.
Re-running any script reuses those responses instead of hitting the APIs again,
which (a) respects rate limits and (b) matters for reproducibility: ReccoBeats'
/track/recommendation endpoint is *not* deterministic -- two identical requests
return mostly different songs -- so the cached response IS the experiment record.
Requests that are intentionally repeated (several recommendation calls with the
same seeds) are distinguished with an explicit `tag`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXP_DIR = ROOT / "experiments"
CACHE_DIR = EXP_DIR / "cache" / "http"
RESULTS_DIR = EXP_DIR / "results"

SEED = 1261

RECCOBEATS_BASE = "https://api.reccobeats.com/v1"
MUSICBRAINZ_BASE = "https://musicbrainz.org/ws/2"
# Generic client name only -- no personal details in requests to outside services.
USER_AGENT = "VibeRecommendationEngine-experiments/1.0 (local research script)"

# Minimum spacing between live requests, per host. MusicBrainz documents ~1 req/sec
# for anonymous clients; ReccoBeats documents no limit, so we stay polite anyway.
_MIN_INTERVAL = {"api.reccobeats.com": 0.12, "musicbrainz.org": 1.1, "music.apple.com": 1.0}
_host_locks: dict[str, threading.Lock] = {}
_last_call: dict[str, float] = {}
_global_lock = threading.Lock()

_client = httpx.Client(timeout=30.0, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})

stats = {"cache_hits": 0, "live_calls": 0}


def _throttle(host: str) -> None:
    with _global_lock:
        lock = _host_locks.setdefault(host, threading.Lock())
    with lock:
        wait = _MIN_INTERVAL.get(host, 0.2) - (time.monotonic() - _last_call.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.monotonic()


def _cache_path(url: str, params: Any, tag: str) -> Path:
    key = json.dumps({"url": url, "params": params, "tag": tag}, sort_keys=True)
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def cached_get(url: str, params: Any = None, *, tag: str = "", as_text: bool = False, retries: int = 8) -> dict:
    """GET with an on-disk cache. Returns {"status": int, "body": parsed JSON or text}.

    `params` may be a dict or a list of (key, value) pairs (needed for repeated keys
    like ReccoBeats' `seeds`). Non-2xx responses are cached too (a 404 for a missing
    track is a stable answer), except 429/5xx, which are retried with backoff and
    never cached.
    """
    path = _cache_path(url, params, tag)
    if path.exists():
        stats["cache_hits"] += 1
        return json.loads(path.read_text())

    host = httpx.URL(url).host
    delay = 2.0
    for attempt in range(retries + 1):
        _throttle(host)
        try:
            resp = _client.get(url, params=params)
        except httpx.HTTPError:
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == retries:
                raise RuntimeError(f"{url} kept failing with HTTP {resp.status_code}")
            # ReccoBeats' docs: on 429, wait for the Retry-After header before retrying.
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
            time.sleep(min(max(wait, delay), 120))
            delay = min(delay * 2, 60)
            continue
        break

    stats["live_calls"] += 1
    if as_text:
        body: Any = resp.text
    else:
        try:
            body = resp.json()
        except ValueError:
            body = resp.text
    record = {"url": url, "params": params, "tag": tag, "status": resp.status_code, "body": body}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return record


# ---------------------------------------------------------------- text normalization

_FEAT_PATTERN = re.compile(r"[\(\[]\s*(feat\.?|featuring|ft\.?|with)\s[^\)\]]*[\)\]]", re.IGNORECASE)
_DASH_FEAT_PATTERN = re.compile(r"\s+-\s+(feat\.?|featuring|ft\.?)\s.*$", re.IGNORECASE)
_PAREN_PATTERN = re.compile(r"[\(\[]([^\)\]]*)[\)\]]")
_DASH_SUFFIX_PATTERN = re.compile(r"\s+-\s+(.*)$")

# Words in a title qualifier that mean "this is a different version of the song".
VERSION_KEYWORDS = {
    "remix": "remix",
    "rmx": "remix",
    "mix": "mix",  # e.g. "Single Mix", "Radio Mix" -- an alternate mix, not necessarily a remix
    "edit": "edit",
    "live": "live",
    "acoustic": "acoustic",
    "unplugged": "acoustic",
    "remaster": "remaster",
    "remastered": "remaster",
    "instrumental": "instrumental",
    "karaoke": "karaoke",
    "cover": "cover",
    "demo": "demo",
    "version": "version",
    "sped": "sped_up",
    "slowed": "slowed",
    "extended": "extended",
    "rerecorded": "rerecorded",
    "re-recorded": "rerecorded",
    "reprise": "reprise",
}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def norm_text(text: str) -> str:
    """Lowercase, accent-free, punctuation-free, '&' -> 'and', single spaces."""
    t = strip_accents(text).lower().replace("&", " and ").replace("’", "'")
    t = re.sub(r"[^a-z0-9 ]+", " ", t.replace("'", ""))
    return re.sub(r"\s+", " ", t).strip()


def split_title(title: str) -> tuple[str, list[str]]:
    """('Cooler Than Me (Single Mix)') -> ('cooler than me', ['single mix']).

    Featured-artist credits are dropped entirely (they don't change the recording);
    every other parenthetical or ' - ' suffix is returned as a qualifier so the
    version can be compared.
    """
    t = _FEAT_PATTERN.sub("", title)
    t = _DASH_FEAT_PATTERN.sub("", t)
    qualifiers = [q.strip() for q in _PAREN_PATTERN.findall(t)]
    t = _PAREN_PATTERN.sub("", t)
    m = _DASH_SUFFIX_PATTERN.search(t)
    if m:
        qualifiers.append(m.group(1).strip())
        t = t[: m.start()]
    return norm_text(t), [norm_text(q) for q in qualifiers if norm_text(q)]


def version_tags(qualifiers: list[str]) -> list[str]:
    """Map title qualifiers to coarse version categories. [] means 'original'."""
    tags = set()
    for q in qualifiers:
        for word in q.replace("-", " ").split():
            if word in VERSION_KEYWORDS:
                tags.add(VERSION_KEYWORDS[word])
        if "taylors version" in q:
            tags.add("rerecorded")
    if "remix" in tags:
        tags.discard("mix")
    return sorted(tags)


def version_class(tags: list[str]) -> str:
    """One label for reporting: original / remix / live / acoustic / alternate_mix / edit / remaster / other."""
    if not tags:
        return "original"
    for label in ("remix", "live", "acoustic", "karaoke", "instrumental", "cover", "rerecorded"):
        if label in tags:
            return label
    if "mix" in tags or "extended" in tags:
        return "alternate_mix"
    if "edit" in tags:
        return "edit"
    if "remaster" in tags:
        return "remaster"
    return "other_version"


def artist_names(artist_string: str) -> list[str]:
    """Split 'Daft Punk, Pharrell Williams & Nile Rodgers' / 'B.o.B feat. X' into normalized names."""
    parts = re.split(r",|&| feat\.? | featuring | ft\.? | x | with ", strip_accents(artist_string), flags=re.IGNORECASE)
    return [norm_text(p) for p in parts if norm_text(p)]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
