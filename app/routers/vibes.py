import logging
import random
import re

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import (labeled_playlist, language_filter, models, musicbrainz_client, ranker_v2, reccobeats_client,
               recommender, schemas, spotify_art)
from ..database import get_db

router = APIRouter(prefix="/api/vibes", tags=["vibes"])
_log = logging.getLogger("vibe.generate")

MIN_SEEDS = 3
MAX_API_SEEDS = 5  # ReccoBeats' /recommendation endpoint caps the `seeds` param at 5
RECS_PER_ROUND = 5
# Pulled larger than the 5 we actually return since the English-only filter (and dedupe
# against already-seen tracks) can knock out a sizeable chunk of any given pool.
CANDIDATE_POOL_SIZE = 80
MAX_FEATURE_WEIGHT = 5.0
# How many top (audio-features-only) candidates get MusicBrainz era/genre enrichment.
# Bounds worst-case "Generate recommendations" latency to roughly this many seconds
# (MusicBrainz allows ~1 request/second) regardless of how large the popularity-sliced
# pool is.
GENRE_ERA_SHORTLIST_SIZE = 15  # (original pipeline; unused by the phase-2 /generate)
# Phase 2: seeds (+ liked songs) to retrieve from per round, one ReccoBeats call each, and
# how many of the most popular cleaned candidates get audio features + release years.
RETRIEVAL_SEEDS_PER_ROUND = 12
FEATURE_CANDIDATE_CAP = 200


def _song_key(title: str, artist: str) -> tuple[str, str]:
    """(core title, first artist), normalized -- catches other copies/versions of a song."""
    core = re.sub(r"[^a-z0-9]+", " ", language_filter._title_core(title).lower()).strip()
    first = re.split(r",|&| feat", artist.lower())[0]
    return core, re.sub(r"[^a-z0-9]+", " ", first).strip()


def _ensure_audio_features(db: Session, reccobeats_ids: list[str]) -> dict[str, recommender.FeatureDict]:
    """Return {id: features} for every id we could resolve, fetching + caching whatever is missing."""
    if not reccobeats_ids:
        return {}

    cached_rows = (
        db.query(models.AudioFeatureCache)
        .filter(models.AudioFeatureCache.reccobeats_id.in_(reccobeats_ids))
        .all()
    )
    cache = {row.reccobeats_id: row for row in cached_rows}

    missing = [rid for rid in reccobeats_ids if rid not in cache]
    if missing:
        fetched = reccobeats_client.get_audio_features_bulk(missing)
        for rid, features in fetched.items():
            if features is None:
                continue
            row = models.AudioFeatureCache(reccobeats_id=rid, **features)
            db.add(row)
            cache[rid] = row
        db.commit()

    result: dict[str, recommender.FeatureDict] = {}
    for rid in reccobeats_ids:
        row = cache.get(rid)
        if row is None:
            continue
        result[rid] = {
            "acousticness": row.acousticness,
            "danceability": row.danceability,
            "energy": row.energy,
            "instrumentalness": row.instrumentalness,
            "key": row.key,
            "liveness": row.liveness,
            "loudness": row.loudness,
            "mode": row.mode,
            "speechiness": row.speechiness,
            "tempo": row.tempo,
            "valence": row.valence,
        }
    return result


def _ensure_genre_era(db: Session, isrcs: list[str]) -> dict[str, dict]:
    """Return {isrc: {"release_year": int|None, "genre_tags": dict}} for every ISRC,
    fetching + caching whatever's missing.

    Unlike _ensure_audio_features, this is deliberately sequential (see
    musicbrainz_client) -- MusicBrainz enforces roughly 1 request/second for
    unauthenticated clients, so fanning this out with a thread pool would just get
    every request past the first couple rejected.
    """
    unique_isrcs = list(dict.fromkeys(isrcs))  # de-dupe while preserving order
    if not unique_isrcs:
        return {}

    cached_rows = db.query(models.MusicBrainzCache).filter(models.MusicBrainzCache.isrc.in_(unique_isrcs)).all()
    cache = {row.isrc: row for row in cached_rows}

    missing = [isrc for isrc in unique_isrcs if isrc not in cache]
    # Phase 2: batched search, up to 40 ISRCs per (rate-limited) request instead of one each.
    for k in range(0, len(missing), musicbrainz_client.BATCH_SIZE):
        results = musicbrainz_client.get_genre_and_era_batch(missing[k:k + musicbrainz_client.BATCH_SIZE])
        for isrc, result in results.items():  # a failed request returns {} -> nothing cached, retried later
            row = models.MusicBrainzCache(
                isrc=isrc, release_year=result["release_year"], genre_tags=result["genre_tags"] or None
            )
            db.add(row)
            cache[isrc] = row
    if missing:
        db.commit()

    return {isrc: {"release_year": row.release_year, "genre_tags": row.genre_tags or {}} for isrc, row in cache.items()}


def _get_vibe_or_404(db: Session, vibe_id: int) -> models.Vibe:
    vibe = db.get(models.Vibe, vibe_id)
    if vibe is None:
        raise HTTPException(status_code=404, detail="Vibe not found")
    return vibe


@router.post("", response_model=schemas.VibeSummary)
def create_vibe(payload: schemas.VibeCreate, db: Session = Depends(get_db)):
    vibe = models.Vibe(name=payload.name.strip() or "Untitled vibe")
    db.add(vibe)
    db.commit()
    db.refresh(vibe)
    return vibe


@router.get("", response_model=list[schemas.VibeSummary])
def list_vibes(db: Session = Depends(get_db)):
    return db.query(models.Vibe).order_by(models.Vibe.created_at.desc()).all()


@router.get("/{vibe_id}", response_model=schemas.VibeDetail)
def get_vibe(vibe_id: int, db: Session = Depends(get_db)):
    return _get_vibe_or_404(db, vibe_id)


@router.delete("/{vibe_id}", status_code=204)
def delete_vibe(vibe_id: int, db: Session = Depends(get_db)):
    vibe = _get_vibe_or_404(db, vibe_id)
    db.delete(vibe)
    db.commit()


@router.post("/{vibe_id}/seeds", response_model=schemas.SeedOut)
def add_seed(vibe_id: int, payload: schemas.SeedCreate, db: Session = Depends(get_db)):
    vibe = _get_vibe_or_404(db, vibe_id)

    if any(s.reccobeats_id == payload.reccobeats_id for s in vibe.seeds):
        raise HTTPException(status_code=400, detail="That song is already a seed for this vibe.")

    features = _ensure_audio_features(db, [payload.reccobeats_id]).get(payload.reccobeats_id)
    if features is None:
        raise HTTPException(status_code=502, detail="ReccoBeats has no audio features for that track.")

    seed = models.SeedSong(
        vibe_id=vibe.id,
        reccobeats_id=payload.reccobeats_id,
        title=payload.title,
        artist=payload.artist,
        spotify_url=payload.spotify_url,
        thumbnail_url=payload.thumbnail_url,
    )
    db.add(seed)
    db.commit()
    db.refresh(seed)
    return seed


@router.delete("/{vibe_id}/seeds/{seed_id}", status_code=204)
def remove_seed(vibe_id: int, seed_id: int, db: Session = Depends(get_db)):
    seed = db.get(models.SeedSong, seed_id)
    if seed is None or seed.vibe_id != vibe_id:
        raise HTTPException(status_code=404, detail="Seed not found")
    db.delete(seed)
    db.commit()


@router.put("/{vibe_id}/weights", response_model=schemas.VibeDetail)
def update_weights(vibe_id: int, payload: schemas.FeatureWeightsUpdate, db: Session = Depends(get_db)):
    vibe = _get_vibe_or_404(db, vibe_id)

    unknown = set(payload.weights) - set(recommender.ALL_FEATURES)
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown feature(s): {', '.join(sorted(unknown))}")

    clamped = {
        feature: max(0.0, min(MAX_FEATURE_WEIGHT, value)) for feature, value in payload.weights.items()
    }
    vibe.feature_weights = {**(vibe.feature_weights or {}), **clamped}
    db.commit()
    db.refresh(vibe)
    return vibe


@router.put("/{vibe_id}/popularity", response_model=schemas.VibeDetail)
def update_popularity_fraction(
    vibe_id: int, payload: schemas.PopularityFractionUpdate, db: Session = Depends(get_db)
):
    vibe = _get_vibe_or_404(db, vibe_id)
    vibe.popularity_fraction = max(
        recommender.MIN_POPULARITY_FRACTION, min(recommender.MAX_POPULARITY_FRACTION, payload.popularity_fraction)
    )
    db.commit()
    db.refresh(vibe)
    return vibe


@router.put("/{vibe_id}/source", response_model=schemas.VibeDetail)
def update_source(vibe_id: int, payload: schemas.SourceUpdate, db: Session = Depends(get_db)):
    """Where recommendations come from: "catalog" (ReccoBeats) or "playlist" (hand-labeled songs only)."""
    vibe = _get_vibe_or_404(db, vibe_id)
    vibe.source = payload.source
    db.commit()
    db.refresh(vibe)
    return vibe


def _playlist_candidates(seen_ids: set[str], seen_keys: set[tuple[str, str]]) -> list[dict]:
    """Every labeled-playlist song not yet used as a seed or recommended (closed pool, as in the
    experiments). Features, years and popularity are bundled, so no API calls are needed."""
    candidates = [dict(c) for c in labeled_playlist.SONGS
                  if c["reccobeats_id"] not in seen_ids and _song_key(c["title"], c["artist"]) not in seen_keys]
    if not candidates:
        raise HTTPException(status_code=400, detail="Every song in the labeled playlist has already been "
                                                    "recommended or used as a seed for this vibe.")
    return candidates


def _catalog_candidates(db: Session, vibe: models.Vibe, profile_ids: list[str], seen_ids: set[str],
                        seen_keys: set[tuple[str, str]]) -> list[dict]:
    """Phase-2 retrieval from ReccoBeats' catalogue, cleaned and enriched (see generate_recommendations)."""
    # ---- retrieval: one seed-only call per seed, rotated across rounds
    rng = random.Random(f"{vibe.id}:{len(vibe.rounds)}")
    retrieval_seeds = profile_ids[:]
    rng.shuffle(retrieval_seeds)
    results = [reccobeats_client.get_seed_recommendations(sid) for sid in retrieval_seeds[:RETRIEVAL_SEEDS_PER_ROUND]]
    if not any(results):
        raise HTTPException(status_code=502, detail="ReccoBeats returned no recommendations. Try again in a moment.")
    if not all(results):
        _log.warning("vibe %s: %d of %d retrieval calls came back empty", vibe.id,
                     sum(1 for r in results if not r), len(results))

    # ---- clean
    pool, by_key = [], {}
    for pos in range(max(len(r) for r in results)):  # interleave calls so no single seed dominates
        for r in results:
            if pos >= len(r):
                continue
            c = r[pos]
            key = _song_key(c["title"], c["artist"])
            if c["reccobeats_id"] in seen_ids or key in seen_keys:
                continue
            dedupe = c.get("isrc") or key
            if dedupe in by_key or key in by_key:
                continue
            if not language_filter.is_english(c["title"], c["artist"]):
                continue
            by_key[dedupe] = by_key[key] = c
            pool.append(c)
    pool = sorted(pool, key=lambda c: -(c.get("popularity") or 0))[:FEATURE_CANDIDATE_CAP]

    feats = _ensure_audio_features(db, [c["reccobeats_id"] for c in pool])
    pool = [c for c in pool if c["reccobeats_id"] in feats]
    if not pool:
        raise HTTPException(status_code=502,
                            detail="No usable English-language candidates came back. Try again, or add a few more seeds.")
    era = _ensure_genre_era(db, [c["isrc"] for c in pool if c.get("isrc")])
    candidates = [{**c, **feats[c["reccobeats_id"]],
                   "era": (era.get(c.get("isrc") or "") or {}).get("release_year")} for c in pool]
    known_year = sum(1 for c in candidates if c["era"])
    if known_year < 0.3 * len(candidates):  # normal is ~55-60%; far lower means MusicBrainz lookups failed
        _log.warning("vibe %s: only %d of %d candidates have a release year", vibe.id, known_year, len(candidates))
    return candidates


@router.post("/{vibe_id}/generate", response_model=schemas.RoundOut)
def generate_recommendations(vibe_id: int, db: Session = Depends(get_db)):
    """Phase-2 pipeline (see phase2_experiments.md for the evidence behind each step):

    1. Retrieval: one ReccoBeats call per seed song, seed ONLY (no target features),
       for up to RETRIEVAL_SEEDS_PER_ROUND seeds -- the vibe's seeds plus songs the user
       ranked #1-2 in earlier rounds, rotated between rounds.
    2. Clean: drop seeds, anything already recommended (same id or same title + artist),
       non-English titles (new word-frequency filter), duplicate recordings.
    3. Keep the FEATURE_CANDIDATE_CAP most popular (bounds API calls per round), fetch
       their audio features and release years (batched MusicBrainz search, cached).
    4. Rank with ranker_v2: learned-weight distance to the vibe profile incl. release year
       (profile nudged toward songs ranked #1-2, away from #4-5), blended with popularity.
       Liked songs also become retrieval seeds, widening the pool around what worked.
    """
    vibe = _get_vibe_or_404(db, vibe_id)
    if len(vibe.seeds) < MIN_SEEDS:
        raise HTTPException(status_code=400,
                            detail=f"Add at least {MIN_SEEDS} seed songs before generating recommendations.")

    # ---- profile songs: seeds + thumbs feedback (older rounds ranked 1-5 still count:
    # #1-2 as thumbs up, #4-5 as thumbs down)
    def vote(song):
        if song.thumbs is not None:
            return song.thumbs
        if song.user_rank is not None:
            return 1 if song.user_rank <= 2 else -1 if song.user_rank >= 4 else 0
        return 0

    rated = [song for r in vibe.rounds for song in r.songs]
    liked_ids = [s_.reccobeats_id for s_ in rated if vote(s_) == 1]
    disliked_ids = [s_.reccobeats_id for s_ in rated if vote(s_) == -1]
    seed_ids = [s_.reccobeats_id for s_ in vibe.seeds]
    profile_ids = list(dict.fromkeys(seed_ids + liked_ids))
    known_ids = list(dict.fromkeys(profile_ids + disliked_ids))
    known_feats = _ensure_audio_features(db, known_ids)
    known_details = reccobeats_client.get_track_details_bulk(known_ids)
    known_era = _ensure_genre_era(db, [d["isrc"] for d in known_details.values() if d and d.get("isrc")])

    def with_era(rid):
        d = known_details.get(rid) or {}
        return {**known_feats[rid], "era": (known_era.get(d.get("isrc") or "") or {}).get("release_year")}

    seeds_p = [with_era(r) for r in seed_ids if r in known_feats]
    liked = [with_era(r) for r in liked_ids if r in known_feats]
    disliked = [with_era(r) for r in disliked_ids if r in known_feats]
    if len([r for r in seed_ids if r in known_feats]) < MIN_SEEDS:
        raise HTTPException(status_code=502,
                            detail="Couldn't fetch audio features for enough seed songs. Try again in a moment.")

    seen_ids = set(seed_ids) | {song.reccobeats_id for r in vibe.rounds for song in r.songs}
    seen_keys = {_song_key(s_.title, s_.artist) for s_ in vibe.seeds} | {
        _song_key(song.title, song.artist) for r in vibe.rounds for song in r.songs}

    # ---- candidates: ReccoBeats' catalogue (default) or only the hand-labeled playlist
    if (vibe.source or "catalog") == "playlist":
        candidates = _playlist_candidates(seen_ids, seen_keys)
    else:
        candidates = _catalog_candidates(db, vibe, profile_ids, seen_ids, seen_keys)

    # ---- rank
    fraction = vibe.popularity_fraction or recommender.DEFAULT_POPULARITY_FRACTION
    # Slider -> popularity blend: default 0.5 gives 0.25 (best in the phase-2 tests); lower favours
    # popular tracks more (up to 0.475); 1.0 ignores popularity entirely.
    beta = 0.5 * (1.0 - fraction)
    sliders = {k: v for k, v in (vibe.feature_weights or {}).items() if k in ranker_v2.FEATURE_NAMES}
    scores, _ = ranker_v2.score(seeds_p, candidates, slider_weights=sliders, liked_tracks=liked,
                                disliked_tracks=disliked, popularity_beta=beta)
    # Ranking uses the full feedback (the strong thumbs-down push moves the profile well past
    # the seeds). The match % and explanation shown to the user describe closeness to the
    # seeds + thumbs-up songs, so they stay meaningful.
    _, closeness = ranker_v2.score(seeds_p, candidates, slider_weights=sliders, liked_tracks=liked,
                                   popularity_beta=beta)
    centre = ranker_v2.profile_centre(seeds_p, liked)
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])[:RECS_PER_ROUND]
    matches = ranker_v2.match_percent(closeness, sliders)

    round_ = models.RecommendationRound(vibe_id=vibe.id, round_number=len(vibe.rounds) + 1,
                                        seed_count_at_time=len(vibe.seeds))
    db.add(round_)
    db.flush()
    chosen = [candidates[i] for i in order]
    thumbnails = spotify_art.get_thumbnails_bulk(db, [c["spotify_url"] for c in chosen if c.get("spotify_url")])
    for rank, i in enumerate(order, start=1):
        c = candidates[i]
        db.add(models.RecommendedSong(
            round_id=round_.id, reccobeats_id=c["reccobeats_id"], title=c["title"], artist=c["artist"],
            spotify_url=c.get("spotify_url"), thumbnail_url=thumbnails.get(c.get("spotify_url")), rank=rank,
            match_score=round(float(matches[i]), 1), explanation=ranker_v2.explain(centre, c, sliders)))
    db.commit()
    db.refresh(round_)
    return round_


@router.put("/{vibe_id}/rounds/{round_id}/songs/{song_id}/thumbs", response_model=schemas.RecommendedSongOut)
def set_thumbs(vibe_id: int, round_id: int, song_id: int, payload: schemas.SongThumbs,
               db: Session = Depends(get_db)):
    """Thumbs up (1), thumbs down (-1) or clear (null) one recommended song."""
    _get_vibe_or_404(db, vibe_id)
    round_ = db.get(models.RecommendationRound, round_id)
    if round_ is None or round_.vibe_id != vibe_id:
        raise HTTPException(status_code=404, detail="Round not found")
    song = next((s_ for s_ in round_.songs if s_.id == song_id), None)
    if song is None:
        raise HTTPException(status_code=404, detail="Song not found in this round")
    song.thumbs = payload.thumbs
    db.commit()
    db.refresh(song)
    return song
