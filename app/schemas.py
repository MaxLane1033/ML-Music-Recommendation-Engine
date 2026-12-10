from datetime import datetime
from typing import Literal

from pydantic import BaseModel, model_validator

from .ranker_v2 import FEATURE_NAMES
from .recommender import DEFAULT_POPULARITY_FRACTION


class VibeCreate(BaseModel):
    name: str


class VibeSummary(BaseModel):
    id: int
    name: str
    created_at: datetime

    class Config:
        from_attributes = True


class SearchResult(BaseModel):
    reccobeats_id: str
    title: str
    artist: str
    spotify_url: str | None
    thumbnail_url: str | None


class ArtistResult(BaseModel):
    artist_id: str
    name: str
    spotify_url: str | None


class SeedCreate(BaseModel):
    reccobeats_id: str
    title: str
    artist: str
    spotify_url: str | None = None
    thumbnail_url: str | None = None


class SeedOut(BaseModel):
    id: int
    reccobeats_id: str
    title: str
    artist: str
    spotify_url: str | None
    thumbnail_url: str | None

    class Config:
        from_attributes = True


class RecommendedSongOut(BaseModel):
    id: int
    reccobeats_id: str
    title: str
    artist: str
    spotify_url: str | None
    thumbnail_url: str | None
    rank: int
    match_score: float
    explanation: str
    user_rank: int | None = None
    thumbs: int | None = None

    class Config:
        from_attributes = True


class RoundOut(BaseModel):
    id: int
    round_number: int
    seed_count_at_time: int
    created_at: datetime
    songs: list[RecommendedSongOut]

    class Config:
        from_attributes = True


class VibeDetail(BaseModel):
    id: int
    name: str
    created_at: datetime
    seeds: list[SeedOut]
    rounds: list[RoundOut]
    feature_weights: dict[str, float] | None = None
    popularity_fraction: float | None = None
    source: str | None = None

    class Config:
        from_attributes = True

    @model_validator(mode="after")
    def _fill_defaults(self) -> "VibeDetail":
        if self.source is None:
            self.source = "catalog"
        # Phase 2: slider values are multipliers on the ranker's learned weights; 1.0 = as learned.
        merged = {f: 1.0 for f in FEATURE_NAMES}
        merged.update({k: v for k, v in (self.feature_weights or {}).items() if k in FEATURE_NAMES})
        self.feature_weights = merged
        if self.popularity_fraction is None:
            self.popularity_fraction = DEFAULT_POPULARITY_FRACTION
        return self


class FeatureWeightsUpdate(BaseModel):
    weights: dict[str, float]


class PopularityFractionUpdate(BaseModel):
    popularity_fraction: float


class SourceUpdate(BaseModel):
    source: Literal["catalog", "playlist"]


class PlaylistSong(BaseModel):
    reccobeats_id: str
    title: str
    artist: str
    label: str
    spotify_url: str | None = None


class SongThumbs(BaseModel):
    # 1 = thumbs up, -1 = thumbs down, None = clear the feedback.
    thumbs: Literal[1, -1] | None


class FeatureMeta(BaseModel):
    key: str
    label: str
    description: str
    default_weight: float
