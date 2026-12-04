from fastapi import APIRouter

from .. import ranker_v2, recommender, schemas

router = APIRouter(prefix="/api/features", tags=["features"])

# Phase 2: sliders multiply the ranker's learned feature weights (1.0 = as learned).
# Genre is no longer used by the ranker (MusicBrainz tags were too sparse to help), so it
# has no slider.
_ERA_DESCRIPTION = ("How close the track's release year is to your vibe's (via MusicBrainz). "
                    "Tracks with no known release year are treated as far from your vibe's era.")


@router.get("", response_model=list[schemas.FeatureMeta])
def list_features():
    return [
        {"key": f, "label": recommender.FEATURE_LABELS[f],
         "description": _ERA_DESCRIPTION if f == "era" else recommender.FEATURE_DESCRIPTIONS[f],
         "default_weight": 1.0}
        for f in ranker_v2.FEATURE_NAMES
    ]
