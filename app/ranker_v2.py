"""Phase-2 ranking for /generate (replaces recommender.rank_candidates in the new pipeline).

What changed versus the original ranking (app/recommender.py), and why (details and
numbers: approach_testing.pdf for the initial comparison, phase2_experiments.md for this):
  * Features are standardized against a sample of ReccoBeats' catalogue instead of fixed
    min-max bounds, and musical key is a point on a circle (sin, cos).
  * Release year is part of the distance. A candidate with no known release year is
    treated as far from the vibe's era instead of being skipped -- skipping it gave poorly
    documented tracks a free pass (the app's deployed setting was its weakest variant).
  * Per-feature weights default to the ones learned in the experiments; the per-vibe
    sliders multiply them.
  * The score blends vibe closeness with ReccoBeats popularity (both z-scored within the
    pool): for a vibe defined by hits, popularity carries real signal.
  * Feedback: songs ranked #1-2 become extra profile songs; candidates close to songs
    ranked #4-5 are pushed down.
Everything here is plain numpy so it stays readable and dependency-free.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

_CONST = json.loads((Path(__file__).resolve().parent / "models_data" / "ranker_v2_constants.json").read_text())
COLUMNS: list[str] = _CONST["columns"]  # 9 audio features, key_sin, key_cos, mode, era
LINEAR = ["acousticness", "danceability", "energy", "instrumentalness", "liveness", "loudness", "speechiness",
          "tempo", "valence"]
GROUPS: dict[str, list[int]] = {}
for i, col in enumerate(COLUMNS):
    GROUPS.setdefault("key" if col.startswith("key_") else col, []).append(i)
FEATURE_NAMES = list(GROUPS)  # acousticness ... valence, key, mode, era

LEARNED_WEIGHTS = {k: float(v) for k, v in _CONST["learned_weights_audio_era"].items()}
UNKNOWN_YEAR = 1950          # far from any pop era: unknown-year tracks rank low, not neutral
DEFAULT_POPULARITY_BETA = 0.5
DEFAULT_PROFILE = "centroid"  # or "knn"
KNN_K = 2
DISLIKE_GAMMA = 0.5

_MEAN = np.array([_CONST["mean"][c] for c in COLUMNS])
_STD = np.array([_CONST["std"][c] if not c.startswith("key_") else 1.0 for c in COLUMNS])
_STD[_STD < 1e-9] = 1.0
_SCALED = np.array([not c.startswith("key_") for c in COLUMNS])


def vectorize(tracks: list[dict]) -> np.ndarray:
    rows = []
    for t in tracks:
        row = [float(t[f]) for f in LINEAR]
        k = t.get("key")
        row += [0.0, 0.0] if k is None or k < 0 else [math.sin(2 * math.pi * k / 12), math.cos(2 * math.pi * k / 12)]
        row.append(float(t["mode"]))
        row.append(float(t.get("era") or UNKNOWN_YEAR))
        rows.append(row)
    X = np.array(rows, dtype=float)
    return np.where(_SCALED, (X - _MEAN) / _STD, X)


def _weights(overrides: dict[str, float] | None) -> np.ndarray:
    """Learned weights, each multiplied by the vibe's slider value (sliders default to 1.0)."""
    overrides = overrides or {}
    return np.array([LEARNED_WEIGHTS[g] * float(overrides.get(g, 1.0)) for g in FEATURE_NAMES])


def _group_sq(X: np.ndarray, centre: np.ndarray) -> np.ndarray:
    D = (X - centre) ** 2
    return np.stack([D[:, GROUPS[g]].sum(1) for g in FEATURE_NAMES], axis=1)


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def score(profile_tracks: list[dict], candidates: list[dict], *, slider_weights: dict[str, float] | None = None,
          disliked_tracks: list[dict] | None = None, popularity_beta: float = DEFAULT_POPULARITY_BETA,
          profile: str = DEFAULT_PROFILE) -> tuple[np.ndarray, np.ndarray]:
    """Returns (score, closeness) per candidate; higher score = recommend first.

    profile_tracks = seeds (+ songs the user ranked #1-2). closeness is the vibe-only part
    (negative weighted distance), used for the match percentage and explanations.
    """
    w = _weights(slider_weights)
    Xp, Xc = vectorize(profile_tracks), vectorize(candidates)
    if profile == "knn":
        d = np.stack([np.sqrt(_group_sq(Xc, p) @ w) for p in Xp], axis=1)
        dist = np.sort(d, axis=1)[:, :min(KNN_K, len(Xp))].mean(1)
    else:
        dist = np.sqrt(_group_sq(Xc, Xp.mean(0)) @ w)
    closeness = -dist
    s = _z(closeness) + popularity_beta * _z(np.array([float(c.get("popularity") or 0) for c in candidates]))
    if disliked_tracks:
        Xd = vectorize(disliked_tracks)
        near_bad = -np.min(np.stack([np.sqrt(_group_sq(Xc, p) @ w) for p in Xd], axis=1), axis=1)
        s = s - DISLIKE_GAMMA * _z(near_bad)
    return s, closeness


def match_percent(closeness: np.ndarray, slider_weights: dict[str, float] | None = None) -> np.ndarray:
    """Map distance to 0-100 for display: 100 = identical to the profile, 0 = about as far as a
    track 3 standard deviations away on every weighted feature (an arbitrary but fixed scale)."""
    w = _weights(slider_weights)
    ref = math.sqrt(sum(w[i] * 9.0 * len(GROUPS[g]) for i, g in enumerate(FEATURE_NAMES)))
    return np.clip(100.0 * (1.0 + closeness / ref), 0.0, 100.0)


def explain(profile_tracks: list[dict], candidate: dict, slider_weights: dict[str, float] | None = None) -> str:
    """Name the closest-matching features and, if any, the one that differs most."""
    w = _weights(slider_weights)
    contrib = _group_sq(vectorize([candidate]), vectorize(profile_tracks).mean(0))[0] * w
    active = [(g, contrib[i]) for i, g in enumerate(FEATURE_NAMES) if w[i] > 0]
    if not active:
        return "matched using only de-emphasized features."
    close = [g for g, c in sorted(active, key=lambda x: x[1])[:2]]
    label = {"instrumentalness": "instrumental feel", "liveness": "live-performance feel",
             "speechiness": "spoken-word feel", "valence": "mood (valence)", "mode": "major/minor tonality",
             "era": "era"}
    text = "closely matches your vibe's " + " and ".join(label.get(g, g) for g in close)
    worst, worst_c = max(active, key=lambda x: x[1])
    if worst_c > 2.0 and worst not in close:
        text += f"; differs most in {label.get(worst, worst)}"
    if not candidate.get("era"):
        text += " (release year unknown)"
    elif worst == "era" and worst_c > 2.0:
        text += f" (released {candidate['era']})"
    return text + "."
