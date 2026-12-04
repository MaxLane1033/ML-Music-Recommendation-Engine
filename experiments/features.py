"""Shared feature representation and preprocessing for every new ranking method.

Columns (in order):
  9 linear audio features  acousticness, danceability, energy, instrumentalness,
                           liveness, loudness (dB), speechiness, tempo (BPM), valence
  key_sin, key_cos         musical key as a point on the unit circle (2*pi*key/12),
                           so C (0) and B (11) are neighbours, not 11 apart.
                           Undetected key (-1) -> (0, 0), equidistant from every key.
  mode                     1 = major, 0 = minor
  era                      release year from MusicBrainz (feature set "audio+era" only)

Preprocessing (the only *learned* part here; fit once on development data, reused
unchanged for the final test split):
  * z-scoring of the linear features, mode and era, using the mean/std of the
    development distractor pools (a sample of ReccoBeats' catalogue that contains no
    playlist songs, so no relevance labels leak into the scaler).
  * era imputation: missing years are replaced with the median year of that same
    background sample.
  * key_sin / key_cos are NOT z-scored: z-scoring each coordinate separately would
    distort the circle. They already have the right scale -- for two songs in random
    keys the expected squared difference is 2, exactly the same as for a standardized
    feature -- so key carries about one feature's worth of weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LINEAR = ["acousticness", "danceability", "energy", "instrumentalness", "liveness",
          "loudness", "speechiness", "tempo", "valence"]
FEATURE_SETS = {
    "audio": LINEAR + ["key_sin", "key_cos", "mode"],
    "audio+era": LINEAR + ["key_sin", "key_cos", "mode", "era"],
}
# Feature *groups* for per-feature weights: key's two coordinates share one weight.
def groups(feature_set: str) -> list[list[int]]:
    cols = FEATURE_SETS[feature_set]
    out, i = [], 0
    while i < len(cols):
        if cols[i] == "key_sin":
            out.append([i, i + 1])
            i += 2
        else:
            out.append([i])
            i += 1
    return out


def group_names(feature_set: str) -> list[str]:
    return [FEATURE_SETS[feature_set][g[0]].replace("key_sin", "key") for g in groups(feature_set)]


def raw_row(track: dict, feature_set: str) -> list[float]:
    row = [float(track[f]) for f in LINEAR]
    k = track.get("key")
    if k is None or k < 0:
        row += [0.0, 0.0]
    else:
        row += [math.sin(2 * math.pi * k / 12), math.cos(2 * math.pi * k / 12)]
    row.append(float(track["mode"]))
    if feature_set == "audio+era":
        row.append(float(track["era"]) if track.get("era") else float("nan"))
    return row


@dataclass
class Preprocessor:
    feature_set: str
    mean: np.ndarray
    std: np.ndarray
    era_median: float | None
    scaled: np.ndarray  # bool mask of columns that get z-scored

    @classmethod
    def fit(cls, background: list[dict], feature_set: str) -> "Preprocessor":
        X = np.array([raw_row(t, feature_set) for t in background], dtype=float)
        cols = FEATURE_SETS[feature_set]
        era_median = None
        if "era" in cols:
            j = cols.index("era")
            years = X[:, j][~np.isnan(X[:, j])]
            # No release years at all (only in a dry run without MusicBrainz) -> constant column, no effect.
            era_median = float(np.median(years)) if len(years) else 0.0
            X[np.isnan(X[:, j]), j] = era_median
        scaled = np.array([c not in ("key_sin", "key_cos") for c in cols])
        mean = np.where(scaled, X.mean(axis=0), 0.0)
        std = np.where(scaled, X.std(axis=0), 1.0)
        std[std < 1e-9] = 1.0
        return cls(feature_set, mean, std, era_median, scaled)

    def transform(self, tracks: list[dict]) -> np.ndarray:
        X = np.array([raw_row(t, self.feature_set) for t in tracks], dtype=float)
        cols = FEATURE_SETS[self.feature_set]
        if "era" in cols:
            j = cols.index("era")
            X[np.isnan(X[:, j]), j] = self.era_median
        return (X - self.mean) / self.std

    def describe(self) -> dict:
        cols = FEATURE_SETS[self.feature_set]
        return {"feature_set": self.feature_set, "columns": cols,
                "mean": dict(zip(cols, map(float, self.mean))), "std": dict(zip(cols, map(float, self.std))),
                "era_median_imputation": self.era_median}
