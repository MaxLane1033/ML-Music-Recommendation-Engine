"""Ranking methods compared in the experiments. Every method returns one score per
candidate (higher = recommend first); evaluation code turns scores into rankings.

What is learned / tuned / fixed, per method:
  current_app_scoring   FIXED rules: the app's own code (app/recommender.py) -- min-max
                        normalization by documented bounds, centroid = mean of inputs,
                        hand-set weights (mode 0.25, genre 0.25, others 1.0), circular key.
  current_app_pipeline  the app's selection procedure around that scoring: keep the
                        more popular half of the pool, rank by audio only, re-rank the top
                        15 with era/genre (what /generate does, minus language filtering,
                        which already happened when the pool was built).
  centroid              mean of the inputs in the shared standardized space (control: same
                        single-profile idea as the app, but the new methods' preprocessing).
  knn                   no training; k (how many nearest inputs to average) TUNED on dev.
  cosine                no training; k TUNED on dev.
  kmeans                cluster centres FIT on the input songs (unsupervised, per playlist);
                        number of clusters TUNED on dev.
  gmm                   mixture density FIT on the input songs; components / covariance
                        type / regularization TUNED on dev.
  learned_weights       nonnegative per-feature weights LEARNED on dev episodes with a
                        pairwise ranking loss; regularization strength TUNED by nested CV.
  popularity            extra baseline: ReccoBeats' popularity number, ignores the vibe.
  The shared z-scaling (experiments/features.py) is LEARNED preprocessing, fit on dev data.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import recommender  # noqa: E402  (the live app's own ranking code, used unchanged)

# ------------------------------------------------------------------ current implementation

APP_POPULARITY_FRACTION = recommender.DEFAULT_POPULARITY_FRACTION  # 0.5
APP_SHORTLIST = 15  # GENRE_ERA_SHORTLIST_SIZE in app/routers/vibes.py
APP_RECS = 5


def _app_dict(t: dict, with_era: bool, with_genre: bool | None = None) -> dict:
    """Feature dict in the app's format. Omitting era/genre makes the app skip that term,
    exactly as it does in production when MusicBrainz has no data."""
    with_genre = with_era if with_genre is None else with_genre
    d = {k: t[k] for k in recommender.LINEAR_FEATURES + ["key", "mode"]}
    if with_era:
        d["era"] = t.get("era")
    if with_genre:
        d["genre_tags"] = t.get("genre_tags") or {}
    return d


def current_app_scoring(inputs: list[dict], cands: list[dict], era: bool = True, genre: bool = True) -> np.ndarray:
    weights = dict(recommender.DEFAULT_WEIGHTS)
    centroid = recommender.build_centroid([_app_dict(t, era, genre) for t in inputs])
    return -np.array([recommender.weighted_distance(centroid, _app_dict(c, era, genre), weights) for c in cands])


def current_app_pipeline(inputs: list[dict], cands: list[dict]) -> np.ndarray:
    """Reproduces the order /generate would produce over this pool (see module docstring).
    Items the popularity filter drops are placed after everything else."""
    n = len(cands)
    weights = dict(recommender.DEFAULT_WEIGHTS)
    centroid = recommender.build_centroid([_app_dict(t, True) for t in inputs])
    pool_size = max(APP_RECS, round(n * APP_POPULARITY_FRACTION))
    by_pop = sorted(range(n), key=lambda i: -cands[i].get("popularity", 0))
    popular, dropped = by_pop[:pool_size], by_pop[pool_size:]
    audio_only = {i: recommender.weighted_distance(centroid, _app_dict(cands[i], False), weights) for i in range(n)}
    provisional = sorted(popular, key=lambda i: audio_only[i])
    shortlist, rest = provisional[:APP_SHORTLIST], provisional[APP_SHORTLIST:]
    final = sorted(shortlist, key=lambda i: recommender.weighted_distance(centroid, _app_dict(cands[i], True), weights))
    order = final + rest + sorted(dropped, key=lambda i: audio_only[i])
    scores = np.empty(n)
    scores[order] = -np.arange(n, dtype=float)
    return scores


def popularity(cands: list[dict]) -> np.ndarray:
    return np.array([float(c.get("popularity", 0)) for c in cands])


# ------------------------------------------------------------------ new methods (standardized space)

def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def centroid(Xin: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    return -np.sqrt(((Xc - Xin.mean(0)) ** 2).sum(1))


def knn(Xin: np.ndarray, Xc: np.ndarray, k: int) -> np.ndarray:
    """Average Euclidean distance to the k closest input songs (negated)."""
    D = np.sqrt(_sq_dists(Xc, Xin))
    k = min(k, Xin.shape[0])
    return -np.sort(D, axis=1)[:, :k].mean(1)


def cosine(Xin: np.ndarray, Xc: np.ndarray, k: int) -> np.ndarray:
    """Mean of the k highest cosine similarities to individual input songs.

    Vectors are the standardized features, i.e. already centred on the catalogue average,
    so cosine compares the *direction* in which a song deviates from a typical song
    ("more danceable, quieter, minor") and ignores how far it deviates. Without that
    centring every vector would point the same way (all-positive features) and cosine
    would barely discriminate.
    """
    def unit(X):
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(n < 1e-12, 1.0, n)
    S = unit(Xc) @ unit(Xin).T
    k = min(k, Xin.shape[0])
    return -np.sort(-S, axis=1)[:, :k].mean(1)


def kmeans(Xin: np.ndarray, Xc: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    """Distance to the nearest of `n_clusters` sub-profile centres (negated). 1 cluster == centroid."""
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Xin)
    return -np.sqrt(_sq_dists(Xc, km.cluster_centers_)).min(1)


def gmm(Xin: np.ndarray, Xc: np.ndarray, n_components: int, covariance_type: str, reg_covar: float,
        seed: int) -> tuple[np.ndarray, dict]:
    """Log density under a small regularized Gaussian mixture fit on the input songs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                                reg_covar=reg_covar, n_init=3, max_iter=500, random_state=seed).fit(Xin)
    info = {"converged": bool(model.converged_),
            "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
            "weights": [round(float(x), 3) for x in model.weights_]}
    return model.score_samples(Xc), info


def weighted_centroid(Xin: np.ndarray, Xc: np.ndarray, w: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    return -np.sqrt(_group_sq_diffs(Xc, Xin.mean(0), groups) @ w)


def _group_sq_diffs(X: np.ndarray, c: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    D = (X - c) ** 2
    return np.stack([D[:, g].sum(1) for g in groups], axis=1)


def learn_weights(episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]], groups: list[list[int]],
                  lam: float) -> np.ndarray:
    """Learn nonnegative per-feature-group weights for the centroid distance.

    episodes: (inputs, held-out playlist songs, distractors) in standardized space.
    Loss: for every (held-out, distractor) pair, logistic loss on "held-out song scores
    higher", averaged per episode, plus lam * ||w - 1||^2 shrinking toward equal weights.
    Score = -sum_g w_g * squaredDiff_g, so the loss is convex in w (bounded below by 0).
    """
    A_list = []
    for Xin, Xpos, Xneg in episodes:
        c = Xin.mean(0)
        Dp, Dn = _group_sq_diffs(Xpos, c, groups), _group_sq_diffs(Xneg, c, groups)
        A_list.append((Dp[:, None, :] - Dn[None, :, :]).reshape(-1, len(groups)))

    def objective(w):
        loss, grad = 0.0, np.zeros_like(w)
        for A in A_list:
            z = A @ w
            loss += np.logaddexp(0, z).mean()
            grad += (A * (1 / (1 + np.exp(-z)))[:, None]).mean(0)
        loss /= len(A_list)
        grad /= len(A_list)
        return loss + lam * ((w - 1) ** 2).sum(), grad + 2 * lam * (w - 1)

    res = minimize(objective, np.ones(len(groups)), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * len(groups))
    return res.x
