"""Model selection and validation for the segmentation.

The questions answered here, in order:
  1. Which algorithm / k looks best on internal metrics?            (compare_models)
  2. Is that "best" any better than what a single, structureless
     blob of the same shape would give?                              (null_test)
  3. If a partition is used anyway, is it reproducible?              (bootstrap_stability, holdout_agreement)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

SEED = 42
K_RANGE = range(2, 9)


def make_preprocessor() -> Pipeline:
    """Yeo-Johnson (fixes the skew of recency) then z-scores. Fit on training rows only."""
    return Pipeline([
        ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
        ("scale", StandardScaler()),
    ])


def fit_algorithm(name: str, k: int, Z: np.ndarray, seed: int = SEED):
    """Return (labels, fitted_object_or_None) for one algorithm."""
    if name == "kmeans":
        m = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        return m.labels_, m
    if name == "gmm_diag":
        m = GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=seed).fit(Z)
        return m.predict(Z), m
    if name == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z), None
    raise ValueError(name)


def compare_models(Z: np.ndarray, algorithms=("kmeans", "gmm_diag", "ward")) -> pd.DataFrame:
    rows = []
    for name in algorithms:
        for k in K_RANGE:
            labels, model = fit_algorithm(name, k, Z)
            row = {
                "algorithm": name, "k": k,
                "silhouette": silhouette_score(Z, labels),
                "calinski_harabasz": calinski_harabasz_score(Z, labels),
                "davies_bouldin": davies_bouldin_score(Z, labels),
                "smallest_cluster": int(np.bincount(labels).min()),
            }
            if name == "gmm_diag":
                row["bic"] = model.bic(Z)
            rows.append(row)
    return pd.DataFrame(rows)


def _best_silhouette_kmeans(Z: np.ndarray, seed: int) -> float:
    best = -1.0
    for k in K_RANGE:
        labels = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(Z)
        best = max(best, silhouette_score(Z, labels))
    return best


def null_test(Z: np.ndarray, n_sims: int = 200, seed: int = SEED) -> dict:
    """Parametric-bootstrap test of "no cluster structure".

    Null world: the data are one multivariate Gaussian with the same mean and
    covariance as the real (transformed) data. If the real best silhouette is
    not clearly above what such blobs produce, the clusters found are just a
    way of cutting a continuous cloud into pieces.
    """
    rng = np.random.default_rng(seed)
    mu, cov = Z.mean(axis=0), np.cov(Z, rowvar=False)
    real = _best_silhouette_kmeans(Z, seed)
    null = np.array([
        _best_silhouette_kmeans(rng.multivariate_normal(mu, cov, size=len(Z)), seed + i + 1)
        for i in range(n_sims)
    ])
    return {
        "real_best_silhouette": float(real),
        "null_mean": float(null.mean()),
        "null_p95": float(np.quantile(null, 0.95)),
        "null_max": float(null.max()),
        "p_value": float((1 + (null >= real).sum()) / (1 + n_sims)),
        "n_sims": n_sims,
        "null_values": null,
    }


def bootstrap_stability(X: pd.DataFrame, algorithm: str, k: int, n_boot: int = 100, seed: int = SEED) -> dict:
    """Refit on bootstrap resamples (preprocessing included) and compare with the full-data partition.

    ARI is computed on the customers that appear in the resample ("in-bag") by assigning
    them the resample-model's labels via nearest-centre / predict, so the two partitions
    cover the same rows. Typical reading: >0.8 stable, 0.6-0.8 so-so, <0.6 not reproducible.
    """
    rng = np.random.default_rng(seed)
    pre = make_preprocessor().fit(X)
    Z = pre.transform(X)
    ref_labels, _ = fit_algorithm(algorithm, k, Z, seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        pre_b = make_preprocessor().fit(X.iloc[idx])
        Zb = pre_b.transform(X.iloc[idx])
        _, model_b = fit_algorithm(algorithm, k, Zb, seed + b + 1)
        if model_b is None:
            raise ValueError("bootstrap stability needs a model with predict()")
        labels_b = model_b.predict(pre_b.transform(X))   # label every customer with the resample model
        aris.append(adjusted_rand_score(ref_labels, labels_b))
    aris = np.array(aris)
    return {"mean_ari": float(aris.mean()), "p05_ari": float(np.quantile(aris, 0.05)), "values": aris}


def holdout_agreement(X: pd.DataFrame, algorithm: str, k: int, n_splits: int = 50, seed: int = SEED) -> dict:
    """Train on 70%, label the other 30%, and compare with labels from a model trained on the *other*
    split. Both models are aligned on the held-out rows only; ARI says whether two independent
    samples of customers lead to the same grouping."""
    rng = np.random.default_rng(seed)
    aris = []
    for s in range(n_splits):
        perm = rng.permutation(len(X))
        a, b, test = perm[: int(.35 * len(X))], perm[int(.35 * len(X)): int(.70 * len(X))], perm[int(.70 * len(X)):]
        labs = []
        for part in (a, b):
            pre = make_preprocessor().fit(X.iloc[part])
            _, m = fit_algorithm(algorithm, k, pre.transform(X.iloc[part]), seed + s)
            labs.append(m.predict(pre.transform(X.iloc[test])))
        aris.append(adjusted_rand_score(labs[0], labs[1]))
    aris = np.array(aris)
    return {"mean_ari": float(aris.mean()), "p05_ari": float(np.quantile(aris, 0.05)), "values": aris}


def poisson_dispersion(counts: pd.Series) -> dict:
    """Variance / mean of a count. ~1 means the spread is what pure chance would give."""
    m, v = float(counts.mean()), float(counts.var(ddof=1))
    n = len(counts)
    stat = (n - 1) * v / m                       # chi-square(n-1) under Poisson
    from scipy.stats import chi2
    return {"mean": m, "variance": v, "dispersion": v / m,
            "p_overdispersed": float(chi2.sf(stat, n - 1))}


warnings.filterwarnings("ignore", category=FutureWarning)
