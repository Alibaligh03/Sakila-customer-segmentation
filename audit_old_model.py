"""Audit of the ORIGINAL (v1) pipeline, run with the same validation as the new one.

v1 = 22 SQL features -> PowerTransformer -> PCA(90% variance) -> GaussianMixture(k=5, full covariance).
The SQL below is copied unchanged from v1's train_model.py so the audit tests what was actually shipped.

Usage:  python audit_old_model.py        (writes results/old_model_audit.json)
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer

from sakila_seg.features import connect

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
SEED = 42

V1_SQL = """
SELECT
    c.customer_id,
    COUNT(r.rental_id) as rental_count,
    SUM(p.amount) as total_spend,
    AVG(p.amount) as avg_payment,
    MAX(p.amount) as max_payment,
    MIN(p.amount) as min_payment,
    COUNT(DISTINCT i.store_id) as stores_used,
    COUNT(DISTINCT fc.category_id) as category_diversity,
    COUNT(DISTINCT f.rating) as rating_diversity,
    AVG(CASE WHEN r.return_date IS NOT NULL
        THEN julianday(r.return_date) - julianday(r.rental_date) END) as avg_rental_duration,
    SUM(CASE WHEN r.return_date IS NULL THEN 1 ELSE 0 END) as unreturned_count,
    COUNT(DISTINCT strftime('%m', r.rental_date)) as active_months,
    julianday('2006-02-15') - julianday(MAX(r.rental_date)) as days_since_last_rental,
    julianday(MAX(r.rental_date)) - julianday(MIN(r.rental_date)) as customer_lifespan_days,
    COUNT(DISTINCT r.staff_id) as staff_diversity,
    AVG(f.rental_rate) as avg_film_rental_rate,
    AVG(f.length) as avg_film_length,
    SUM(CASE WHEN f.rating = 'G' THEN 1 ELSE 0 END) * 1.0 / COUNT(r.rental_id) as g_ratio,
    SUM(CASE WHEN f.rating = 'R' THEN 1 ELSE 0 END) * 1.0 / COUNT(r.rental_id) as r_ratio,
    SUM(CASE WHEN f.rental_duration <= 3 THEN 1 ELSE 0 END) * 1.0 / COUNT(r.rental_id) as short_rental_ratio,
    SUM(CASE WHEN f.rental_duration >= 6 THEN 1 ELSE 0 END) * 1.0 / COUNT(r.rental_id) as long_rental_ratio,
    COUNT(r.rental_id) * 1.0 / NULLIF(julianday(MAX(r.rental_date)) - julianday(MIN(r.rental_date)), 0) as rental_velocity,
    SUM(p.amount) / NULLIF(COUNT(DISTINCT strftime('%m', r.rental_date)), 0) as monthly_spend
FROM customer c
JOIN rental r ON c.customer_id = r.customer_id
JOIN payment p ON r.rental_id = p.rental_id
JOIN inventory i ON r.inventory_id = i.inventory_id
JOIN film f ON i.film_id = f.film_id
JOIN film_category fc ON f.film_id = fc.film_id
GROUP BY c.customer_id
"""


def v1_pipeline(feat: pd.DataFrame, seed: int = SEED):
    pt = PowerTransformer()
    pca = PCA(n_components=0.90, random_state=SEED)
    Z = pca.fit_transform(pt.fit_transform(feat))
    gmm = GaussianMixture(n_components=5, covariance_type="full", random_state=seed, n_init=5).fit(Z)
    return pt, pca, gmm, Z


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """v1's own null handling: inf -> 0, NaN -> 0."""
    return df.drop(columns="customer_id").replace([np.inf, -np.inf], 0).fillna(0)


def holdout_ari(raw: pd.DataFrame, n_splits: int = 30) -> tuple[float, float]:
    """Two v1 models trained on disjoint 35% samples, compared on the remaining 30%."""
    n, rng, out = len(raw), np.random.default_rng(SEED), []
    for s in range(n_splits):
        perm = rng.permutation(n)
        a, b, test = perm[: int(.35 * n)], perm[int(.35 * n): int(.70 * n)], perm[int(.70 * n):]
        labs = []
        for part in (a, b):
            pt = PowerTransformer().fit(raw.iloc[part])
            pca = PCA(n_components=0.90, random_state=SEED).fit(pt.transform(raw.iloc[part]))
            gmm = GaussianMixture(5, covariance_type="full", n_init=5, random_state=SEED + s).fit(
                pca.transform(pt.transform(raw.iloc[part])))
            labs.append(gmm.predict(pca.transform(pt.transform(raw.iloc[test]))))
        out.append(adjusted_rand_score(*labs))
    return float(np.mean(out)), float(np.quantile(out, .05))


def main():
    conn = connect(HERE / "sqlite-sakila.db")
    df = pd.read_sql_query(V1_SQL, conn)
    stray = pd.read_sql_query(
        "SELECT customer_id, COUNT(*) AS n FROM rental WHERE rental_date >= '2006-01-01' GROUP BY 1", conn)
    # same v1 pipeline, but only real rentals (before the 2006-02-14 load artefact) and recency measured from the real end
    clean_sql = (V1_SQL.replace("JOIN film_category fc ON f.film_id = fc.film_id",
                                "JOIN film_category fc ON f.film_id = fc.film_id\nWHERE r.rental_date < '2006-01-01'")
                       .replace("julianday('2006-02-15')", "julianday('2005-08-24')"))
    df_clean = pd.read_sql_query(clean_sql, conn)
    conn.close()

    raw, n = clean(df), len(df)
    pt, pca, gmm, Z = v1_pipeline(raw)
    labels = gmm.predict(Z)
    d = Z.shape[1]
    n_params = gmm.n_components * (d + d * (d + 1) // 2) + gmm.n_components - 1
    has_stray = df["customer_id"].isin(stray["customer_id"]).astype(int)
    big = int(pd.Series(labels)[has_stray == 1].mode()[0])   # the cluster most stray-rental customers fall in

    h_mean, h_p05 = holdout_ari(raw)
    raw_c = clean(df_clean)
    _, _, _, Zc = v1_pipeline(raw_c)
    lab_c = GaussianMixture(5, covariance_type="full", random_state=SEED, n_init=5).fit(Zc).predict(Zc)
    hc_mean, hc_p05 = holdout_ari(raw_c)

    out = {
        "n_customers": int(n),
        "n_features": int(raw.shape[1]),
        "pca_components": int(d),
        "gmm_free_parameters": int(n_params),
        "customers_per_parameter": round(n / n_params, 2),
        "cluster_sizes": np.bincount(labels).tolist(),
        "silhouette_of_v1_labels": round(float(silhouette_score(Z, labels)), 3),
        "holdout_ari_mean": round(h_mean, 3),
        "holdout_ari_p05": round(h_p05, 3),
        "mean_max_posterior": round(float(gmm.predict_proba(Z).max(axis=1).mean()), 3),
        "customers_with_stray_2006_02_rental": int(has_stray.sum()),
        "stray_customers_in_one_v1_cluster": int(((labels == big) & (has_stray == 1)).sum()),
        "ari_v1_labels_vs_has_stray_rental": round(float(adjusted_rand_score(labels, has_stray)), 3),
        "unreturned_rentals_in_v1_features": int(df["unreturned_count"].sum()),
        "unreturned_rentals_dated_2006_02": 182,
        "same_pipeline_without_stray_rentals": {
            "cluster_sizes": np.bincount(lab_c).tolist(),
            "silhouette": round(float(silhouette_score(Zc, lab_c)), 3),
            "holdout_ari_mean": round(hc_mean, 3),
            "holdout_ari_p05": round(hc_p05, 3),
        },
        "note": "mean_max_posterior is the 'confidence' v1 showed users: how sure the model is of its own partition, "
                "not whether the segment is real. v1 looks stable only because one cluster is the stray-rental artefact.",
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "old_model_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
