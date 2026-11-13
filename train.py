"""Build everything the app needs and the evidence behind the design.

    python train.py              full run (about 3-5 minutes)
    python train.py --quick      fewer simulations, for a smoke test

Writes
    model/segments.json          frozen reference population + tier cut-offs (used by app.py)
    results/evidence.json        all validation numbers
    results/model_comparison.csv internal metrics for every algorithm / k
    results/fig_*.png            the figures used in the README
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sakila_seg.evaluation import (K_RANGE, bootstrap_stability, compare_models, holdout_agreement,
                                   make_preprocessor, null_test, poisson_dispersion)
from sakila_seg.features import MODEL_FEATURES, load_features
from sakila_seg.segments import fit_reference, save_reference

HERE = Path(__file__).resolve().parent
RES, MODEL = HERE / "results", HERE / "model"
RES.mkdir(exist_ok=True)
MODEL.mkdir(exist_ok=True)


def main(quick: bool):
    n_null, n_boot, n_split = (30, 15, 10) if quick else (200, 100, 50)
    feats = load_features(HERE / "sqlite-sakila.db")
    X = feats[MODEL_FEATURES]
    assert not X.isna().any().any(), "unexpected missing values in model features"
    print(f"{len(X)} customers, features: {MODEL_FEATURES}")

    Z = make_preprocessor().fit_transform(X)

    print("1/4 comparing algorithms and k ...")
    cmp_ = compare_models(Z)
    cmp_.to_csv(RES / "model_comparison.csv", index=False)

    print(f"2/4 null test ({n_null} simulated structureless datasets) ...")
    nt = null_test(Z, n_sims=n_null)
    null_vals = nt.pop("null_values")

    print(f"3/4 stability for k = 2..6 ({n_boot} bootstraps, {n_split} hold-out splits) ...")
    stab = {}
    for k in range(2, 7):
        b = bootstrap_stability(X, "kmeans", k, n_boot=n_boot)
        h = holdout_agreement(X, "kmeans", k, n_splits=n_split)
        stab[k] = {"bootstrap_mean_ari": b["mean_ari"], "bootstrap_p05_ari": b["p05_ari"],
                   "holdout_mean_ari": h["mean_ari"], "holdout_p05_ari": h["p05_ari"]}
        print(f"   k={k}: bootstrap ARI {b['mean_ari']:.2f}, hold-out ARI {h['mean_ari']:.2f}")

    bic = {ct: {k: round(float(GaussianMixture(k, covariance_type=ct, n_init=5, random_state=42).fit(Z).bic(Z)), 1)
                for k in range(1, 5)} for ct in ("diag", "full")}      # k=1 included: is one blob preferred?
    disp = poisson_dispersion(X["rental_count"])
    km = cmp_[cmp_.algorithm == "kmeans"]
    verdict_clusters = bool(nt["p_value"] < 0.05 and max(v["holdout_mean_ari"] for v in stab.values()) >= 0.6)
    evidence = {
        "n_customers": int(len(X)), "features": MODEL_FEATURES,
        "best_kmeans_silhouette_by_k": {int(r.k): round(r.silhouette, 3) for r in km.itertuples()},
        "null_test": nt, "stability_kmeans": {str(k): v for k, v in stab.items()},
        "rental_count_vs_poisson": disp, "gmm_bic_k1_to_k4": bic,
        "natural_clusters_supported": verdict_clusters,
        "decision_rule": "clusters are used only if null-test p < 0.05 AND hold-out ARI >= 0.6 for some k",
    }
    (RES / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    print("4/4 figures and reference ...")
    # figure 1: silhouette by k against the structureless-data band
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhspan(np.quantile(null_vals, .05), np.quantile(null_vals, .95), color="#cbd5e1", alpha=.7,
               label="structureless data (5-95%)")
    ax.plot(km.k, km.silhouette, "o-", color="#4f46e5", label="Sakila customers (K-Means)")
    ax.set_xlabel("number of clusters k"); ax.set_ylabel("silhouette (0 = none, 1 = perfect)")
    ax.set_ylim(0, 0.5); ax.set_xticks(list(km.k))
    ax.set_title("Clusters are no better than chance"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "fig_silhouette_vs_null.png", dpi=150); plt.close(fig)

    # figure 2: hold-out reproducibility, new features vs the original v1 pipeline
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ks = sorted(stab)
    ax.plot(ks, [stab[k]["holdout_mean_ari"] for k in ks], "o-", color="#4f46e5", label="v2 features, K-Means")
    audit = RES / "old_model_audit.json"
    if audit.exists():
        a = json.loads(audit.read_text())
        ax.axhline(a["holdout_ari_mean"], color="#ef4444", ls="--", label="v1 as shipped (k=5)")
        ax.axhline(a["same_pipeline_without_stray_rentals"]["holdout_ari_mean"], color="#f59e0b", ls=":",
                   label="v1 pipeline, artifact rentals removed")
    ax.axhline(0.6, color="#94a3b8", lw=.8); ax.text(ks[-1], 0.61, "0.6 = rule-of-thumb threshold",
                                                      ha="right", fontsize=7, color="#64748b")
    ax.set_ylim(0, 1); ax.set_xticks(ks); ax.set_xlabel("number of clusters k"); ax.set_ylabel("hold-out ARI (1 = identical)")
    ax.set_title("Do two independent samples of customers agree?"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "fig_holdout_agreement.png", dpi=150); plt.close(fig)

    ref = fit_reference(feats)
    save_reference(ref, MODEL / "segments.json")
    print("done. natural clusters supported:", verdict_clusters)
    print(json.dumps({k: evidence[k] for k in ("null_test", "rental_count_vs_poisson")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
