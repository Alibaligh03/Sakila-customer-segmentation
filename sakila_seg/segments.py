"""Rule-based customer tiers with fully computed explanations.

Why rules and not clusters: the validation in evaluation.py / results/ shows that Sakila customers do not
form natural groups (the best clustering is no better than a single blob, and it does not reproduce on
held-out customers). So the segment is defined by an explicit, auditable rule, and every sentence shown to
a user is generated from the customer's own numbers. Nothing here is a model that "discovers" anything.

Tier rule (value tier): total spend inside the observation window,
    High value : above the 2/3 quantile of all customers' spend
    Low value  : below the 1/3 quantile
    Mid value  : in between
Percentiles are always relative to the reference population, mid-rank convention.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .features import LABELS, MODEL_FEATURES

PERCENTILE_FEATURES = ["total_spend"] + MODEL_FEATURES
TAG_HIGH, TAG_LOW = 90.0, 10.0           # tag a trait when the customer is in the top / bottom 10 %
TIER_QUANTILES = (1 / 3, 2 / 3)


def fit_reference(X: pd.DataFrame) -> dict:
    """Freeze the reference population and the tier cut-offs."""
    lo, hi = np.quantile(X["total_spend"], TIER_QUANTILES)
    return {
        "n_customers": int(len(X)),
        "tier_rule": "total_spend: Low < P33.3 <= Mid <= P66.7 < High",
        "tier_cutoffs": {"low_below": float(lo), "high_above": float(hi)},
        "reference": {f: sorted(float(v) for v in X[f]) for f in PERCENTILE_FEATURES},
    }


def save_reference(ref: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(ref), encoding="utf-8")


def load_reference(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def percentile(ref: dict, feature: str, value: float) -> float:
    """Mid-rank percentile (0-100) of `value` within the reference population."""
    r = np.asarray(ref["reference"][feature])
    less = np.searchsorted(r, value, side="left")
    leq = np.searchsorted(r, value, side="right")
    return float(100.0 * (less + 0.5 * (leq - less)) / len(r))


def tier_of(ref: dict, total_spend: float) -> str:
    c = ref["tier_cutoffs"]
    if total_spend > c["high_above"]:
        return "High value"
    if total_spend < c["low_below"]:
        return "Low value"
    return "Mid value"


def fmt(feature: str, v: float) -> str:
    if feature in ("avg_film_rate", "total_spend", "avg_payment"):
        return f"${v:,.2f}"
    if feature in ("mature_share", "late_return_share"):
        return f"{100 * v:.0f}%"
    if feature in ("recency_days",):
        return f"{v:.1f} days"
    if feature == "rental_count":
        return f"{int(round(v))}"
    return f"{v:.2f}"


def _share(p: float) -> int:
    """Whole-number share for wording ("more than N% of customers"). Floored, so it is never overstated,
    and capped at 99: a customer cannot outrank 100 % of customers."""
    return max(1, min(99, math.floor(p)))


def describe(ref: dict, row: pd.Series) -> dict:
    """Tier, percentiles, unusual traits and a one-line summary for one customer. Pure function of the inputs."""
    if row[MODEL_FEATURES + ["total_spend"]].isna().any():
        missing = [f for f in MODEL_FEATURES + ["total_spend"] if pd.isna(row[f])]
        raise ValueError(f"cannot describe customer: missing {missing}")
    pct = {f: percentile(ref, f, float(row[f])) for f in PERCENTILE_FEATURES}
    tier = tier_of(ref, float(row["total_spend"]))

    traits = []
    for f in MODEL_FEATURES:
        p = pct[f]
        if p >= TAG_HIGH or p <= TAG_LOW:
            direction = "higher" if p >= TAG_HIGH else "lower"
            share = _share(p if p >= TAG_HIGH else 100 - p)
            traits.append({
                "feature": f, "label": LABELS[f], "value": fmt(f, float(row[f])), "percentile": round(p, 1),
                "text": f"{LABELS[f]}: {fmt(f, float(row[f]))}, {direction} than {share}% of customers",
            })

    sp = pct["total_spend"]
    rank = (f"more than {_share(sp)}% of customers" if sp >= 50 else f"less than {_share(100 - sp)}% of customers")
    summary = (f"{tier}: {fmt('total_spend', float(row['total_spend']))} spent on "
               f"{fmt('rental_count', float(row['rental_count']))} rentals, {rank}.")
    return {"tier": tier, "summary": summary, "percentiles": {k: round(v, 1) for k, v in pct.items()},
            "traits": traits}
