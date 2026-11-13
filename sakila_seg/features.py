"""Customer features from the Sakila database.

One module, one SQL query, used by training, evaluation and the web app, so a
customer is always described the same way everywhere.

Design choices (each one fixes a problem in the first version of this project):

* Observation window. Sakila's rentals run from 2005-05-24 to 2005-08-23, plus a
  batch of 182 rentals that all carry the single timestamp 2006-02-14 15:16:03,
  all unreturned. They are a data-load artefact, not behaviour. Left in, they
  make "recency" bimodal and make "unreturned rentals" a proxy for the artefact.
  Everything is computed inside [WINDOW_START, WINDOW_END).
* Recency is measured from AS_OF (the day after the last real rental). The old code used a
  hard-coded date from the artefact batch, which made recency meaningless.
* Features are chosen to be as uncorrelated as possible. Total spend is not used
  (it is frequency x average payment); the number of distinct genres is replaced
  by a normalised entropy (the distinct count grows with the number of rentals).
* Null handling: a ratio over zero rows is NULL and is kept as NaN, never
  silently turned into 0.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_START = "2005-05-01"
WINDOW_END = "2005-09-01"          # exclusive upper bound of the rentals that are used
AS_OF = "2005-08-24"               # "today" for recency: the day after the last real rental (2005-08-23)

# Features used for clustering (order matters: it is the column order of the model input).
MODEL_FEATURES = [
    "rental_count",        # frequency
    "recency_days",        # days from last rental to AS_OF
    "avg_film_rate",       # price tier of the films chosen (the film's rental_rate, $)
    "mature_share",        # share of rentals rated R or NC-17
    "late_return_share",   # share of returned rentals kept longer than the film's rental period
]

# Shown to people, not used to cluster. Reasons they are excluded from the model:
#   total_spend      = frequency x payment, so it would count frequency twice
#   avg_payment      = film price + late fee, so it duplicates avg_film_rate and late_return_share
#   tenure_days      = almost constant (everyone rents through the whole window)
#   genre_entropy / distinct_genres = grow with the number of rentals (sampling bias, r=0.49 with frequency)
PROFILE_ONLY = ["total_spend", "avg_payment", "tenure_days", "genre_entropy", "distinct_genres", "top_genre"]

LABELS = {
    "rental_count": "Rentals",
    "avg_film_rate": "Avg film price ($)",
    "avg_payment": "Avg payment incl. late fees ($)",
    "recency_days": "Days since last rental",
    "tenure_days": "Days since first rental",
    "genre_entropy": "Genre breadth (0-1)",
    "mature_share": "Share rated R / NC-17",
    "late_return_share": "Share returned late",
    "total_spend": "Total spend ($)",
    "distinct_genres": "Distinct genres",
}

_BASE_SQL = """
WITH rental_rows AS (
    SELECT
        r.rental_id,
        r.customer_id,
        r.rental_date,
        r.return_date,
        f.rating,
        f.rental_duration,
        f.rental_rate,
        fc.category_id,
        cat.name AS category,
        COALESCE(pay.paid, 0) AS paid
    FROM rental r
    JOIN inventory i       ON i.inventory_id = r.inventory_id
    JOIN film f            ON f.film_id = i.film_id
    JOIN film_category fc  ON fc.film_id = f.film_id      -- one category per film in Sakila (checked in tests)
    JOIN category cat      ON cat.category_id = fc.category_id
    LEFT JOIN (SELECT rental_id, SUM(amount) AS paid FROM payment GROUP BY rental_id) pay
           ON pay.rental_id = r.rental_id                -- one pre-aggregated pass; payment.rental_id has no index
    WHERE r.rental_date >= :window_start AND r.rental_date < :window_end
      AND (:customer_id IS NULL OR r.customer_id = :customer_id)
)
SELECT * FROM rental_rows
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open the database read-only so no script here can modify it."""
    p = Path(db_path).resolve()
    return sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)


def load_rentals(conn: sqlite3.Connection, customer_id: int | None = None) -> pd.DataFrame:
    df = pd.read_sql_query(
        _BASE_SQL, conn,
        params={"window_start": WINDOW_START, "window_end": WINDOW_END, "customer_id": customer_id},
        parse_dates=["rental_date", "return_date"],
    )
    return df


def _entropy01(counts: pd.Series, k: int) -> float:
    p = counts.to_numpy(dtype=float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(k))


def build_features(rentals: pd.DataFrame, n_genres: int = 16) -> pd.DataFrame:
    """One row per customer, indexed by customer_id."""
    if rentals.empty:
        return pd.DataFrame(columns=MODEL_FEATURES + PROFILE_ONLY)
    end = pd.Timestamp(AS_OF)
    g = rentals.groupby("customer_id")

    out = pd.DataFrame({
        "rental_count": g.size(),
        "total_spend": g["paid"].sum(),
    })
    out["avg_payment"] = out["total_spend"] / out["rental_count"]
    out["avg_film_rate"] = g["rental_rate"].mean()
    out["recency_days"] = (end - g["rental_date"].max()).dt.total_seconds() / 86400
    out["tenure_days"] = (end - g["rental_date"].min()).dt.total_seconds() / 86400

    genre_counts = rentals.groupby(["customer_id", "category"]).size().unstack(fill_value=0)
    out["genre_entropy"] = genre_counts.apply(lambda row: _entropy01(row, n_genres), axis=1)
    out["distinct_genres"] = (genre_counts > 0).sum(axis=1)
    out["top_genre"] = genre_counts.idxmax(axis=1)

    out["mature_share"] = g["rating"].apply(lambda s: s.isin(["R", "NC-17"]).mean())

    returned = rentals[rentals["return_date"].notna()].copy()
    returned["days_out"] = (returned["return_date"] - returned["rental_date"]).dt.total_seconds() / 86400
    returned["late"] = returned["days_out"] > returned["rental_duration"]
    out["late_return_share"] = returned.groupby("customer_id")["late"].mean()   # NaN if nothing returned

    out.index.name = "customer_id"
    return out[MODEL_FEATURES + PROFILE_ONLY]


def load_features(db_path: str | Path) -> pd.DataFrame:
    conn = connect(db_path)
    try:
        return build_features(load_rentals(conn))
    finally:
        conn.close()


def customer_info(conn: sqlite3.Connection, customer_id: int) -> dict | None:
    row = conn.execute(
        "SELECT customer_id, first_name || ' ' || last_name, email FROM customer WHERE customer_id = ?",
        (customer_id,),
    ).fetchone()
    return None if row is None else {"customer_id": row[0], "name": row[1], "email": row[2]}
