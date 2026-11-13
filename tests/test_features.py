import sqlite3
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sakila_seg import features as F

DB = Path(__file__).resolve().parent.parent / "sqlite-sakila.db"


def _rentals(rows):
    df = pd.DataFrame(rows, columns=["customer_id", "rental_date", "return_date", "rating", "rental_duration",
                                     "rental_rate", "category", "paid"])
    df["rental_date"] = pd.to_datetime(df["rental_date"])
    df["return_date"] = pd.to_datetime(df["return_date"])
    return df


class SyntheticFeatureTests(unittest.TestCase):
    def setUp(self):
        # customer 1: two Action rentals, one returned late (6 days out, 5 allowed), one on time, one R film
        # customer 2: a single rental that was never returned
        self.r = _rentals([
            (1, "2005-08-20 10:00", "2005-08-26 10:00", "R", 5, 4.99, "Action", 4.99 + 1.0),
            (1, "2005-08-22 10:00", "2005-08-24 10:00", "PG", 5, 0.99, "Action", 0.99),
            (2, "2005-08-23 10:00", None, "G", 3, 2.99, "Drama", 2.99),
        ])
        self.f = F.build_features(self.r)

    def test_counts_and_money(self):
        self.assertEqual(self.f.loc[1, "rental_count"], 2)
        self.assertAlmostEqual(self.f.loc[1, "total_spend"], 6.98)
        self.assertAlmostEqual(self.f.loc[1, "avg_film_rate"], (4.99 + 0.99) / 2)

    def test_recency_uses_as_of_not_a_hardcoded_later_date(self):
        # last rental 2005-08-22 10:00, as-of 2005-08-24 00:00  -> 38 hours
        self.assertAlmostEqual(self.f.loc[1, "recency_days"], 38 / 24)

    def test_late_share_and_mature_share(self):
        self.assertAlmostEqual(self.f.loc[1, "late_return_share"], 0.5)   # 6d > 5d late, 2d <= 5d on time
        self.assertAlmostEqual(self.f.loc[1, "mature_share"], 0.5)

    def test_missing_ratio_stays_nan_not_zero(self):
        self.assertTrue(np.isnan(self.f.loc[2, "late_return_share"]))     # nothing returned -> unknown, not 0 %

    def test_entropy_bounds(self):
        self.assertAlmostEqual(self.f.loc[1, "genre_entropy"], 0.0)       # one genre only
        even = _rentals([(3, "2005-08-01 10:00", "2005-08-02 10:00", "G", 5, 1, g, 1) for g in
                         ["Action", "Animation", "Children", "Classics"]])
        self.assertAlmostEqual(F.build_features(even, n_genres=4).loc[3, "genre_entropy"], 1.0)

    def test_empty_input(self):
        self.assertTrue(F.build_features(self.r.iloc[0:0]).empty)


@unittest.skipUnless(DB.exists(), "sqlite-sakila.db not present")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = F.connect(DB)
        cls.rentals = F.load_rentals(cls.conn)
        cls.feats = F.build_features(cls.rentals)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_stray_load_batch_excluded(self):
        self.assertLess(self.rentals["rental_date"].max(), pd.Timestamp("2005-09-01"))
        total = self.conn.execute("SELECT COUNT(*) FROM rental").fetchone()[0]
        stray = self.conn.execute("SELECT COUNT(*) FROM rental WHERE rental_date >= '2006-01-01'").fetchone()[0]
        self.assertEqual(stray, 182)
        self.assertEqual(int(self.feats["rental_count"].sum()), total - stray)

    def test_joins_do_not_duplicate_rentals(self):
        self.assertTrue(self.rentals["rental_id"].is_unique)
        one_cat = self.conn.execute(
            "SELECT MAX(c) FROM (SELECT COUNT(*) c FROM film_category GROUP BY film_id)").fetchone()[0]
        self.assertEqual(one_cat, 1)

    def test_money_reconciles_with_payment_table(self):
        paid = self.conn.execute("SELECT SUM(p.amount) FROM payment p JOIN rental r USING(rental_id) "
                                 "WHERE r.rental_date < '2005-09-01'").fetchone()[0]
        self.assertAlmostEqual(float(self.feats["total_spend"].sum()), paid, places=2)

    def test_everyone_present_no_missing_model_inputs(self):
        self.assertEqual(len(self.feats), 599)
        self.assertFalse(self.feats[F.MODEL_FEATURES].isna().any().any())
        self.assertTrue(self.feats["late_return_share"].between(0, 1).all())

    def test_single_customer_equals_batch_row(self):
        for cid in (1, 42, 599):
            one = F.build_features(F.load_rentals(self.conn, cid)).loc[cid]
            pd.testing.assert_series_equal(one[F.MODEL_FEATURES].astype(float), self.feats.loc[cid, F.MODEL_FEATURES],
                                           check_names=False)   # a one-row slice is object dtype (top_genre is text)

    def test_connection_is_read_only(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.conn.execute("DELETE FROM customer")


if __name__ == "__main__":
    unittest.main()
