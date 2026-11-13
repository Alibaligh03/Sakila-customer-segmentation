import pathlib
import tempfile
import unittest

import pandas as pd

from sakila_seg import segments as S


def _frame():
    n = 9   # nine customers with spend 10..90 and constant values elsewhere
    return pd.DataFrame({
        "total_spend": [10.0 * (i + 1) for i in range(n)],
        "rental_count": [10 + i for i in range(n)],
        "recency_days": [1.0] * n, "avg_film_rate": [3.0] * n,
        "mature_share": [0.4] * n, "late_return_share": [0.5] * n,
    })


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.X = _frame()
        self.ref = S.fit_reference(self.X)

    def test_percentile_midrank(self):
        self.assertAlmostEqual(S.percentile(self.ref, "total_spend", 50.0), 100 * 4.5 / 9)
        self.assertAlmostEqual(S.percentile(self.ref, "total_spend", 5.0), 0.0)       # below everyone
        self.assertAlmostEqual(S.percentile(self.ref, "total_spend", 500.0), 100.0)   # above everyone

    def test_tiers_are_thirds_and_ordered(self):
        tiers = [S.tier_of(self.ref, v) for v in self.X["total_spend"]]
        self.assertEqual(tiers[0], "Low value")
        self.assertEqual(tiers[-1], "High value")
        self.assertEqual(tiers[4], "Mid value")
        self.assertTrue((pd.Series(tiers).value_counts() >= 2).all())

    def test_describe_is_deterministic_and_numbers_come_from_the_row(self):
        row = self.X.iloc[-1]
        a, b = S.describe(self.ref, row), S.describe(self.ref, row)
        self.assertEqual(a, b)
        self.assertIn("$90.00", a["summary"])
        self.assertIn("High value", a["summary"])
        self.assertTrue(any(t["feature"] == "rental_count" for t in a["traits"]))   # top of the range is tagged

    def test_wording_never_claims_100_percent_or_zero(self):
        top, bottom = S.describe(self.ref, self.X.iloc[-1]), S.describe(self.ref, self.X.iloc[0])
        self.assertNotIn("100%", top["summary"])
        self.assertIn("more than 9", top["summary"])                    # 9x %
        self.assertRegex(bottom["summary"], r"less than \d\d?% of customers")
        for t in top["traits"] + bottom["traits"]:
            self.assertNotIn("100%", t["text"]); self.assertNotIn(" 0%", t["text"])

    def test_unremarkable_customer_gets_no_trait(self):
        row = self.X.iloc[4]
        others = [t for t in S.describe(self.ref, row)["traits"] if t["feature"] != "rental_count"]
        self.assertEqual(others, [])

    def test_missing_value_is_an_error_not_a_zero(self):
        row = self.X.iloc[0].copy()
        row["late_return_share"] = float("nan")
        with self.assertRaises(ValueError):
            S.describe(self.ref, row)

    def test_round_trip_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "r.json"
            S.save_reference(self.ref, p)
            self.assertEqual(S.load_reference(p), self.ref)


if __name__ == "__main__":
    unittest.main()
