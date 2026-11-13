import unittest
from pathlib import Path

import pandas as pd

from sakila_seg import features as F
from sakila_seg import segments as S

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "sqlite-sakila.db"
READY = (BASE / "model" / "segments.json").exists()
if READY:
    import app as A


@unittest.skipUnless(READY, "run train.py first")
class AppTests(unittest.TestCase):
    def setUp(self):
        self.c = A.app.test_client()

    def post(self, v):
        return self.c.post("/api/lookup", json={"customer_id": v})

    def test_valid_customer(self):
        r = self.post("1")
        d = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertIn(d["tier"], ("High value", "Mid value", "Low value"))
        self.assertEqual(len(d["metrics"]), 6)
        self.assertTrue(all(0 <= m["percentile"] <= 100 for m in d["metrics"]))
        self.assertNotIn("confidence", d)

    def test_bad_input(self):
        for bad in ("", "   ", "abc", "-3", "0", "1.5", "1; DROP TABLE customer"):
            self.assertEqual(self.post(bad).status_code, 400, bad)
        self.assertEqual(self.c.post("/api/lookup", data="not json").status_code, 400)

    def test_unknown_customer(self):
        self.assertEqual(self.post("99999").status_code, 404)

    def test_index_renders(self):
        r = self.c.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Customer lookup", r.data)

    def test_api_matches_batch_for_every_customer(self):
        feats = F.load_features(DB)
        for cid in feats.index:
            d = A.lookup_customer(int(cid))
            self.assertEqual(d["tier"], S.describe(A.REF, feats.loc[cid])["tier"], cid)

    def test_tiers_are_roughly_thirds(self):
        feats = F.load_features(DB)
        t = pd.Series([S.tier_of(A.REF, v) for v in feats["total_spend"]]).value_counts()
        self.assertTrue(t.between(190, 210).all(), t.to_dict())


if __name__ == "__main__":
    unittest.main()
