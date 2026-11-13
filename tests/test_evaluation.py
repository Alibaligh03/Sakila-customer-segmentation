import unittest

import numpy as np
import pandas as pd

from sakila_seg import evaluation as E


def blobs(k, n_per=150, sep=6.0, d=4, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, sep, size=(k, d))
    return pd.DataFrame(np.vstack([rng.normal(c, 1.0, size=(n_per, d)) for c in centres]),
                        columns=[f"f{i}" for i in range(d)])


class PositiveAndNegativeControls(unittest.TestCase):
    """The evidence gate must say yes when clusters exist and no when they do not.
    Without this, 'Sakila has no clusters' could just mean the test cannot see any."""

    def test_detects_planted_clusters(self):
        X = blobs(3)
        Z = E.make_preprocessor().fit_transform(X)
        self.assertLess(E.null_test(Z, n_sims=30)["p_value"], 0.05)
        self.assertGreater(E.holdout_agreement(X, "kmeans", 3, n_splits=8)["mean_ari"], 0.9)
        self.assertGreater(E.bootstrap_stability(X, "kmeans", 3, n_boot=8)["mean_ari"], 0.9)

    def test_does_not_invent_clusters_in_a_single_blob(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
        Z = E.make_preprocessor().fit_transform(X)
        self.assertGreater(E.null_test(Z, n_sims=30)["p_value"], 0.05)
        self.assertLess(E.holdout_agreement(X, "kmeans", 3, n_splits=8)["mean_ari"], 0.6)

    def test_poisson_dispersion(self):
        s = pd.Series(np.random.default_rng(2).poisson(26, 2000))
        self.assertAlmostEqual(E.poisson_dispersion(s)["dispersion"], 1.0, delta=0.1)
        over = pd.Series(np.random.default_rng(2).negative_binomial(5, 0.16, 2000))
        self.assertGreater(E.poisson_dispersion(over)["dispersion"], 2.0)
        self.assertLess(E.poisson_dispersion(over)["p_overdispersed"], 0.001)


if __name__ == "__main__":
    unittest.main()
