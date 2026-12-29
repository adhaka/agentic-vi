import unittest

import numpy as np
from numpy.testing import assert_allclose

from agentic_vi.vdp.budget import Budget, Denied
from research.task002.benchmark import target_backend
from research.task004.fisher import diagnose, moments
from research.task004.oracle import gaussian


class FisherTests(unittest.TestCase):
    def test_exact_match_and_nonzero_gradient_noise(self):
        e = np.array([[0.2, 1.2], [-0.5, 0.1], [1.4, -0.5]])
        r = moments(e, -e)
        for key in ("a", "b", "F_std", "T", "R"):
            assert_allclose(r[key], 0)
        self.assertNotEqual(r["vdp_T"], 0)

    def test_pair_products_and_signed_estimates(self):
        e = np.array([[1.0, 0.0], [1.0, 1.0]])
        r = np.array([[1.0, 3.0], [-2.0, 1.0]])
        out = moments(e, r - e)
        self.assertEqual(out["A"], r[0] @ r[1])
        self.assertEqual(out["B"], (e * r)[0] @ (e * r)[1])
        self.assertEqual(out["T"], -1)
        self.assertEqual(out["F_std"], 7.5)
        self.assertEqual(out["R"], 8.5)

    def test_correlated_gaussian_and_scale(self):
        cov = np.array([[1.0, 0.6], [0.6, 1.0]])
        x = gaussian(np.zeros(2), np.full(2, 0.8), np.zeros(2), cov)
        assert_allclose(x["T"], 0, atol=1e-28)
        assert_allclose([x["F_std"], x["R"], x["optimum_R"]], 0.72)
        y = gaussian(
            np.array([1.0, -2.0]), np.array([2.0, 0.5]), np.zeros(2), np.eye(2)
        )
        assert_allclose(y["a"], [-2.0, 1.0])
        assert_allclose(y["b"], [-3.0, 0.75])
        self.assertEqual(y["R"], 0)
        self.assertEqual(y["F_std"], 14.5625)

    def test_monte_carlo_identity_shift_affine_and_cost(self):
        mean = np.array([0.3, -0.2])
        cov = np.array([[1.0, 0.4], [0.4, 2.0]])
        mu, sd = np.array([0.0, 0.1]), np.array([0.8, 1.3])
        exact = gaussian(mu, sd, mean, cov)

        def sample(scale, offset):
            n = 16 * 4096
            backend = target_backend(mean * scale, cov * np.outer(scale, scale), offset)
            m = Budget(2 * n, 2, backend, {"check": 2 * n})
            out = diagnose(
                mu * scale,
                sd * scale,
                m.scope("check"),
                np.random.default_rng(42),
                batches=16,
                size=4096,
            )
            self.assertEqual(m.report()["used"], 2 * n)
            self.assertEqual(m.report()["g"], n)
            self.assertEqual(m.report()["h"], 0)
            return out

        base = sample(np.ones(2), 0.0)
        shifted = sample(np.array([0.5, 4.0]), 50.0)
        for k in ("F_std", "a", "b", "T", "R"):
            assert_allclose(base["mean"][k], shifted["mean"][k], atol=1e-13)
            assert_allclose(base["mean"][k], exact[k], atol=0.02)
        for key, batches in base["batches"].items():
            assert_allclose(base["se"][key], np.std(batches, ddof=1) / 4)

    def test_reject_bad_inputs_and_unaffordable_batch(self):
        with self.assertRaises(ValueError):
            moments([[1]], [[0]])
        with self.assertRaises(ValueError):
            moments([[1], [0]], [[0], [np.nan]])
        m = Budget(3, 1, None, {"check": 3})
        for scale, error in ((0, ValueError), (1, Denied)):
            with self.assertRaises(error):
                diagnose(
                    [0.0],
                    [scale],
                    m.scope("check"),
                    np.random.default_rng(1),
                    batches=2,
                    size=2,
                )
        self.assertEqual(m.report()["used"], 0)
