"""Independent reference for the post-hoc gap predictions."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sunbeam"))
import background as bg
import injection as inj


class BackgroundTests(unittest.TestCase):
    def test_nearest_pixel_gain_includes_projection_and_generalized_solar_psf(self):
        rng = np.random.default_rng(1472)
        xyz = rng.normal(size=(11, 3))
        valid = np.array([1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1], bool)
        n = valid.sum()
        sun = np.exp(1j * rng.normal(size=11))
        b = valid * np.exp(1j * rng.normal(size=(4, 11)))
        pix = np.exp(1j * rng.normal(size=(4, 11)))
        w = bg.mask_matrix(xyz)
        gains = bg.response(b, pix, sun, valid, w)
        idx = inj.quadrants(xyz)
        np.testing.assert_array_equal(w, idx[:, None] != idx[None, :])
        for j in range(len(b)):
            solar = valid * sun.conj()
            mask = np.outer(valid, valid) & ~np.eye(len(sun), dtype=bool)

            def power(y, a, weight):
                cross = np.outer(y * a, (y * a).conj())
                return (cross * weight).sum().real / weight.sum()

            alpha = power(b[j], sun, mask)
            z = b[j] - (sun @ b[j]) / n * solar
            p = power(b[j], pix[j], mask)
            truth = {
                "raw": p,
                "null": power(z, pix[j], mask),
                "subtract": p - alpha * power(solar, pix[j], mask),
                "quadrant": power(b[j], pix[j], mask * w)
                - alpha * power(solar, pix[j], mask * w),
            }
            for k, val in truth.items():
                self.assertAlmostEqual(gains[k][j], val, places=12)

    def test_empirical_cdf_excludes_original_coincidences_and_zero_from_mae(self):
        gap = np.array([0.01, 0.03, 0.07])
        grid = np.array([0.04, 0.05, 0.08])
        observed = {0.0: 0, 0.02: 2, 0.06: 3}
        rows, summary = bg.predict(gap, grid, observed)
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows[1]["plain"], 1 / 3)
        self.assertEqual(rows[1]["grid"], 0.0)
        self.assertAlmostEqual(rows[1]["actual"], 2 / 3)
        self.assertAlmostEqual(summary["mae"], 1 / 3)
        self.assertAlmostEqual(summary["grid_mae"], 0.5)
        self.assertAlmostEqual(summary["max_ae"], 1 / 3)
        self.assertAlmostEqual(summary["max_grid_ae"], 2 / 3)

    def test_direct_recheck_on_a_short_record(self):
        t = 1574481585.1157792
        rng = np.random.default_rng(213)
        xyz = rng.uniform(-8.0, 8.0, (15, 3))
        xyz -= xyz.mean(0)
        sun = inj.exact_field(xyz, inj.targets(t)[0][None])[0]
        v = rng.normal(size=(31, 15, 2)) + 1j * rng.normal(size=(31, 15, 2))
        v += sun.conj()[None, :, None] * np.array([1.7, 2.1])
        v[:, :2, 1] = 0
        ref = np.array([x.T @ x.conj() / len(x) for x in v.transpose(2, 0, 1)])
        trials, summary, _ = inj.experiment("EDA2", xyz, t, v, ref, 8)
        gaps, forecasts, metrics = bg.diagnose("EDA2", xyz, t, v, trials, 0.05)
        self.assertEqual(len(gaps), 8 * 4)
        self.assertEqual(len(forecasts), 10 * 4)
        self.assertEqual(len(metrics), 4)
        self.assertTrue(all(row["peak_error"] < 1e-10 for row in metrics))
        self.assertTrue(all(row["transfer_error"] < 1e-10 for row in metrics))
        for row in forecasts:
            want = next(
                r["rate"]
                for r in summary
                if r["method"] == row["method"] and r["fraction"] == row["fraction"]
            )
            self.assertEqual(row["actual"], want)


if __name__ == "__main__":
    unittest.main()
