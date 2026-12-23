import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))
from bounded_window import design_window, pair_metrics
from field_imager import FieldImager
from field_kernel import exact_field


class WindowTests(unittest.TestCase):
    xyz = np.array([[0, 0, 0], [0.13, -0.12, 0.1], [-0.9, 0.47, -0.06], [0.88, 1.5, 0]])

    def test_continuous_bounds_and_center(self):
        phi = np.arange(247)[:, None] * (2 * np.pi / 247)
        disk = (
            np.column_stack((np.sin(phi), np.cos(phi)))[:, None]
            * np.linspace(0, np.sqrt(0.5), 47)[None, :, None]
        )
        lm = disk.reshape(-1, 2)
        for kind in ("radial", "square", "kb", "kb_ls"):
            ap = design_window(self.xyz, kind)
            self.assertEqual(ap.weights.shape, (4, 25))
            np.testing.assert_allclose(ap.weights.sum(1), 1, atol=1e-13)
            np.testing.assert_allclose(ap.response(lm[:1]), 1, atol=1e-13)
            if kind in ("radial", "square"):
                self.assertLessEqual(np.max(ap.inverse(lm) ** 2), 6 + 1e-12)
                self.assertGreaterEqual(np.min(ap.inverse(lm) ** 2), 1 - 1e-12)
            with self.assertRaises(ValueError):
                ap.inverse(np.array([[0.71, 0]]))
            for invalid in ([[0.71, 0]], [[float("nan"), 0]], [0, 0], [[0, 0, 0]]):
                with self.assertRaises(ValueError):
                    ap.window(invalid)
        with self.assertRaises(ValueError):
            design_window(self.xyz, "square", budget=0.5)
        with self.assertRaises(ValueError):
            design_window(self.xyz + 50, "square")

    def test_ordered_pairs_complex_gain_and_noise(self):
        lm = np.array([[0.12, -0.2], [0.69, 0.1]])
        z = (
            design_window(self.xyz, "square").response(lm)
            * exact_field(self.xyz, lm).conj()
        )
        x, y = np.array([1, 1, 0, 1], bool), np.array([1, 0, 1, 0], bool)
        gain, err, noise = pair_metrics(z, x, y)
        pairs = np.stack(
            [
                z[:, a] * z[:, b].conj()
                for a in np.flatnonzero(x)
                for b in np.flatnonzero(y)
                if a != b
            ],
            axis=1,
        )
        np.testing.assert_allclose(gain, pairs.mean(1), atol=1e-13)
        np.testing.assert_allclose(
            err, np.sqrt(np.mean(abs(pairs - 1) ** 2, 1)), atol=1e-11
        )
        np.testing.assert_allclose(
            noise, np.sqrt(np.mean(abs(pairs) ** 2, 1)), atol=1e-13
        )
        with self.assertRaises(ValueError):
            pair_metrics(z, x, y & False)

    def test_budget_matched_kb(self):
        lm = np.sqrt(0.5) * np.array([[1.0, 0.0], [0.0, 1.0], [2**-0.5, 2**-0.5]])
        for kind in ("kb6", "kb6_ls"):
            ap = design_window(self.xyz, kind)
            self.assertAlmostEqual(max(ap.inverse(lm) ** 2), 6.0, places=9)
            np.testing.assert_allclose(ap.weights.sum(1), 1.0, atol=1e-13)

    def test_fft_and_missing_feed(self):
        ap = design_window(self.xyz, "square", edge=True)
        im = FieldImager(ap, "cpu")
        rng = np.random.default_rng(13)
        v = rng.normal(size=(17, 4, 2)) + 1j * rng.normal(size=(17, 4, 2))
        v[:, :, 1] = 0
        a = ap.response(im.lm)
        r = v[:, :, 0].T @ v[:, :, 0].conj() / len(v)
        np.fill_diagonal(r, 0)
        ref = ((a @ r) * a.conj()).sum(1).real
        got = im.image(v, block=5)
        self.assertLess(np.linalg.norm(got[:, 0] - ref) / np.linalg.norm(ref), 2e-5)
        np.testing.assert_array_equal(got[:, 1:], 0)


if __name__ == "__main__":
    unittest.main()
