"""Finite support, phase correction and direct quadrature for the scale study."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/ascend_scale")
)
from filter_grid import (  # noqa: E402
    Reader,
    interpolate,
    mean_taper,
    phase_residual,
    residual_change,
)


class ScaleTest(unittest.TestCase):
    def test_edge_frequencies_and_padding(self):
        def polynomial(side):
            x, y = np.meshgrid(np.fft.fftfreq(side), np.fft.fftfreq(side))
            return np.sin(2 * np.pi * (63 * x - 62 * y)) + 0.1 * np.cos(
                2 * np.pi * 20 * y
            )

        for side in (128, 256, 512):
            np.testing.assert_allclose(
                interpolate(polynomial(128), side), polynomial(side), atol=2e-13
            )
        with self.assertRaises(ValueError):
            interpolate(np.zeros((2, 64, 64)), 128)

    def test_taper_by_explicit_evaluation(self):
        rng = np.random.default_rng(182)
        w = rng.normal(size=(3, 25)) + 1j * rng.normal(size=(3, 25))
        y, x = np.array([[0, 1, 57, 123], [0, 72, 18, 9]])
        east, north = np.meshgrid(np.arange(-2, 3), np.arange(2, -3, -1))
        phases = np.outer(x, east.ravel()) + np.outer(y, north.ravel())
        target = np.mean(abs(np.exp(2j * np.pi * phases / 128) @ w.T) ** 2, 1)
        np.testing.assert_allclose(mean_taper(w)[y, x], target, atol=1e-12)

    def test_first_and_second_against_direction_sum(self):
        # Evaluate the unshifted discrete Gaussian convolution at three output
        # directions by summation, independent of the FFT implementation.
        u = np.fft.fftfreq(128)
        x, y = np.meshgrid(u, u)
        moments = np.stack(
            [
                np.cos(2 * np.pi * (x + 3 * y)),
                np.sin(2 * np.pi * (2 * x - y)),
                np.cos(2 * np.pi * (3 * x - 2 * y)),
            ]
        )
        hands = moments[:, None] * np.array([1.0, -0.5])[None, :, None, None]
        w = np.zeros((3, 25))
        w[:, 12] = 1
        spacing = 0.5
        lm = np.array([[0, 0], [23, -5], [-31, 70]]) / (spacing * 256)
        reader = Reader(hands, spacing, w, np.ones(len(lm)), lm, 128)
        d = np.sqrt(np.maximum(1 - (x * x + y * y) / spacing**2, 0)) - 1
        lag = np.arange(-63, 64)
        for s in [1.25, 10]:
            first, second = reader.images(s)
            for i, (east, north) in enumerate(lm):

                def kernel(p):
                    phase = 2 * np.pi * np.outer(p * spacing - u, lag)
                    return np.cos(phase) @ np.exp(-0.5 * (lag * spacing / s) ** 2) / 128

                q = np.outer(kernel(north), kernel(east))
                delta = np.sqrt(1 - east * east - north * north) - 1 - d
                base = np.cos(2 * np.pi * spacing * (east + 3 * north))
                ref = base - np.sum(q * (moments[0] + delta * moments[1]))
                add = np.sum(q * (0.5 / s**2 + 2 * np.pi**2 * delta**2) * moments[2])
                np.testing.assert_allclose(first[i], [ref, -ref / 2], atol=1e-12)
                np.testing.assert_allclose(
                    second[i], [ref + add, -(ref + add) / 2], atol=1e-12
                )
        with self.assertRaises(ValueError):
            reader.images(0)

    def test_phase_slope_and_common_phase(self):
        x, y = np.meshgrid(np.fft.fftfreq(128) / 0.5, np.fft.fftfreq(128) / 0.5)
        d = np.sqrt(np.maximum(1 - x * x - y * y, 0)) - 1
        xyz = np.array([[0, 0, -0.1], [0, 0, 0.1]])
        v = np.exp(2j * np.pi * np.outer(d + 0.001, xyz[:, 2]))
        phase, mask = phase_residual(
            v * np.exp(2j * np.pi * x.ravel()[:, None]), xyz, 0.5
        )
        np.testing.assert_allclose(phase, 0.001, atol=1e-9)
        self.assertTrue(mask[64, 64] and not mask[0, 0])
        flat = xyz.copy()
        flat[:, 2] = 1.0
        np.testing.assert_array_equal(phase_residual(v, flat, 0.5)[0], 0)

    def test_reference_change_can_reverse_the_sign(self):
        exact = np.array([1.0, 0.0])
        goal = np.array([1.0, 0.1])
        out = residual_change(exact, goal, goal, exact)
        self.assertLess(out["filter_delta"], 0)
        self.assertGreater(out["total_delta"], 0)
        self.assertAlmostEqual(out["interaction"], 0.02)
        with self.assertRaises(ValueError):
            residual_change(exact, goal, goal, np.zeros(2))


if __name__ == "__main__":
    unittest.main()
