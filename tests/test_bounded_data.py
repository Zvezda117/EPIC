import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)
from prepare import channelize, published_covariance


class ReferenceTests(unittest.TestCase):
    def test_tone_and_partial_frame(self):
        t = np.arange(64)
        v = np.exp(2j * np.pi * 3 * t / 32)[:, None, None]
        y = channelize(v)
        self.assertEqual(y.shape, (2, 32, 1, 1))
        np.testing.assert_allclose(y[:, 19], np.sqrt(32), atol=1e-12)
        np.testing.assert_allclose(np.delete(y, 19, axis=1), 0, atol=2e-14)
        with self.assertRaises(ValueError):
            channelize(v[:-1])

    def test_fringe_gain_and_reversed_xy(self):
        i, j = np.triu_indices(3)
        v = np.array([[1 + 2j, 2j], [3 - 1j, -2 + 1j], [1, -3j]])
        gain = np.array([[1j, 2], [3, 0], [-1, 2 - 3j]])
        phase = np.exp(1j * np.linspace(-2, 2, len(i)))
        vis = np.stack(
            [v[i, a] * v[j, b].conj() for a, b in [(0, 0), (1, 1), (0, 1), (1, 0)]], 1
        )
        got = published_covariance(
            i, j, vis * phase[:, None], np.ones_like(vis.real), phase, gain
        )
        u = v.conj() * gain
        for p, (a, b) in enumerate([(0, 0), (1, 1), (0, 1)]):
            np.testing.assert_allclose(
                got[p], np.outer(u[:, a], u[:, b].conj()), atol=1e-12
            )


if __name__ == "__main__":
    unittest.main()
