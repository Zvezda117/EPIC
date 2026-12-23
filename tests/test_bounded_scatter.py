import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)
from scatter import block_reference
from study import covariance, project


class ScatterTests(unittest.TestCase):
    def test_mean_and_dispersion_with_auto_removal(self):
        rng = np.random.default_rng(2)
        a = np.exp(1j * rng.uniform(-3, 3, (11, 7)))
        v = rng.normal(size=(24, 7, 2)) + 1j * rng.normal(size=(24, 7, 2))
        v[:, :2, 1] = 0
        mean, scale = block_reference(a, v, 4)
        ref = np.array([project(a, covariance(w)) for w in np.split(v, 4)])
        np.testing.assert_allclose(mean, project(a, covariance(v)), atol=1e-12)
        np.testing.assert_allclose(scale, np.std(ref, axis=0, ddof=1) / 2, atol=1e-12)
        for blocks in [1, 5]:
            with self.assertRaises(ValueError):
                block_reference(a, v, blocks)


if __name__ == "__main__":
    unittest.main()
