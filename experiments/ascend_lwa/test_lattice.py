"""No archive or accelerator needed. Exercise both power samplers on a synthetic disk."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import fft

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lattice


class Disk:
    size = 64

    @classmethod
    def cells(cls):
        y, x = np.indices((cls.size, cls.size)) - cls.size // 2
        return np.flatnonzero((x / 26) ** 2 + (y / 29) ** 2 <= 1)


class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = lattice.design(Disk)
        cls.line = lattice.cyclic(cls.plan.u, cls.plan.v)

    def test_all_signed_lags(self):
        y, x = np.divmod(Disk.cells(), Disk.size)
        occupied = np.zeros((127, 127), bool)
        for i, j in zip(x, y):
            occupied[y - j + 63, x - i + 63] = True
        for plan in (self.plan, self.line):
            got = np.zeros_like(occupied)
            got[plan.v + 63, plan.u + 63] = True
            np.testing.assert_array_equal(got, occupied)
            self.assertEqual(occupied.sum(), len(np.unique(plan.residues)))

    def test_cross_hand_lag_phase(self):
        rng = np.random.default_rng(1800)
        y, x = np.divmod(Disk.cells(), Disk.size)
        values = rng.normal(size=(2, len(x))) + 1j * rng.normal(size=(2, len(x)))
        grid = np.zeros((2, 128, 128), complex)
        grid[:, y, x] = values
        a, b = fft.ifft2(grid, norm="forward")
        expected = fft.fft2(a * b.conj(), norm="forward")
        self.assertGreater(self.plan.shear, 0)
        for plan in (self.plan, self.line):
            if isinstance(plan, lattice.Cyclic):
                cells = np.zeros((2, 1, plan.length), complex)
                cells[:, 0, plan.indices(x, y)] = values
            else:
                cells = np.zeros((2, plan.side, plan.side), complex)
                cells[:, y, x] = values
            a, b = plan.fields(cells)
            got = plan.unfold(a * b.conj(), 128)
            residual = np.linalg.norm(got - expected) / np.linalg.norm(expected)
            self.assertLess(residual, 1e-11)


if __name__ == "__main__":
    unittest.main()
