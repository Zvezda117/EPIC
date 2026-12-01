"""Equal dense and compact grids with row collisions, repeated antennas and zero samples."""

from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/ascend"))
from compact_grid import CompactGrid
from dual_imager import moff


class CompactGridTest(unittest.TestCase):
    def test_stencils_and_integrated_self(self):
        rng = np.random.default_rng(188)
        size = 4
        ix = np.zeros((size * size, 4), dtype=np.int64)
        weight = np.zeros(ix.shape, np.float32)
        ix[0], weight[0] = [2, 2, 0, 1], [0.2, 0.3, 0, 0.8]
        ix[6], weight[6] = [1, 0, 0, 0], [0.2, 1.0, 0, 0]
        ix[9], weight[9] = [2, 0, 0, 0], [0.5, 0, 0, 0]
        aperture = np.zeros((3, size, size))
        for cell, row in enumerate(weight):
            for j, w in enumerate(row):
                aperture[ix[cell, j], cell // size, cell % size] += w
        a = (
            np.fft.fftshift(np.fft.ifft2(aperture, axes=(-2, -1)), axes=(-2, -1))
            * size**2
        )
        a = a.reshape(3, -1).T
        response = (
            torch.tensor(a.real, dtype=torch.float32),
            torch.tensor(a.imag, dtype=torch.float32),
        )
        plan = CompactGrid.from_footprint(ix, weight, size, "cpu")
        self.assertEqual(len(plan.rows), 3)
        for active in (0, 1, 3):
            v = rng.standard_normal((5, 3, 2, 2)).astype("f")
            v[:, active:] = 0
            real, imag = torch.tensor(v[..., 0]), torch.tensor(v[..., 1])
            direct = np.einsum("tac,ayx->tcyx", v[..., 0], aperture)
            np.testing.assert_allclose(
                plan.grid(real).numpy(), direct, rtol=1e-6, atol=1e-6
            )
            for remove_auto in (False, True):
                args = (
                    real,
                    imag,
                    torch.tensor(ix),
                    torch.tensor(weight),
                    response,
                    size,
                    remove_auto,
                )
                torch.testing.assert_close(
                    moff(*args), moff(*args, compact=plan), rtol=0, atol=0
                )
        empty = CompactGrid.from_footprint(ix, weight * 0, size, "cpu")
        self.assertEqual(torch.count_nonzero(empty.grid(real)).item(), 0)


if __name__ == "__main__":
    unittest.main()
