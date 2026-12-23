import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/python"), str(ROOT / "experiments/ascend/field_study")]


@unittest.skipUnless(
    os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda:"),
    "requires explicit CUDA device",
)
class FastTests(unittest.TestCase):
    def test_tiled_gridding_and_exact_dft(self):
        from bounded_cuda import CudaImager
        from bounded_window import design_window
        from field_imager import configure
        from field_kernel import directions, exact_field
        from models import project

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(53)
        xyz = rng.uniform(-1, 1, (27, 3)) * [0.43, 0.43, 0.13]
        xyz[:4] = xyz[0]
        ap = design_window(xyz)
        lm, _ = directions(64, 0.5, 45.0)
        for exact in (True, False):
            a = exact_field(xyz, lm) if exact else ap.response(lm)
            im = CudaImager(ap, device, exact_xyz=xyz if exact else None)
            for t in (1, 35, 129, 1025):
                v = (
                    rng.standard_normal((t, 27, 2))
                    + 1j * rng.standard_normal((t, 27, 2))
                ).astype("c8")
                v[:, :4, 1] = 0
                if t == 35:
                    v[:, :, 1] = 0
                x, y = v.astype(complex).transpose(2, 0, 1)
                ref = project(
                    a, [u.T @ w.conj() / t for u, w in ((x, x), (y, y), (x, y))]
                )
                got = im.image(v)
                for i in range(4):
                    n = np.linalg.norm(ref[:, i])
                    if n == 0:
                        np.testing.assert_array_equal(got[:, i], 0)
                    else:
                        self.assertLess(np.linalg.norm(got[:, i] - ref[:, i]) / n, 2e-5)
            with self.assertRaises(ValueError):
                im.image(v[:0])
            v[0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                im.image(v)


if __name__ == "__main__":
    unittest.main()
