"""Cross-platform EPIC field-kernel checks without any Ascend-only dependencies."""

from pathlib import Path
import os
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/python"))
from field_kernel import design, directions, exact_field

try:
    import torch
except ImportError:
    torch = None


def explicit(ap, v, remove):
    # Sum all ordered antenna pairs using unshifted integer FFT addresses.
    lm, _ = directions(ap.size, ap.spacing, ap.radius_deg)
    cells = ap.cells()
    coords = np.stack((cells % ap.size, cells // ap.size), axis=-1)
    wave = np.exp(2j * np.pi * ap.spacing * np.einsum("nkx,px->pnk", coords, lm))
    field = (wave * ap.weights).sum(axis=-1) * ap.inverse(lm)[:, None]
    products = []
    v = v.astype(complex)
    for left, right in [(0, 0), (1, 1), (0, 1)]:
        result = np.zeros(len(lm), complex)
        for i in range(v.shape[1]):
            for j in range(v.shape[1]):
                if remove and i == j:
                    continue
                result += (
                    (v[:, i, left] * v[:, j, right].conj()).mean()
                    * field[:, i]
                    * field[:, j].conj()
                )
        products.append(result)
    return np.stack(
        (products[0].real, products[1].real, products[2].real, products[2].imag), -1
    )


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array(
            [
                [1.13, 0.0, 0.4],
                [1.19, 0.41, -0.24],
                [1.13, 0.0, 0.35],
                [-0.01, -1.49, 0.17],
                [-0.7, 0.71, -0.31],
            ]
        )
        self.ap = design(self.xyz, 16, 0.5, 45.0)
        rng = np.random.default_rng(798)
        self.v = (
            rng.normal(size=(13, 5, 2)) + 1j * rng.normal(size=(13, 5, 2))
        ).astype("complex64")
        self.v[:, [0, 2], 0] = 0
        self.v[:, [1, 3], 1] = 0

    def test_unit_complex_gain_and_height_sign(self):
        np.testing.assert_allclose(self.ap.weights.sum(1), 1, atol=1e-13)
        lm, _ = directions(16, 0.5, 45.0)
        phase = np.exp(2j * np.pi * 0.25 * lm.sum(1))
        expected = exact_field(self.xyz, lm)
        got = self.ap.response(lm) * phase[:, None]
        planar = (
            design(self.xyz, 16, 0.5, 45.0, use_w=False).response(lm) * phase[:, None]
        )
        self.assertLess(
            np.linalg.norm(got - expected), 0.1 * np.linalg.norm(planar - expected)
        )
        self.assertGreater(abs(self.ap.weights.imag).max(), 0.01)

    def test_bounds(self):
        for xyz in (
            np.array([[3.1, 0, 0]]),
            np.array([[0, np.inf, 0]]),
            np.zeros((0, 3)),
        ):
            with self.assertRaises(ValueError):
                design(xyz, 16)
        with self.assertRaises(ValueError):
            directions(64, 1, 45.0)
        with self.assertRaises(ValueError):
            self.ap.response(np.array([[0.9, 0]]))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_collisions_mixed_feeds_physical_autos_and_tail(self):
        from field_imager import FieldImager, configure

        device = os.getenv("EPIC_FIELD_TEST_DEVICE", "cpu")
        configure(device)
        im = FieldImager(self.ap, device)
        for remove in [False, True]:
            got = im.image(self.v, block=6, remove_auto=remove)
            ref = explicit(self.ap, self.v, remove)
            np.testing.assert_allclose(got, ref, atol=6e-6, rtol=2e-5)
        self.v[:, :4] = 0
        np.testing.assert_allclose(im.image(self.v), 0, atol=4e-6)
        with self.assertRaises(ValueError):
            im.image(self.v, block=0)

    @unittest.skipUnless(
        os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda:"),
        "native CUDA opt-in",
    )
    def test_cuda_fx(self):
        sys.path.insert(0, str(ROOT / "experiments/epic_widefield"))
        from replay import check_native

        lm, _ = directions(16, 0.5, 45.0)
        check_native(
            self.v, self.xyz, 299792458.0, lm, os.environ["EPIC_FIELD_TEST_DEVICE"]
        )


if __name__ == "__main__":
    unittest.main()
