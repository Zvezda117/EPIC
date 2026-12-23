"""Regressions for the public solar reference and signed cubic voltage gridding."""

from pathlib import Path
import sys
import tempfile
import subprocess
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/ascend"), str(ROOT / "experiments/ascend")]
from interpolation import power_correction
from compact_grid import CompactGrid
from dual_imager import grid_response, moff


class SolarDirectionTest(unittest.TestCase):
    def test_public_solar_midpoint(self):
        from astropy.time import Time
        from solar_aavs2 import solar_direction

        # axes/sun_enu of the archived AAVS2 integration. Allow IERS table drift.
        _, enu = solar_direction(Time(1669783659.922958, format="unix"))
        np.testing.assert_allclose(
            enu, [-0.1846274438, 0.0800617100, 0.9795421530], rtol=0, atol=2e-7
        )


class InterpolationCorrectionTest(unittest.TestCase):
    def test_integrated_voltage_kernel(self):
        # Independent midpoint quadrature using the actual on-grid voltage weights.
        from dual_imager import _axis_taps

        x = np.array([0.0, 0.03, -0.2, 0.35, -0.5])
        frac = (np.arange(32768) + 0.5) / 32768
        for kernel in ("bilinear", "cubic"):
            value = sum(
                w * np.exp(2j * np.pi * x[:, None] * (k - frac))
                for k, w in _axis_taps(frac, kernel)
            ).mean(axis=1)
            result = power_correction(x, -x, 1.0, kernel)
            np.testing.assert_allclose(result, abs(value) ** -4, rtol=3e-8)
            self.assertAlmostEqual(result[0], 1.0)
            with self.assertRaisesRegex(ValueError, "outside"):
                power_correction(0.51, 0.0, 1.0, kernel)

    def test_cli_self_mask_tail_and_gain(self):
        with tempfile.TemporaryDirectory() as tmp:

            def run(name, *extra):
                path = Path(tmp) / name
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "src/ascend/dual_imager.py"),
                        "--device",
                        "cpu",
                        "--time-block",
                        "8",
                        "--size",
                        "16",
                        "--compact-grid",
                        "--aperture",
                        "cubic",
                        "--remove-auto",
                        "--output",
                        str(path),
                        *extra,
                    ],
                    check=True,
                    capture_output=True,
                )
                with np.load(path) as z:
                    return dict(z)

            raw = run("raw.npz")
            corr = run("corrected.npz", "--correct-interpolation")
            self.assertNotIn("power_correction", raw)
            np.testing.assert_array_equal(raw["fx_3d"], corr["fx_3d"])
            for name in ("moff", "fx_matched"):
                expected = raw[name] * corr["power_correction"][..., None].astype("f")
                np.testing.assert_array_equal(corr[name], expected)


class CubicTests(unittest.TestCase):
    def setUp(self):
        self.size = 16
        axis = np.fft.fftshift(np.fft.fftfreq(self.size))
        self.l, self.m = np.meshgrid(axis, axis)
        self.enu = np.array(
            [[1.25, -0.125, 0.2], [-0.5, 0.5, -0.1], [-0.75, -0.375, 0]]
        )

    def grid(self, enu):
        return grid_response(
            enu, 299792458.0, self.size, 1.0, self.l, self.m, aperture="cubic"
        )

    def test_signed_weights_reproduce_moments(self):
        ix, weights, response = self.grid(self.enu)
        rows, slots = np.nonzero(weights)
        self.assertLess(weights.min(), 0)
        self.assertEqual(len(rows), 16 * len(self.enu))
        for ant, xyz in enumerate(self.enu):
            sel = ix[rows, slots] == ant
            y, x = np.divmod(rows[sel], self.size)
            w = weights[rows[sel], slots[sel]].astype(float)
            for pos, target in zip((x, y), xyz[:2]):
                for degree in range(4):
                    self.assertAlmostEqual(
                        w @ ((pos - 8.0) ** degree), target**degree, delta=2e-6
                    )
            field = (
                np.exp(2j * np.pi * (self.l[..., None] * x + self.m[..., None] * y)) @ w
            )
            np.testing.assert_allclose(response[:, ant], field.ravel(), atol=2e-7)

    def test_negative_outside_tap_rejected_but_zero_tap_allowed(self):
        # x = 14.25 has a negative outer weight in cell 16.
        with self.assertRaisesRegex(ValueError, "footprint"):
            self.grid(np.array([[6.25, 0.0, 0.0], [-6.25, 0.0, 0.0]]))
        ix, w, a = self.grid(np.array([[7.0, 0.0, 0.0], [-7.0, 0.0, 0.0]]))
        self.assertEqual(np.count_nonzero(w), 2)
        np.testing.assert_allclose(abs(a), 1.0, atol=1e-14)

    def test_dense_compact_and_xy_self_terms_against_ordered_pairs(self):
        ix, w, response = self.grid(self.enu)
        compact = CompactGrid.from_footprint(ix, w, self.size, "cpu")
        rng = np.random.default_rng(716)
        v = rng.normal(size=(7, 3, 2)) + 1j * rng.normal(size=(7, 3, 2))
        v[:, 0, 1] = 0
        for remove in (True, False):
            expected = np.zeros((self.size**2, 2, 2), complex)
            for i, j in np.ndindex(3, 3):
                if i == j and remove:
                    continue
                rij = np.mean(v[:, i, :, None] * v[:, j, None, :].conj(), axis=0)
                expected += (response[:, i] * response[:, j].conj())[
                    :, None, None
                ] * rij
            xy = expected[:, 0, 1]
            ref = np.column_stack(
                (expected[:, 0, 0].real, expected[:, 1, 1].real, xy.real, xy.imag)
            )
            for grid in (None, compact):
                got = moff(
                    torch.Tensor(v.real),
                    torch.Tensor(v.imag),
                    torch.tensor(ix),
                    torch.tensor(w),
                    (torch.Tensor(response.real), torch.Tensor(response.imag)),
                    self.size,
                    remove,
                    compact=grid,
                )
                np.testing.assert_allclose(got.numpy(), ref, rtol=3e-6, atol=6e-6)


if __name__ == "__main__":
    unittest.main()
