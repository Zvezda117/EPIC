"""Numerical regressions for the offline EPIC aperture and ASDSIP FFT adapter."""

import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ascend"))
from epic_aperture import _footprints, epic_grid_response, epic_texture_dim


def scalar_cell(tex, x, y, scale):
    """Literal CUDA-style 2-D texture sampling, independent of separable evaluation."""
    result = 0.0
    for dx in (0.1, 0.3, 0.5, 0.7, 0.9):
        for dy in (0.1, 0.3, 0.5, 0.7, 0.9):
            a, b = np.clip(np.abs([x + dx, y + dy]) * int(scale) - 0.5, 0, len(tex) - 1)
            i, j = int(a), int(b)
            u, v = np.rint(256 * (a - i)) / 256, np.rint(256 * (b - j)) / 256
            k, l = min(i + 1, len(tex) - 1), min(j + 1, len(tex) - 1)
            result += (
                (1 - u) * (1 - v) * tex[j, i]
                + u * (1 - v) * tex[j, k]
                + (1 - u) * v * tex[l, i]
                + u * v * tex[l, k]
            )
    return result


class EpicApertureTests(unittest.TestCase):
    def test_scalar_texture_border_and_even_support(self):
        xy = np.array([[0.28, 1.19], [3.61, 5.79]], dtype=np.float32)
        radial = np.array([1.0, 0.9, 0.46, 0.2, 0.0])
        support, size, distance = 4, 7, 2.9
        _, got = _footprints(xy, size, support, distance, radial)
        tex = np.outer(radial, radial)
        for ant, (x, y) in enumerate(xy):
            expected = np.zeros((support, support))
            for row, col in np.ndindex(expected.shape):
                px, py = int(x + col - support // 2), int(y + support // 2 - row)
                if 0 <= px < size and 0 <= py < size:
                    expected[row, col] = scalar_cell(
                        tex, px - float(x), py - float(y), distance
                    )
            np.testing.assert_allclose(got[ant], expected / expected.sum(), atol=1e-7)

    def test_upstream_constant_texture_fixture(self):
        # Mirrors tests/gpu/gcf_regression.cu, including its oversampled even support.
        for support in (1, 3, 5, 9, 10):
            _, weights = _footprints(
                np.full((16, 2), 32.25, np.float32), 64, support, 2.2, np.ones(4)
            )
            np.testing.assert_allclose(weights, 1 / support**2, atol=2e-7)

    def test_unit_flux_positive_axes_and_autos(self):
        enu = [[0.0, 0.0, 0.0], [1.2, 0.38, 0.0], [-0.7, 2.2, 0.0]]
        n, spacing, hz = 16, 0.5, 159375000.0
        ix, w, field, corr = epic_grid_response(
            enu, hz, n, spacing, 3, epic_texture_dim(hz)
        )
        self.assertEqual(corr[n // 2, n // 2], 1.0)
        np.testing.assert_allclose(field[n * (n // 2) + n // 2], 1, atol=1e-7)
        cells = np.arange(n * n)
        yy, xx = divmod(cells, n)
        ky, kx = -2, 3
        for ant in range(len(enu)):
            illumination = np.where(ix == ant, w, 0).sum(axis=1)
            expected = np.sum(
                illumination * np.exp(2j * np.pi * (kx * xx + ky * yy) / n)
            )
            field_at_pixel = field[(ky + n // 2) * n + kx + n // 2, ant]
            self.assertAlmostEqual(abs(field_at_pixel - expected), 0.0, places=7)
            # One active antenna: all four calibrated image products are pure self terms.
            x, y = 2 - 3j, 1 + 2j
            cross = x * y.conjugate()
            auto = abs(field_at_pixel) ** 2 * np.array(
                [abs(x) ** 2, abs(y) ** 2, cross.real, cross.imag]
            )
            x, y = field_at_pixel * x, field_at_pixel * y
            cross = x * y.conjugate()
            projected = np.array([abs(x) ** 2, abs(y) ** 2, cross.real, cross.imag])
            np.testing.assert_allclose(
                (projected - auto) * corr[ky + n // 2, kx + n // 2], 0, atol=1e-10
            )

    @unittest.skipUnless(
        os.environ.get("EPIC_ASDSIP_TEST_DEVICE"),
        "set EPIC_ASDSIP_TEST_DEVICE to a specific available NPU",
    )
    def test_asdsip_inverse_against_numpy(self):
        import torch
        import torch_npu
        from asdsip_fft import positive_fft2

        device = os.environ["EPIC_ASDSIP_TEST_DEVICE"]
        torch_npu.npu.set_device(device)
        rng = np.random.default_rng(42)
        for size in (16, 64, 128):
            inputs = [rng.normal(size=(2, size, size)).astype("f") for _ in range(2)]
            real, imag = positive_fft2(
                *(torch.from_numpy(a).to(device) for a in inputs)
            )
            result = real.cpu().numpy() + 1j * imag.cpu().numpy()
            expected = np.fft.ifft2(inputs[0].astype(float) + 1j * inputs[1]) * size**2
            err = abs(result - expected).max() / abs(expected).max()
            self.assertLess(err, 2e-6)
            print(f"ASDSIP {device} {size}x{size} batch=2 scaled_max={err:.8g}")


if __name__ == "__main__":
    unittest.main()
