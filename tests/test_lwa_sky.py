"""Orientation and blind ranking on the LH011 sky."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/lwa_sky"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))


class LwaTest(unittest.TestCase):
    def test_tbn_arrival_on_a_sloped_array(self):
        from north import zenith, exact_field, vectors

        xyz = np.random.default_rng(21).normal(size=(30, 3))
        d = np.array([[0.5, -0.42], [-0.5, 0.42], [0.0, 0.0]])
        arriving = np.exp(2j * np.pi * (xyz @ vectors(d[0])))
        stream = np.tile(arriving[None, :, None], (4, 1, 2))
        v = zenith(stream, xyz)
        flux = abs(exact_field(xyz, d) @ v[0, :, 1])
        self.assertEqual(flux.argmax(), 0)
        self.assertAlmostEqual(flux[0], len(xyz), places=5)

    def test_separation_measured_on_sky(self):
        from north import ranked

        lm = np.array([[0.91, 0.0], [0.89, 0.0], [0.8, 0.0], [0.0, 0.0]])
        self.assertEqual(list(ranked(lm, np.array([10.0, 9.0, 8.0, 7.0]), 2)), [0, 2])

    def test_stellar_drift(self):
        from north import targets, separation

        a = targets(1397473320.5)
        b = targets(1397476740.5)
        self.assertTrue(np.all(a > 0))
        np.testing.assert_allclose(separation(a, [0, 0]), [31.85, 61.62], atol=0.03)
        np.testing.assert_allclose(separation(b, [0, 0]), [21.08, 54.48], atol=0.03)

    def test_exact_resampling_of_finite_power(self):
        from power_resample import cardinal

        gen = np.random.default_rng(401)
        g = gen.normal(size=(32, 32, 2)) + 1j * gen.normal(size=(32, 32, 2))
        f = np.fft.ifft2(g, s=(64, 64), axes=(0, 1), norm="forward")
        p = f[..., 0] * f[..., 1].conj()
        x, y = gen.uniform(-0.47, 0.47, (2, 50))
        x[0] = 0
        y[0] = 0.25
        r = (cardinal(y, 64) @ p * cardinal(x, 64)).sum(1)
        a, b = [np.exp(2j * np.pi * u[:, None] * np.arange(32)) for u in (x, y)]
        z = np.einsum("ni,nj,jip->np", a, b, g)
        np.testing.assert_allclose(r, z[:, 0] * z[:, 1].conj(), atol=2e-10)

    def test_tilt_preserves_physical_phase(self):
        from tilt import tangent
        from north import vectors, exact_field

        gen = np.random.default_rng(231)
        xyz = gen.normal(size=(100, 3))
        xyz[:, 2] = 0.05 * xyz[:, 0] + 0.01 * xyz[:, 2]
        lm = gen.uniform(-0.6, 0.6, (10, 2))
        local, xy, r = tangent(xyz, lm)
        direct = exact_field(xyz, lm) * np.exp(2j * np.pi * xyz[:, 2])
        after = exact_field(local, xy) * np.exp(2j * np.pi * local[:, 2])
        np.testing.assert_allclose(after, direct, atol=1e-12)
        self.assertGreater(r, 72.0)
