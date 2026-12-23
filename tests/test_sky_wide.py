import unittest, sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sky_validation")
)


class WideTest(unittest.TestCase):
    def test_equal_angle_and_support(self):
        from wide import transferred, design_window, directions

        xyz = np.random.default_rng(61).uniform(-1, 1, (22, 3)) * [4, 4, 0.08]
        origin = design_window(xyz)
        reproduce = transferred(xyz, 45)
        np.testing.assert_allclose(
            reproduce.weights, origin.weights, rtol=1e-11, atol=1e-13
        )
        a = transferred(xyz, 55)
        t, idx = directions(64, 0.5, 45.0)
        w, j = directions(64, a.spacing, 55.0)
        np.testing.assert_array_equal(idx, j)
        np.testing.assert_allclose(a.inverse(w), origin.inverse(t))
        np.testing.assert_allclose(a.weights.sum(1), 1, rtol=0, atol=1e-13)
        self.assertLessEqual(np.max(a.inverse(w) ** 2), 6 + 1e-12)
        self.assertLess(a.cells().max(), 64**2)
        self.assertGreaterEqual(a.cells().min(), 0)
        with self.assertRaises(ValueError):
            a.inverse(np.array([[0.83, 0.0]]))
        with self.assertRaises(ValueError):
            transferred(xyz * 5, 55)

    def test_correct_height_is_not_an_xy_rescaling(self):
        from wide import transferred, directions, exact_field

        rng = np.random.default_rng(321)
        xyz = rng.uniform(-1, 1, (16, 3)) * [2, 2, 0.2]
        a = transferred(xyz, 55)
        b = transferred(xyz, 55, paraxial=True)
        lm = directions(64, a.spacing, 55.0)[0]

        def gap(ap):
            z = ap.response(lm) * np.conj(exact_field(xyz, lm))
            return np.linalg.norm(z[:, 1:] * z[:, :1].conj() - 1)

        self.assertLess(gap(a), gap(b))

    def test_solar_template_with_missing_hands(self):
        from subtract import solar_model
        from sky import exact_field

        rng = np.random.default_rng(11)
        xyz = rng.uniform(-7, 7, (23, 3))
        sun = np.array([0.08, -0.27])
        b = exact_field(xyz, sun[None])[0].conj()[:, None] * np.sqrt([1.7, 3.4])
        b[:3, 0] = 0
        b[-4:, 1] = 0
        cov = np.array([np.outer(z, z.conj()) + np.diag(8.0 * (z != 0)) for z in b.T])
        estimate, alpha = solar_model(xyz, sun, cov)
        np.testing.assert_allclose(estimate, b, atol=1e-12)
        np.testing.assert_allclose(alpha, [1.7, 3.4])
        with self.assertRaises(ValueError):
            solar_model(xyz[:2] * 0, sun, cov[:, :2, :2])

    def test_voltage_beam_matches_offdiagonal_sum(self):
        from voltage_control import beam_scale
        from sky import exact_field

        rng = np.random.default_rng(3)
        v = rng.standard_normal((289, 9, 2)) + 1j * rng.standard_normal((289, 9, 2))
        v[:, 3, 0] = 0
        v[:, 4:, 1] = 0
        xyz = rng.normal(size=(9, 3))
        a = exact_field(xyz, np.array([[0.2, 0.3]]))[0]
        alpha, valid = beam_scale(v, a)
        for pol in (0, 1):
            x = v[:, :, pol]
            idx = np.flatnonzero(valid[:, pol])
            value = np.mean(
                [
                    np.mean(a[i] * x[:, i] * (a[j] * x[:, j]).conj())
                    for i in idx
                    for j in idx
                    if i != j
                ]
            )
            self.assertAlmostEqual(alpha[pol], value.real, places=12)

    def test_search_entire_unmasked_field(self):
        from wide import off_plane

        lm = np.array([[0.0, 0.0], [0.4, 0.1], [-0.2, 0.55], [0.2, -0.55]])
        on = off_plane(lm, np.array([25.0, 3.0, -19.0, 42.0]), np.array([0.0, 0.0]))
        np.testing.assert_array_equal(on, [False, False, True, True])


if __name__ == "__main__":
    unittest.main()
