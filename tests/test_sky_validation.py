import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sky_validation")
)


class SkyTests(unittest.TestCase):
    def test_archive_covariance_and_steering(self):
        from eda import beam_correlation, raw_covariance, steering

        rng = np.random.default_rng(53)
        v = rng.normal(size=(33, 6, 2)) + 1j * rng.normal(size=(33, 6, 2))
        xyz = rng.uniform(-1, 1, (6, 3))
        lm = np.array([[0.0, 0.0], [-0.3, 0.15], [0.3, -0.6]])
        a = steering(xyz, lm)
        np.testing.assert_allclose(a[0], np.exp(2j * np.pi * xyz[:, 2]))
        r = raw_covariance(v)
        for p in range(2):
            beams = v[:, :, p] @ a.T
            got = beam_correlation(r[p], a, a[1])
            np.testing.assert_allclose(got, beams.T @ beams[:, 1].conj() / 33)
        self.assertGreater(np.linalg.norm(r[0] - r[0].T), 0.5)

    def test_astrometry(self):
        from survey import positions, agreement
        from sky import targets

        t = 1574481585.1157792
        sun, gc = targets(t)
        q = positions(np.array([sun, gc]), t)
        self.assertLess(abs(q[1].galactic.b.deg), 1e-7)
        self.assertLess(abs(q[1].galactic.l.wrap_at("180d").deg), 1e-7)
        rng = np.random.default_rng(9)
        lm = rng.uniform(-0.3, 0.3, (200, 2))
        a = rng.standard_normal(len(lm))
        np.testing.assert_allclose(agreement(lm, a, np.column_stack([a, -a])), [1, -1])

    def test_position_convention(self):
        from sky import vectors, separation, rotate

        xy = np.array([[0.0, 0.0], [0.5, 0.0], [0, 0.5]])
        np.testing.assert_allclose(separation(xy, [0.0, 0.0]), [0, 30, 30], atol=1e-10)
        np.testing.assert_allclose(rotate(xy, 90)[1], xy[2], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(vectors(xy), axis=1), 1)
        with self.assertRaises(ValueError):
            vectors(np.array([[1.0, 1.0]]))

    def test_radial_control(self):
        from sky import ring_residual

        lm = np.array([[0.2, 0], [0, 0.2], [-0.2, 0], [0, -0.2], [0.5, 0], [-0.5, 0]])
        np.testing.assert_allclose(
            ring_residual(lm, np.array([1.0, 2.0, 3.0, 4.0, 11.0, 12.0])),
            [-1.5, -0.5, 0.5, 1.5, -0.5, 0.5],
        )

    def test_zeropad_preserves_response(self):
        from imaging import padded, kernels, directions

        xyz = np.random.default_rng(473).uniform(-1, 1, (9, 3))
        lm, _ = directions(64, 0.5, 45.0)
        for a in kernels(xyz).values():
            np.testing.assert_allclose(
                a.response(lm), padded(a, 256).response(lm), rtol=0, atol=1e-12
            )
            with self.assertRaises(ValueError):
                padded(a, 63)

    def test_file_fingerprint(self):
        from acquire import matches
        import tempfile, hashlib

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "on_disk"
            p.write_bytes(b"abc")
            e = dict(bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())
            self.assertTrue(matches(p, e))
            p.write_bytes(b"acb")
            self.assertFalse(matches(p, e))


if __name__ == "__main__":
    unittest.main()
