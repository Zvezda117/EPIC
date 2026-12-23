"""The cross-subarray FFT must retain only the requested physical pairs."""

import os, sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/sunbeam"))


class GroupTest(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda"), "set CUDA device"
    )
    def test_different_feeds_and_overlapping_stencils(self):
        from quad_cuda import Quadrant, transferred, configure, directions

        dev = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(dev)
        rng = np.random.default_rng(153)
        xyz = rng.normal(size=(27, 3)) * [1, 1, 0.07]
        v = (rng.normal(size=(275, 27, 2)) + 1j * rng.normal(size=(275, 27, 2))).astype(
            "c8"
        )
        v[0:, ::4, 0] = 0
        v[0:, 2::5, 1] = 0
        active = abs(v[0]) > 0
        ap = transferred(xyz, 55)
        job = Quadrant(ap, xyz, active, dev)
        lm, _ = directions(256, ap.spacing, 55)
        f = ap.response(lm)
        tags = (xyz[:, :2] >= xyz[:, :2].mean(0)).astype(int) @ [1, 2]
        expected = []
        for x, g in zip(v.astype(complex).transpose(2, 0, 1), active.T):
            w = (tags[:, None] != tags[None, :]) & g[:, None] & g[None, :]
            cov = x.T @ x.conj() / len(x)
            expected.append(
                ((f @ (cov * w)) * f.conj()).sum(1).real
                * g.sum()
                * (g.sum() - 1)
                / w.sum()
            )
        got = job.image(v)
        err = np.linalg.norm(got - np.array(expected).T) / np.linalg.norm(expected)
        self.assertLess(err, 1e-5)
