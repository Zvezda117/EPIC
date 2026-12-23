"""Time ordering, feed signs, collisions and window isolation for EPIC compute."""

from contextlib import ExitStack
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))
from field_kernel import design, directions, exact_field

try:
    import torch
except ImportError:
    torch = None


def baseline(v, a, remove=True):
    """Explicit ordered antenna pairs, independent of the packed matrix layouts."""
    v = v.astype(np.complex128)
    out = np.zeros((len(a), 3), complex)
    for m in range(v.shape[1]):
        for n in range(v.shape[1]):
            if remove and m == n:
                continue
            for k, (left, right) in enumerate(((0, 0), (1, 1), (0, 1))):
                out[:, k] += (
                    a[:, m]
                    * a[:, n].conj()
                    * np.mean(v[:, m, left] * v[:, n, right].conj())
                )
    return np.column_stack([out.real, out[:, 2].imag])


@unittest.skipIf(torch is None, "requires torch")
class ComputeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from field_imager import configure

        cls.device = os.getenv("EPIC_COMPUTE_DEVICE", "cpu")
        configure(cls.device)
        # Repeated positions and different heights force shared grid cells.
        cls.xyz = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.2],
                [0.2, -0.3, -0.4],
                [-1.1, 0.78, 0.13],
                [1.4, 0.9, 0.0],
            ]
        )
        cls.ap = design(cls.xyz, 64)
        lm, _ = directions(64, 0.5, 45)
        cls.response = cls.ap.response(lm)
        cls.exact = exact_field(cls.xyz, lm)

    def setUp(self):
        from field_compute import (
            FFTImager,
            ElectricImager,
            CorrelationImager,
            SplitFXImager,
        )

        rng = np.random.default_rng(528)
        v = (rng.normal(size=(24, 5, 2)) + 1j * rng.normal(size=(24, 5, 2))).astype(
            np.complex64
        )
        v[8:16] *= 2
        v[:, 1, 0] = 0
        v[:, 2, 1] = 0
        self.v = v[::2]
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.ffts = [
            self.stack.enter_context(FFTImager(self.ap, self.device, grid=k))
            for k in ("sparse", "dense")
        ]
        self.models = [(m, self.response) for m in self.ffts]
        self.models.append((ElectricImager(self.response, self.device), self.response))
        for cls in [ElectricImager, SplitFXImager, CorrelationImager]:
            self.models.append((cls(self.exact, self.device), self.exact))

    def test_windows_and_explicit_pairs(self):
        for m, a in self.models:
            for remove in (True, False):
                with self.subTest(model=type(m).__name__, remove=remove):
                    got = m.image(self.v, frames=4, remove_auto=remove)
                    want = np.stack(
                        [baseline(v, a, remove) for v in np.split(self.v, 3)]
                    )
                    np.testing.assert_allclose(got, want, rtol=2e-5, atol=6e-5)
                    avg = m.image(self.v, remove_auto=remove)
                    np.testing.assert_allclose(avg, want.mean(0), rtol=2e-5, atol=6e-5)

    def test_all_1024_transforms_have_their_own_complex_gain(self):
        # On 910C a single raw 1024-transform plan corrupted late Y grids.
        # Changing the impulse each time also detects stale output buffers.
        for rep in range(12 if self.device.startswith("npu") else 1):
            data = np.zeros((2, 512, 64, 64, 2), np.float32)
            gain = np.arange(1, 1025, dtype=np.float32).reshape(2, 512) * (-1) ** rep
            data[:, :, 0, 0, 0] = gain
            data[:, :, 0, 0, 1] = gain / 2
            expected = np.broadcast_to(data[:, :, :1, :1], data.shape)
            got = self.ffts[1]._fft(torch.as_tensor(data, device=self.device))
            np.testing.assert_array_equal(got.cpu().numpy(), expected)

    def test_tail_and_reuse(self):
        ref = baseline(self.v, self.response)
        for m in self.ffts:
            for b in (5, 5, 7, 1, 12):
                np.testing.assert_allclose(
                    m.image(self.v, block=b), ref, rtol=2e-5, atol=3e-5
                )
                self.assertLessEqual(len(m.plans), 2)
            m.close()
            m.close()
            self.assertFalse(m.plans)
            with self.assertRaises(ValueError):
                m.image(self.v, block=0)
            with self.assertRaises(ValueError):
                m.image(self.v, block=5, frames=4)

    def test_single_antenna_and_absent_feed(self):
        v = self.v.copy()
        v[:, 1:] = 0
        for m, _ in self.models:
            np.testing.assert_allclose(m.image(v, frames=3), 0, atol=2e-5)
        v = self.v.copy()
        v[:, :, 1] = 0
        for m, _ in self.models:
            np.testing.assert_array_equal(m.image(v, frames=4)[..., 1:], 0)

    def test_no_silent_drops_or_corruption(self):
        bad = self.v.copy()
        bad[2, 1, 1] = 1 + np.nan * 1j
        for m, _ in self.models:
            for q in (bad, self.v[:0], self.v[:, :-1], self.v[:, :, :1]):
                with self.assertRaises(ValueError):
                    m.image(q)
            for w in (0, True, 1.5, 5):
                with self.assertRaises(ValueError):
                    m.image(self.v, frames=w)


if __name__ == "__main__":
    unittest.main()
