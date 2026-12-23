"""Small real/imaginary and spectral controls for shared multi-image operators."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))
from ascend_power import MomentImager, SeparableReader  # noqa: E402
from ascend_bank import ScaleBank, SharedFX  # noqa: E402
from field_kernel import design, directions, exact_field  # noqa: E402


class ScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(12123)
        cls.xyz = rng.uniform(-3, 3, (9, 3))
        cls.xyz[:, 2] *= 0.09
        cls.ap = design(cls.xyz)
        cls.v = (rng.normal(size=(17, 9, 2)) + 1j * rng.normal(size=(17, 9, 2))).astype(
            "c8"
        )
        cls.v[:, 4, 1] = 0
        cls.scales = [5, 1.25, 2.5, 10]

    def test_reuse(self):
        reader = SeparableReader(self.ap, 192, self.scales, "cpu")
        bank = ScaleBank(self.ap, 192, self.scales, "cpu")
        with MomentImager(self.ap, self.xyz[:, 2], "cpu", "matrix", 6) as im:
            m = im.accumulate(self.v, 2)
            for depth in [1, 2, 3]:
                ref = np.stack([reader.image(m[:depth], s) for s in self.scales])
                value = bank.images(m[:depth])
                np.testing.assert_allclose(value, ref, rtol=3e-5, atol=2e-5)
            vertical = bank.images(m, vertical_only=True)
            # Only the 1/(2 sigma^2) part of the low-pass correction survives.
            for k, s in enumerate(self.scales):
                b = reader.project((m[2] * reader.inv)[None], s)[0]
                ans = reader.image(m[:2], s) + (
                    reader.gain * reader.c2 * b
                ).T.numpy() / (2 * s * s)
                np.testing.assert_allclose(vertical[k], ans, rtol=3e-5, atol=2e-5)

    def test_signed_integration_and_policy(self):
        bank = ScaleBank(self.ap, 128, self.scales, "cpu", omit_curvature=[1.25])
        ref = ScaleBank(self.ap, 128, self.scales, "cpu")
        for backend in ("matrix", "fft"):
            with MomentImager(self.ap, self.xyz[:, 2], "cpu", backend, 5) as op:
                v = self.v
                off = self.v[:3] * 0.25
                separate = op.accumulate(v, 2) - op.accumulate(off, 2)
                signed = op.accumulate(v, 2, subtract=off)
                # Normalize by each reference plane to handle near-zero
                # pixels after two separately rounded self-term removals.
                scale = separate.abs().amax(dim=(-1, -2), keepdim=True)
                self.assertLess(float(((signed - separate).abs() / scale).max()), 4e-6)
                exp = ref.images(signed)
                exp[1] = ref.images(signed, vertical_only=True)[1]
                np.testing.assert_allclose(
                    bank.images(signed), exp, rtol=3e-5, atol=3e-5
                )
                nul = op.accumulate(v, 2, subtract=v)
                np.testing.assert_array_equal(nul.numpy(), 0)
        with self.assertRaises(ValueError):
            ScaleBank(self.ap, 128, [5], "cpu", omit_curvature=[2.5])

    def test_exact_four(self):
        lm, _ = directions(32, 0.5, 45)
        f = exact_field(self.xyz, lm[::5])
        op = SharedFX(f, self.xyz, self.scales, "cpu")
        v = self.v.astype(complex)
        cov = np.einsum("tia,tjb->ijab", v, v.conj()) / len(v)
        r = []
        for s in self.scales:
            w = 1 - np.exp(
                -np.sum((self.xyz[:, None] - self.xyz) ** 2, axis=2) / (2 * s * s)
            )
            q = np.einsum("pi,pj,ij,ijab->pab", f, f.conj(), w, cov)
            r.append(
                np.column_stack(
                    [q[:, 0, 0].real, q[:, 1, 1].real, q[:, 0, 1].real, q[:, 0, 1].imag]
                )
            )
        for mode in ("gram", "split"):
            np.testing.assert_allclose(op.images(self.v, mode), r, atol=5e-6, rtol=5e-6)
            v = np.zeros_like(self.v)
            v[:, 0, :] = self.v[:, 0, :]
            np.testing.assert_array_equal(op.images(v, mode), 0)

    def test_bad_data(self):
        for scales in [[], [0], [np.inf], [np.nan]]:
            with self.assertRaises(ValueError):
                ScaleBank(self.ap, 128, scales, "cpu")
        bank = ScaleBank(self.ap, 128, [5], "cpu")
        with self.assertRaises(ValueError):
            bank.read_many(np.empty((2, 4, 128, 128)), vertical_only=True)
        with self.assertRaises(ValueError):
            bank.read_many(np.empty((2, 2, 128, 128)))


if __name__ == "__main__":
    unittest.main()
