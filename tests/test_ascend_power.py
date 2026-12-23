"""Small synthetic checks of the entire periodic coherency, including cross hands."""

import sys

# ruff: noqa: E402
from pathlib import Path
import unittest
from dataclasses import replace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("src/python", "experiments/ascend_lwa")]
import lattice
from field_kernel import design
from ascend_power import MomentImager, SeparableReader


def oracle(a, v, z):
    # Explicit ordered antenna pairs on the full, unshifted grid.
    k = np.fft.fftfreq(128)
    u = np.stack(np.meshgrid(k, k), axis=-1).reshape(-1, 2)
    y, x = np.divmod(a.cells(), 64)
    f = np.sum(
        np.exp(2j * np.pi * (u[:, 0, None, None] * x + u[:, 1, None, None] * y))
        * a.weights,
        2,
    )
    v = v.astype(complex)
    r = np.einsum("tia,tjb->ijab", v, v.conj()) / len(v)
    for i in range(len(z)):
        r[i, i] = 0
    dz = z[:, None] - z
    images = []
    for weight in (np.ones_like(dz), 2j * np.pi * dz, dz**2):
        m = np.einsum("pi,pj,ijab,ij->pab", f, f.conj(), r, weight, optimize=True)
        images.append(
            [m[:, 0, 0].real, m[:, 1, 1].real, m[:, 0, 1].real, m[:, 0, 1].imag]
        )
    return np.array(images).reshape(3, 4, 128, 128)


class MomentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9821)
        cls.xyz = np.array(
            [[-4.1, 5, 0.11], [0.1, 0.2, -0.14], [0.2, 0.21, 0.029], [3.0, -1.0, 0.0]]
        )
        cls.z = cls.xyz[:, 2]
        cls.a = design(cls.xyz)
        cls.v = (rng.normal(size=(11, 4, 2)) + 1j * rng.normal(size=(11, 4, 2))).astype(
            "c8"
        )
        cls.v[:, 2, 1] = 0
        cls.ref = oracle(cls.a, cls.v, cls.z)
        sq = lattice.design(cls.a)
        cls.plan = lattice.cyclic(sq.u, sq.v)

    def test_all_orders_and_backends(self):
        for mode, plan, device in [
            ("fft", None, False),
            ("matrix", None, False),
            ("matrix", self.plan, False),
            ("matrix", self.plan, True),
        ]:
            with self.subTest(mode=mode, compressed=plan is not None, device=device):
                with MomentImager(
                    self.a,
                    self.z + 3,
                    "cpu",
                    mode,
                    4,
                    cyclic=plan,
                    decode_on_device=device,
                ) as op:
                    a = op.accumulate(self.v, 2).numpy()

                    def rel(p, q):
                        return np.linalg.norm(p - q, axis=(-2, -1)) / np.linalg.norm(
                            q, axis=(-2, -1)
                        )

                    self.assertLess(rel(a, self.ref).max(), 5e-6)
                    diff = op.accumulate(self.v, "difference").numpy()
                    self.assertLess(rel(diff, self.ref[:2]).max(), 5e-6)
                with self.assertRaises(ValueError):
                    op.accumulate(self.v)

    def test_zero_auto_and_flat(self):
        v = self.v.copy()
        v[:, 1:] = 0
        with MomentImager(self.a, self.z, "cpu") as op:
            self.assertLess(float(op.accumulate(v, 2).abs().max()), 1e-5)
        with MomentImager(self.a, 0 * self.z, "cpu", "matrix") as op:
            m = op.accumulate(self.v, 2)
            self.assertEqual(float(m[1:].abs().max()), 0)
            reader = SeparableReader(self.a, 128, [5], "cpu")
            np.testing.assert_allclose(
                reader.image(m, 5), reader.image(m[:1], 5), atol=2e-5
            )

    def test_readback_by_fft(self):
        # Independent FFT, zero pad and full polynomial evaluation, no device tables.
        a = self.a
        reader = SeparableReader(a, 256, [5], "cpu")
        with MomentImager(a, self.z, "cpu") as op:
            m = op.accumulate(self.v, 2)
        y, x = np.divmod(a.cells(), 64)
        weights = np.zeros((len(x), 128, 128), complex)
        weights[np.arange(len(x))[:, None], y, x] = a.weights
        g = np.mean(abs(np.fft.ifft2(weights, norm="forward")) ** 2, axis=0).clip(
            min=1e-6
        )
        u, h, j = self.ref / g
        k = np.fft.fftfreq(128)
        d = np.sqrt(np.maximum(0, 1 - (k[:, None] ** 2 + k**2) / a.spacing**2)) - 1
        p = np.sqrt(1 - np.sum(reader.lm**2, axis=1))[:, None] - 1
        t = np.rint(reader.lm * a.spacing * 256).astype(int)

        def b(q):
            filt = np.exp(-0.5 * (128 * a.spacing / 5) ** 2 * (k[:, None] ** 2 + k**2))
            c = np.fft.fft2(q, norm="forward") * filt
            c[:, 64, :] = c[:, :, 64] = 0
            pad = np.pad(np.fft.fftshift(c, axes=(1, 2)), ((0, 0), (64, 64), (64, 64)))
            full = np.fft.ifft2(np.fft.ifftshift(pad, axes=(1, 2)), norm="forward").real
            return full[:, t[:, 1], t[:, 0]].T

        smooth = (
            b(u)
            + p * b(h)
            - b(h * d)
            - b(j) / 50
            - 2 * np.pi**2 * (p * p * b(j) - 2 * p * b(j * d) + b(j * d * d))
        )
        f = a.response(reader.lm)
        xx, yy = self.v.astype(complex).transpose(2, 0, 1)
        raw = []
        for r, right in [(xx, xx), (yy, yy), (xx, yy)]:
            c = r.T @ right.conj() / len(r)
            np.fill_diagonal(c, 0)
            raw.append(np.sum((f @ c) * f.conj(), axis=1))
        base = np.column_stack([raw[0].real, raw[1].real, raw[2].real, raw[2].imag])
        target = base - np.mean(abs(f) ** 2, axis=1)[:, None] * smooth
        for actual, expected in [(reader.image(m), base), (reader.image(m, 5), target)]:
            self.assertLess(
                np.linalg.norm(actual - expected) / np.linalg.norm(expected), 5e-6
            )

    def test_reject_bad_plan_and_input(self):
        bad = replace(self.plan, residues=np.zeros_like(self.plan.residues))
        with self.assertRaises(ValueError):
            MomentImager(self.a, self.z, "cpu", "matrix", cyclic=bad)
        with self.assertRaises(ValueError):
            MomentImager(self.a, self.z, "cpu", block=167)
        with MomentImager(self.a, self.z, "cpu") as op:
            for v in (self.v[:0], self.v[..., :1], self.v * np.nan):
                with self.assertRaises(ValueError):
                    op.accumulate(v)


if __name__ == "__main__":
    unittest.main()
