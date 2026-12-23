"""Checks of the lag support, nonuniform readout and physical self-pair removal."""

from pathlib import Path
import os, sys, unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/python"))


class LagTests(unittest.TestCase):
    def test_eighty_one_coefficients_include_all_tap_products(self):
        from lag_power import self_terms, shifts
        from field_kernel import OFFSETS

        r = np.random.default_rng(81)
        w = r.normal(size=(7, 25)) + 1j * r.normal(size=(7, 25))
        u = r.uniform(-0.5, 0.5, (23, 2))
        want = abs(np.exp(2j * np.pi * u @ OFFSETS.T) @ w.T) ** 2
        got = np.exp(2j * np.pi * u @ shifts().T) @ self_terms(w)
        np.testing.assert_allclose(got, want, atol=1e-11)

    def test_nonuniform_finite_lag_interpolation(self):
        from lag_power import coefficients

        u = np.array([-0.499999, -0.103, 0.27077, 0.49999, 0])
        base, k = coefficients(u, 384, 12)
        lag = np.arange(-63, 64)
        vals = np.exp(
            2j * np.pi * (base[:, None] + np.arange(12))[:, :, None] * lag / 384
        )
        got = (k[:, :, None] * vals).sum(1)
        np.testing.assert_allclose(
            got, np.exp(2j * np.pi * u[:, None] * lag), rtol=0, atol=1.1e-7
        )

    @unittest.skipUnless(
        os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda"), "CUDA"
    )
    def test_four_planes_alias_folding_and_tilt(self):
        from lag_power import Accumulator, Reader
        from bounded_window import design_window
        from field_kernel import directions
        from field_imager import configure

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(39)
        x = rng.uniform(-1, 1, (20, 3)) * [14, 14, 0.06]
        ap = design_window(x)
        z = (rng.normal(size=(77, 20, 2)) + 1j * rng.normal(size=(77, 20, 2))).astype(
            "c8"
        )
        z[:, ::5, 1] = 0
        lag = Accumulator(ap, device)(z)
        for n, reg in [(64, True), (128, True), (256, True), (128, False)]:
            u, idx = directions(n, 0.5, 45)
            if not reg:
                u = u @ np.array([[0.913, 0.15], [-0.15, 0.913]])
            a = ap.response(u)
            y = Reader(ap, u, n, idx if reg else None, device)(lag).cpu().numpy()
            for i, j in [(0, 0), (1, 1), (0, 1)]:
                r = z[:, :, i].astype(complex).T @ z[:, :, j].conj() / len(z)
                np.fill_diagonal(r, 0)
                q = ((a @ r) * a.conj()).sum(1)
                actual = y[:, i] if i == j else y[:, 2] + 1j * y[:, 3]
                if i == j:
                    q = q.real
                self.assertLess(np.linalg.norm(q - actual) / np.linalg.norm(q), 2e-5)

    def test_pair_bounds(self):
        sys.path.insert(0, str(ROOT / "experiments/power_domain"))
        from physical_weights import highpass, eigenfields, constrained

        x = np.random.default_rng(5).normal(size=(18, 3))
        for s in [2.5, 5]:
            w = highpass(x, s)
            c, signs = eigenfields(w, 8)
            c = constrained(c, signs)
            z = (c.T * signs) @ c
            self.assertLess(abs(z.diagonal()).max(), 1e-14)
            self.assertGreaterEqual(z.min(), -1e-14)
            self.assertLessEqual((z - w).max(), 1e-14)

    @unittest.skipUnless(
        os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda"), "CUDA"
    )
    def test_gaussian_bank_on_lattice_with_common_taper(self):
        from lag_power import Accumulator, Reader, GaussianBank
        from bounded_window import design_window
        from field_kernel import directions, OFFSETS
        from field_imager import configure
        from dataclasses import replace

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(233)
        x = np.array([[0.0, 0.0, 0.0], [-2, 3, 0], [6.0, -2.0, 0.0], [1.0, 0.0, 0.0]])
        ap = design_window(x)
        w = np.exp(-np.sum(OFFSETS**2, 1) * 1.3)
        ap = replace(ap, weights=np.tile(w / w.sum(), (len(x), 1)).astype(complex))
        pos = (ap.origins - 32) * ap.spacing
        dist2 = np.sum((pos[:, None] - pos[None, :]) ** 2, 2)
        v = (rng.normal(size=(125, 4, 2)) + 1j * rng.normal(size=(125, 4, 2))).astype(
            "c8"
        )
        z = v[:, :, 0].astype(complex)
        acc = Accumulator(ap, device)
        u, idx = directions(256, 0.5, 45)
        reader = Reader(ap, u, 256, idx, device)
        y = GaussianBank(acc, reader, [2.5, 5])(acc(v)).cpu().numpy()
        a = ap.response(u)
        for j, s in enumerate([2.5, 5]):
            r = (z.T @ z.conj() / len(z)) * (-np.expm1(-dist2 / (2 * s * s)))
            q = ((a @ r) * a.conj()).real.sum(1)
            self.assertLess(np.linalg.norm(q - y[j, :, 0]) / np.linalg.norm(q), 1e-5)
