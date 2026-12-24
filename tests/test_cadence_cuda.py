import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))


def oracle(v, a):
    x, y = v.astype(complex).transpose(2, 0, 1)
    planes = []
    for l, r in ((x, x), (y, y), (x, y)):
        cov = l.T @ r.conj() / len(x)
        np.fill_diagonal(cov, 0)
        power = ((a @ cov) * a.conj()).sum(1)
        planes.append(power.real)
    return np.stack([*planes, power.imag], -1)


@unittest.skipUnless(
    os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda:"), "requires CUDA"
)
class Windows(unittest.TestCase):
    def test_all_paths(self):
        from cadence_cuda import WindowsCuda
        from field_imager import configure
        from field_kernel import design, exact_field

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(720)
        xyz = rng.normal(size=(13, 3)) * 0.35
        ap = design(xyz, size=16)
        job = WindowsCuda(ap, xyz, device)
        v = rng.normal(size=(256, len(xyz), 2, 2)).astype("f4").view("c8")[..., 0]
        for frames in [1, 4, 128]:
            u = v[: min(len(v), frames * 3)]
            a = exact_field(xyz, job.lm)
            for path in ["exact", "fx", "split", "dense", "sparse"]:
                mat = ap.response(job.lm) if path in ("dense", "sparse") else a
                ref = np.stack([oracle(z, mat) for z in np.split(u, len(u) // frames)])
                got = job.image(u, frames, path, group=2)
                np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-5)
        for f in [0, 3, 512]:
            with self.assertRaises(ValueError):
                job.image(v, f)
        with self.assertRaises(ValueError):
            job.image(v, 4, "unknown")
        v[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            job.image(v, 4)

    def test_running_detector(self):
        from pulse_cuda import trace, intensity, StreamSearch, WIDTHS
        import torch
        from field_imager import configure

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(531)
        a = np.exp(1j * rng.normal(size=(57, 17)))
        v = rng.normal(size=(377, 17, 2, 2)).astype("f4").view("c8")[..., 0]
        q = rng.uniform(0.2, 2, 57).astype("f4")
        q[4:12] = 0
        x, y = v.astype(complex).transpose(2, 0, 1)
        ref = (
            abs(x @ a.T) ** 2
            + abs(y @ a.T) ** 2
            - (abs(x) ** 2 + abs(y) ** 2).sum(1, keepdims=True)
        ) / 2
        ste = torch.tensor(a.T, device=device, dtype=torch.complex64)
        volt = torch.tensor(v, device=device)
        z = intensity(volt, ste)
        np.testing.assert_allclose(z.cpu(), ref, atol=1e-4, rtol=1e-5)
        inv = torch.tensor(q, device=device)
        got = trace(z, inv).cpu().numpy()
        for i, l in enumerate(WIDTHS):
            s = np.array(
                [
                    (ref[t - l : t].mean(0) - ref[t - l - 128 : t - l].mean(0))
                    * q
                    / np.sqrt(1 / l + 1 / 128)
                    for t in range(193, len(v) + 1)
                ]
            )
            s[:, q == 0] = -np.inf
            np.testing.assert_allclose(got[i, :, 0], s.max(1), rtol=3e-5)
            np.testing.assert_array_equal(got[i, :, 1], s.argmax(1))
        search = StreamSearch(ste, inv, torch.ones(5, device=device), z[:192])
        for l, r in [(0, 3), (3, 61), (61, 185)]:
            part = got[:, l:r]
            i, t = np.unravel_index(part[:, :, 0].argmax(), part.shape[:2])
            np.testing.assert_allclose(
                search(volt[192 + l : 192 + r]).cpu(),
                [part[i, t, 0], i, t, part[i, t, 1]],
                rtol=2e-5,
            )

    def test_rebased_prefix_across_multiple_boundaries(self):
        import torch
        from field_imager import configure
        from pulse_cuda import Bank, RollingBank, StreamSearch, intensity, HISTORY

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(26)
        c, n, p = 3, 11, 67
        a = torch.tensor(
            np.exp(1j * rng.normal(size=(c, n, p))),
            dtype=torch.complex64,
            device=device,
        )
        q = torch.tensor(
            rng.uniform(0.1, 1, (c, p)), dtype=torch.float32, device=device
        )
        q[:, :5] = 0
        weights = torch.linspace(0.5, 1, 5, device=device)
        chunks = [1, 4, 31, 32, 64, 128, 256, 512]
        v = torch.tensor(
            rng.normal(size=(HISTORY + sum(chunks), c, n, 2, 2))
            .astype("f4")
            .view("c8")[..., 0],
            device=device,
        )
        past = torch.stack([intensity(v[:HISTORY, i], a[i]) for i in range(c)])
        independent = [StreamSearch(a[i], q[i], weights, past[i]) for i in range(c)]
        jobs = [k(a, q, weights, past) for k in (Bank, RollingBank)]
        for block in v[HISTORY:].split(chunks):
            ref = torch.stack([job(block[:, i]) for i, job in enumerate(independent)])
            for job in jobs:
                np.testing.assert_allclose(
                    job(block).cpu(), ref.cpu(), rtol=5e-5, atol=5e-5
                )
        with self.assertRaises(ValueError):
            jobs[1](v[:513])
