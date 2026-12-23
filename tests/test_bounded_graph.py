from pathlib import Path
import os
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/bounded_window"))


@unittest.skipUnless(
    os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda:"),
    "requires explicit CUDA",
)
class ReplayTests(unittest.TestCase):
    def test_reuse_changes_output_and_checks_shape(self):
        from resident import capture
        from study import (
            configure,
            aperture,
            covariance,
            exact_field,
            project,
            directions,
            errors,
        )
        import torch

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(46)
        xyz = rng.normal(size=(19, 3)) * [1, 1, 0.065]
        lm = directions(64, 0.5, 45.0)[0]
        ap = aperture(xyz, "square")
        v = (rng.normal(size=(67, 19, 2)) + 1j * rng.normal(size=(67, 19, 2))).astype(
            "c8"
        )
        x = torch.as_tensor(v, device=device)
        for method in ("FX", "DFT", "FFT"):
            plan = capture(method, ap, xyz, x)
            a = ap.response(lm) if method == "FFT" else exact_field(xyz, lm)
            for coeff in (1.0, 0.25):
                x.copy_(torch.as_tensor(v * coeff, device=device))
                got = plan().cpu().numpy()
                self.assertLess(
                    max(errors(got, project(a, covariance(v * coeff)))), 1e-5
                )
        with self.assertRaises(ValueError):
            capture("FX", ap, xyz, x[:, :-1])


if __name__ == "__main__":
    unittest.main()
