import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)


@unittest.skipUnless(
    os.getenv("EPIC_FIELD_TEST_DEVICE", "").startswith("cuda:"),
    "requires explicit CUDA device",
)
class PrecisionTest(unittest.TestCase):
    def test_transform_precision_and_normalization(self):
        import torch
        from mixed import MixedImager, configure, design_window

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        ap = design_window(np.zeros((2, 3)))
        grid = torch.zeros((1, 2, 64, 64), device=device, dtype=torch.complex64)
        grid[0, 0, 0, 0] = 1.0001 - 2.0001j
        grid[0, 1, 16, 0] = 1.0j
        expected = torch.fft.ifft2(
            grid.to(torch.complex32).to(torch.complex64), norm="forward"
        )
        for kind, dtype in (("grid16", torch.complex64), ("fft16", torch.complex32)):
            job = MixedImager(ap, device, kind)
            with patch.object(torch.fft, "ifft2", wraps=torch.fft.ifft2) as fft:
                got = job._transform(grid)
                self.assertEqual(fft.call_args.args[0].dtype, dtype)
            torch.testing.assert_close(got, expected, rtol=0, atol=1e-6)
        with self.assertRaises(ValueError):
            MixedImager(ap, device, "typo")

    def test_against_voltage_reference_and_overflow(self):
        from mixed import (
            MixedImager,
            configure,
            design_window,
            project,
            covariance,
            errors,
        )

        device = os.environ["EPIC_FIELD_TEST_DEVICE"]
        configure(device)
        rng = np.random.default_rng(273)
        ap = design_window(rng.uniform(-1.0, 1.0, (17, 3)) * [1, 1, 0.075])
        v = rng.standard_normal((35, 17, 2, 2)).astype("f").view("c8")[..., 0]
        for kind in ("grid16", "fft16"):
            job = MixedImager(ap, device, kind)
            ref = project(ap.response(job.lm), covariance(v))
            self.assertLess(max(errors(job.image(v), ref)), 0.02)
            with self.assertRaises(ValueError):
                job.image(v * 1e8)


if __name__ == "__main__":
    unittest.main()
