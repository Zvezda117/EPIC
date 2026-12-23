import importlib.util
import os
import sys
from unittest.mock import patch
from pathlib import Path
import unittest
import numpy as np

if importlib.util.find_spec("triton") is None:
    raise unittest.SkipTest("CUDA benchmark helpers require Triton")

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)
from measure import orders, quantiles
from probes import ring, quantized


class MetricTests(unittest.TestCase):
    def test_fx_selection(self):
        from study import ROOT, fx_library

        with patch.dict(os.environ, {"EPIC_FX_LIBRARY": "~/alt/libfx.so"}):
            self.assertEqual(fx_library(), Path("~/alt/libfx.so").expanduser().resolve())
        with patch.dict(os.environ, {"EPIC_FX_LIBRARY": ""}):
            self.assertEqual(fx_library(), ROOT / "src/fx/libepic_fx.so")

    def test_balanced(self):
        for rep in range(3):
            keys = list("abcd")
            slots = np.array(orders(keys, rep))
            self.assertEqual(slots.shape, (16, 4))
            for k in keys:
                np.testing.assert_array_equal((slots[4:] == k).sum(0), 3)
        rows = [
            dict(dataset="X", frames=1, method="a", rep=i, ms=float(i + j))
            for i in range(3)
            for j in range(12)
        ]
        self.assertEqual(quantiles(rows)[0]["median_ms"], 6.5)
        with self.assertRaises(ValueError):
            quantiles(rows[:-1])

    def test_offgrid_and_rounding(self):
        lm = ring(45)
        self.assertEqual(lm.shape, (360, 2))
        np.testing.assert_allclose(np.sum(lm**2, axis=1), 0.5)
        self.assertGreater(abs(lm).min(), 0)
        a = np.array([0.6 + 1.2j, 0.01 - 0.012j])
        b = quantized(a)
        np.testing.assert_array_equal(b.real, a.real.astype("f2"))
        np.testing.assert_array_equal(b.imag, a.imag.astype("f2"))


if __name__ == "__main__":
    unittest.main()
