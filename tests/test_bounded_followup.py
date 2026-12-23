import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

if importlib.util.find_spec("triton") is None:
    raise unittest.SkipTest("CUDA benchmark helpers require Triton")

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)
from followup import array_case, voltage_oracle, matched_windows
from study import directions, exact_field, project, covariance


class ExtraTests(unittest.TestCase):
    def test_voltage_oracle_and_nested_geometry(self):
        xyz, v = array_case(128, 32, 32)
        wide, full = array_case(512, 64, 32)
        np.testing.assert_array_equal(xyz, wide[:128])
        np.testing.assert_array_equal(v, full[:32, :128])
        a = exact_field(xyz, directions(64, 0.5, 45.0)[0][::9])
        np.testing.assert_allclose(
            voltage_oracle(a, v), project(a, covariance(v)), atol=1e-10
        )
        with self.assertRaises(ValueError):
            array_case(1025, 64, 32)

    def test_same_peak_gain(self):
        xyz, _ = array_case(128, 32, 42)
        ap = matched_windows(xyz)
        self.assertEqual(len(ap), 3)
        lm = np.array([[np.sqrt(0.5), 0.0]])
        peaks = [a.inverse(lm)[0] ** 2 for a in ap.values()]
        np.testing.assert_allclose(peaks, 21.708085870542746, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
