import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)
from study import errors, summarize
from tart import spectrum


class StudyTests(unittest.TestCase):
    def test_relative_error_and_missing_hand(self):
        r = np.array([[1.0, 0.0, 1e-18, 0.0], [2.0, 0.0, 0.0, 0.0]])
        np.testing.assert_allclose(errors(1.5 * r, r), [0.5, 0, 0.5, 0])
        for val in (1e-18, np.nan):
            im = r.copy()
            im[0, 1] = val
            with self.assertRaises(ValueError):
                errors(im, r)
        with self.assertRaises(ValueError):
            errors(r * 0, r * 0)

    def test_max_before_quantile(self):
        rows = [
            dict(dataset="a", method="b", ch=ch, plane=p, total=e, matched=None)
            for ch, p, e in [
                (0, "XX", 0.1),
                (0, "YY", 0.9),
                (1, "XX", 0.2),
                (1, "YY", 0.3),
            ]
        ]
        result = summarize(rows)[0]
        self.assertAlmostEqual(result["median"], 0.6)
        self.assertEqual(result["worst"], 0.9)
        self.assertEqual(result["channels"], 2)
        with self.assertRaises(ValueError):
            summarize(rows + rows)

    def test_parseval_and_bit_order(self):
        bits = np.zeros((24, 1024), np.uint8)
        bits[:, 0] = 1
        v = spectrum(np.packbits(bits, axis=1))
        self.assertEqual(v.shape, (1, 513, 24, 2))
        np.testing.assert_allclose(v[0, 1:, 0, 0], 2 / 32)
        np.testing.assert_array_equal(v[..., 1], 0)


if __name__ == "__main__":
    unittest.main()
