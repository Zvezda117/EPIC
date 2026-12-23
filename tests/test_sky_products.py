import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sky_validation")
)


class ProductTest(unittest.TestCase):
    @unittest.skipUnless(
        any(
            (
                Path(__file__).resolve().parents[1]
                / "experiments/sky_validation/results"
            ).glob("*.fits")
        ),
        "Archived sky FITS required. See RESULTS.md",
    )
    def test_shipped_products_and_missing_tail(self):
        from sky_audit import audit, read, check_cases, RESULTS

        summary = audit(RESULTS)
        self.assertEqual(summary["primary_hits_before"], 0)
        self.assertEqual(summary["tail_hits_after"], 32)
        self.assertEqual(summary["offset_control_hits"], 0)
        rows = read(RESULTS / "subtraction.csv")
        for bad in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                check_cases(bad)

    def test_sin_wcs_and_left_east(self):
        from products import celestial, plane
        from survey import positions
        from sky import directions

        t = 1574481585.1157792
        lm, idx = directions(64, 0.5, 45)
        w = celestial(t, 0.5, 64)
        row, col = np.divmod(idx, 64)
        self.assertLess(
            w.pixel_to_world(64 - col, row).separation(positions(lm, t)).deg.max(), 0.02
        )
        a = plane(lm[:, 0], idx, 64)
        np.testing.assert_equal(a[row, 64 - col], lm[:, 0])
        self.assertGreater(a[32, 31], a[32, 33])
        self.assertTrue(np.isnan(a[0, 0]))


if __name__ == "__main__":
    unittest.main()
