from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/bounded_window")
)
from audit import read, verify, check_times, RESULTS


@unittest.skipUnless(
    any(
        (RESULTS / name).exists()
        for name in (
            "tart-all-513.csv",
            "ghana.csv",
            "bd-iub.csv",
            "mu-udm.csv",
            "mixed.csv",
            "samples.csv",
            "aavs2-all-32.csv",
            "aavs2-tail.csv",
        )
    ),
    "Archived channel tables required. See RESULTS.md",
)
class AuditTests(unittest.TestCase):
    def test_full_band(self):
        stats = verify(RESULTS)
        self.assertEqual(stats["channels"], 2116)
        self.assertEqual(stats["compared_planes"], 2308)
        self.assertEqual(stats["legacy_planes"], 769)
        self.assertEqual(stats["mixed_rows"], 5376)

    def test_reject_incomplete_precision_scan(self):
        from audit import check_mixed

        with self.assertRaises(ValueError):
            check_mixed([], [])
        with self.assertRaises(ValueError):
            check_mixed(
                read(RESULTS / "mixed.csv")[:-1], read(RESULTS / "mixed_summary.csv")
            )

    def test_reject_missing_or_duplicate_summary_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in RESULTS.iterdir():
                if p.name not in ("times.csv", "resident.csv"):
                    (root / p.name).symlink_to(p)
            for name in ("times.csv", "resident.csv"):
                (root / name).write_bytes((RESULTS / name).read_bytes())
            for name in ("times.csv", "resident.csv"):
                path = root / name
                lines = path.read_text().splitlines(keepends=True)
                for bad in (lines[:1], lines[:-1], lines[:-1] + lines[1:2]):
                    with self.subTest(name=name, n=len(bad)):
                        path.write_text("".join(bad))
                        with self.assertRaises(ValueError):
                            verify(root)
                path.write_text("".join(lines))

    def test_incomplete_timing(self):
        rows = read(RESULTS / "samples.csv")
        with self.assertRaises(ValueError):
            check_times(rows[:-1], 4)
        with self.assertRaises(ValueError):
            check_times(rows[:-1] + [rows[0]], 4)


if __name__ == "__main__":
    unittest.main()
