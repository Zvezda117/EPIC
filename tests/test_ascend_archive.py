from pathlib import Path
import hashlib
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from restore_910c import digest, join, restore  # noqa: E402


def info(data):
    return dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())


class ArchiveTest(unittest.TestCase):
    def test_join_and_repeat(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.002").write_bytes(b"cd")
            (root / "a.001").write_bytes(b"ab")
            batch = {
                "a": dict(
                    **info(b"abcd"), parts={p.name: digest(p) for p in root.iterdir()}
                )
            }
            join(batch, root)
            join(batch, root)
            self.assertEqual((root / "a").read_bytes(), b"abcd")
            (root / "a").write_bytes(b"local")
            with self.assertRaises(ValueError):
                join(batch, root)
            self.assertEqual((root / "a").read_bytes(), b"local")

    def test_restore(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            name = "experiments/ascend_bank/results/plain.bin"
            p = root / "one.zip"
            with ZipFile(p, "w") as z:
                z.writestr(name, b"abc")
            m = dict(**info(p.read_bytes()), name=p.name, files={name: info(b"abc")})
            with self.assertRaises(ValueError):
                restore(m, None, root)
            restore(m, p, root)
            restore(m, None, root)
            (root / name).write_bytes(b"new")
            with self.assertRaises(ValueError):
                restore(m, p, root)
            self.assertEqual((root / name).read_bytes(), b"new")
            with self.assertRaises(ValueError):
                restore(dict(m, files={"../results/other": info(b"abc")}), p, root)


if __name__ == "__main__":
    unittest.main()
