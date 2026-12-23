"""Restore the immutable EPIC experiment results from a local archive without credentials."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def restore(package, check):
    manifest = json.loads((HERE / "result_archive.json").read_text())
    missing = []
    for name, item in manifest["files"].items():
        dst = ROOT / name
        if not dst.resolve().is_relative_to(HERE) or "results" not in dst.parts:
            raise ValueError(name)
        if dst.exists():
            if sha(dst) != item["sha256"]:
                raise ValueError(f"Existing file differs, kept unchanged: {name}")
        else:
            missing.append((name, dst, item))
    if missing and check:
        raise FileNotFoundError(
            f'{len(missing)} missing. Restore {manifest["package"]} first.'
        )
    if missing:
        package = package or ROOT / manifest["package"]
        if sha(package) != manifest["sha256"]:
            raise ValueError(f'Wrong archive, expected {manifest["package"]}')
        with ZipFile(package) as archive:
            for name, dst, item in missing:
                data = archive.read(name)
                if (
                    len(data) != item["size"]
                    or hashlib.sha256(data).hexdigest() != item["sha256"]
                ):
                    raise ValueError(f"Corrupt result: {name}")
                dst.parent.mkdir(exist_ok=True, parents=True)
                with dst.open("xb") as f:
                    f.write(data)
    print(f'{len(missing)} restored, {len(manifest["files"])} verified.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Check installed results without writing."
    )
    args = parser.parse_args()
    restore(args.archive, args.check)
