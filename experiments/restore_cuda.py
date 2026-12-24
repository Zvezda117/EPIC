"""Restore only the 2026-12-24 CUDA products. No network access or credentials."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ALLOWED = {
    "experiments/cuda_cadence/results",
    "experiments/cuda_cadence/early_lwa",
    "experiments/cuda_cadence/ascend",
    "experiments/transient_search/results",
    "experiments/height_support/results",
}


def verify(data, info, name):
    if len(data) != info["size"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch. Kept existing files. Check {name}")


def restore(package=None, check=False):
    manifest = json.loads((HERE / "cuda_archive.json").read_text())
    files = manifest["files"]
    missing = []
    for name, info in files.items():
        dst = ROOT / name
        if (
            Path(name).parent.as_posix() not in ALLOWED
            or dst.suffix not in {".pdf", ".csv", ".json", ".png", ".npz"}
            or dst.resolve() != dst
        ):
            raise ValueError(f"Unexpected result location {name}")
        if dst.exists():
            verify(dst.read_bytes(), info, name)
        else:
            missing.append(name)
    if missing and check:
        raise FileNotFoundError(
            f'{len(missing)} files missing. Restore {manifest["package"]} first.'
        )
    if missing:
        package = package or ROOT / manifest["package"]
        verify(
            package.read_bytes(), manifest["distribution"][manifest["package"]], package
        )
        with ZipFile(package) as z:
            if sorted(z.namelist()) != sorted([*files, "SHA256SUMS"]):
                raise ValueError("Unexpected ZIP contents")
            ready = {name: z.read(name) for name in missing}
            for name, data in ready.items():
                verify(data, files[name], name)
        for name, data in ready.items():
            dst = ROOT / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as stream:
                stream.write(data)
            verify(dst.read_bytes(), files[name], name)
    print(f"{len(missing)} restored, {len(files)} verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", nargs="?", type=Path, help="Path to the results ZIP")
    p.add_argument("--check", action="store_true", help="Verify existing files only")
    args = p.parse_args()
    restore(args.package, args.check)
