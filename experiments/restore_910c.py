"""Verify and restore the 910C derived products, or reassemble the optional data volumes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def match(path, entry):
    return (
        path.is_file()
        and path.stat().st_size == entry["size"]
        and digest(path) == entry["sha256"]
    )


def install(source, target, entry):
    if target.exists():
        if not match(target, entry):
            raise ValueError(f"Kept different local file {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        temp = Path(work) / "verified"
        with temp.open("wb") as out:
            for stream in source:
                with stream:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
        if not match(temp, entry):
            raise ValueError(f"Checksum mismatch {target}")
        # Link creation fails if the destination appeared while copying.
        os.link(temp, target)


def restore(manifest, package, root):
    targets = {}
    for name, entry in manifest["files"].items():
        dst = root / name
        if (
            not dst.resolve().is_relative_to((root / "experiments").resolve())
            or "results" not in dst.parts
            or dst.is_symlink()
        ):
            raise ValueError(f"Unsafe file in manifest {name}")
        if dst.exists():
            if not match(dst, entry):
                raise ValueError(f"Kept different local file {dst}")
        else:
            targets[name] = (dst, entry)
    if package:
        if not match(package, manifest):
            raise ValueError(
                f"Expected {manifest['name']} with sha256={manifest['sha256']}"
            )
        with ZipFile(package) as z:
            if sorted(z.namelist()) != sorted(manifest["files"]):
                raise ValueError("Archive file list differs")
            for name, (dst, entry) in targets.items():
                if z.getinfo(name).file_size != entry["size"]:
                    raise ValueError(f"Unexpected size {name}")
                install([z.open(name)], dst, entry)
    elif targets:
        raise ValueError(
            f"Missing {len(targets)} products. Restore {manifest['name']} first."
        )
    print("Verified", len(manifest["files"]), "files;", len(targets), "new")


def join(volumes, folder):
    found = 0
    for name, entry in volumes.items():
        dst = folder / name
        parts = entry["parts"]
        if any(Path(k).name != k for k in [name, *parts]):
            raise ValueError("Invalid volume name")
        if not dst.exists() and not any((folder / k).exists() for k in parts):
            continue
        if not dst.exists():
            for part, sha in parts.items():
                src = folder / part
                if not src.is_file() or digest(src) != sha:
                    raise ValueError(f"Missing or damaged part {src}")
        install(((folder / k).open("rb") for k in sorted(parts)), dst, entry)
        print("Verified", dst)
        found += 1
    if not found:
        raise ValueError("No recognized data volumes in this directory")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("package", nargs="?", type=Path, help="Path to the results ZIP")
    g.add_argument("--check", action="store_true")
    g.add_argument(
        "--join",
        type=Path,
        metavar="FOLDER",
        help="Join and verify one or more groups of data volumes",
    )
    a = p.parse_args()
    m = json.loads((HERE / "ascend_archive.json").read_text())
    if a.join:
        join(m["volumes"], a.join)
    else:
        restore(m, a.package, HERE.parent)
