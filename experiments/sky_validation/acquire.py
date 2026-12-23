"""Download only the selected public archive via a process-local direct connection."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import ProxyHandler, build_opener

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matches(path, entry):
    return (
        path.is_file()
        and path.stat().st_size == entry["bytes"]
        and sha(path) == entry["sha256"]
    )


def acquire(folder, offline=False):
    direct = build_opener(ProxyHandler({}))
    for name, entry in SOURCES.items():
        out = folder / name
        if matches(out, entry):
            continue
        if out.exists() or offline:
            raise ValueError(f"missing or different file: {out}")
        out.parent.mkdir(exist_ok=True, parents=True)
        part = out.with_name(out.name + ".part")
        with direct.open(entry["url"], timeout=90) as response, part.open("wb") as dest:
            shutil.copyfileobj(response, dest, length=1024**2)
        if not matches(part, entry):
            raise ValueError(f"archive mismatch: {part}")
        part.replace(out)
    print(f"Verified {len(SOURCES)} files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    acquire(a.folder, a.offline)
