"""Retrieve only the 11:30 UTC TBN fragment and its three observation records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lwa_sky"))
from acquire_lwa import SOURCES, fetch, verify

NAMES = (
    "SSMIF_131031.txt",
    "LH011_140414_1100_0036_TBN.sdf",
    "LH011_0036.tgz",
    "lwa_1800.tbn",
)


def fragment(path, item, workers):
    """Assemble disjoint HTTPS byte ranges and verify the whole pinned fragment."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.lower().endswith("_proxy") and k.lower() != "proxy_url"
    }
    env.update(no_proxy="*", NO_PROXY="*")
    chunk_size = 2_000_000
    parts = path.with_suffix(".parts")
    parts.mkdir(exist_ok=True)

    def get(start):
        dst = parts / f"{start:09d}"
        n = min(chunk_size, item["size"] - start)
        first = item["offset"] + start
        if not (dst.exists() and dst.stat().st_size == n):
            with tempfile.TemporaryDirectory(dir=parts) as temp:
                part = Path(temp) / dst.name
                cmd = [
                    "curl",
                    "-q",
                    "--noproxy",
                    "*",
                    "--proxy",
                    "",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    "30",
                    "--retry",
                    "2",
                    "--max-time",
                    "300",
                    "--max-filesize",
                    str(n),
                    "--proto",
                    "=https",
                    "--write-out",
                    "%{http_code}",
                    "--range",
                    f"{first}-{first + n - 1}",
                    "--output",
                    str(part),
                    item["url"],
                ]
                status = subprocess.check_output(cmd, text=True, env=env)
                if status != "206" or part.stat().st_size != n:
                    raise ValueError(f"Bad HTTP range at {first}")
                part.replace(dst)
            print(f"Verified range length at offset {start}", flush=True)
        return dst

    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(get, range(0, item["size"], chunk_size)))
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        assembled = Path(temp) / path.name
        with assembled.open("wb") as stream:
            for entry in files:
                with entry.open("rb") as source:
                    shutil.copyfileobj(source, stream)
        if not verify(assembled, item):
            raise ValueError(f"{path} failed SHA-256, check {parts}")
        assembled.replace(path)


def acquire(root, check=True, workers=4):
    files = json.loads(SOURCES.read_text())
    if not check:
        root.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        path, item = root / name, files[name]
        if not check and not path.exists():
            if "offset" in item:
                fragment(path, item, workers)
            else:
                fetch(path, item)
        if not verify(path, item):
            raise ValueError(f"Missing or mismatched input {path}")
        print(name, item["size"], item["sha256"], flush=True)
    return {name: files[name] for name in NAMES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    acquire(args.data, check=args.check, workers=args.workers)
