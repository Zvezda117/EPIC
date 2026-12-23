"""Fetch exact LWA1 LH011/36 observation fragments with direct HTTPS connections."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

SOURCES = Path(__file__).with_name("lwa_sources.json")


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]


def fetch(path, item):
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update(no_proxy="*", NO_PROXY="*")
    args = [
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
        "20",
        "--max-time",
        "1200",
        "--max-filesize",
        str(item["size"]),
        "--proto",
        "=https",
        "--write-out",
        "%{http_code}",
    ]
    expected = "200"
    if "offset" in item:
        expected = "206"
        offset = item["offset"]
        args += ["--range", f'{offset}-{offset + item["size"] - 1}']
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        part = Path(temp) / path.name
        cmd = args + ["--output", str(part), item["url"]]
        status = subprocess.check_output(cmd, text=True, env=env)
        if status != expected or not verify(part, item):
            raise ValueError(f"{path} returned {status}, failed file verification")
        part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify local copies without network access",
    )
    args = parser.parse_args()
    if not args.check:
        args.root.mkdir(parents=True, exist_ok=True)
    for name, item in json.loads(SOURCES.read_text()).items():
        path = args.root / name
        if not verify(path, item):
            if args.check or path.exists():
                raise ValueError(f"Missing or mismatched {path}")
            fetch(path, item)
        print(name, item["size"], item["sha256"], flush=True)


if __name__ == "__main__":
    main()
