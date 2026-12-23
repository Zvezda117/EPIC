"""Acquire the published EDA2 template from a pinned BLINK commit and verify it."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

COMMIT = "e3987ed92c507133a299f18578d49424054c10d6"
URL = f"https://codeload.github.com/PaCER-BLINK-Project/imager/tar.gz/{COMMIT}"
PREFIX = f"imager-{COMMIT}/scripts/simul/eda2/20230205/templates/"
MANIFEST = Path(__file__).with_name("eda_sources.json")


def check(data, item):
    return (
        len(data) == item["size"] and hashlib.sha256(data).hexdigest() == item["sha256"]
    )


def acquire(root, archive=None, offline=False):
    items = json.loads(MANIFEST.read_text())
    wanted = {}
    for name, item in items.items():
        dest = root / name
        if dest.exists():
            if not check(dest.read_bytes(), item):
                raise ValueError(f"Unexpected local content in {dest}")
        else:
            wanted[name] = item
    if not wanted:
        return
    if offline and archive is None:
        raise ValueError(f"Missing local entries: {list(wanted)}")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        if archive is None:
            archive = Path(temp) / "blink.tar.gz"
            env = {
                k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")
            }
            env.update(NO_PROXY="*", no_proxy="*")
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--noproxy",
                    "*",
                    "--proxy",
                    "",
                    "--proto",
                    "=https",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "240",
                    "--max-filesize",
                    "50000000",
                    "--output",
                    str(archive),
                    URL,
                ],
                check=True,
                env=env,
            )
        with tarfile.open(archive, "r:gz") as block:
            for name, item in wanted.items():
                member = block.getmember(PREFIX + name)
                if not member.isfile() or member.size != item["size"]:
                    raise ValueError(name)
                data = block.extractfile(member).read()
                if not check(data, item):
                    raise ValueError(name)
                dst = root / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open("xb") as stream:
                    stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, help="Use an existing BLINK tarball")
    parser.add_argument("--check", action="store_true", help="Offline mode")
    args = parser.parse_args()
    acquire(args.root, args.archive, args.check)
    print("Verified all 17 template files")
