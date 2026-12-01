"""Fetch exact RDV70 station members by checked HTTP byte ranges; keep resumable parts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import Request, ProxyHandler, build_opener

URL = "https://ftp.mpifr-bonn.mpg.de/vlbiarchive/DiFX_testdata/rdv70.tar"
TAR_SIZE = 3856578560
# tar member payload offsets, sizes, and on-disk framing (32 tracks at 16 MS/s).
STATIONS = {
    "KK": (1211904, 640000000, "mark4"),
    "KP": (641212416, 645120000, "vlba"),
    "LA": (1286332928, 645120000, "vlba"),
    "NL": (1931453440, 645120000, "vlba"),
    "NY": (2576573952, 640000000, "mark4"),
    "ON": (3216574464, 640000000, "mark4"),
}


def digest_of(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_range(request, start, end, dest):
    last_error = None
    for handler in [ProxyHandler({}), ProxyHandler()]:
        try:
            with (
                build_opener(handler).open(request, timeout=75) as response,
                dest.open("wb") as out,
            ):
                if (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{TAR_SIZE}"
                ):
                    raise ValueError(f"Unexpected archive range {start}-{end}")
                shutil.copyfileobj(response, out, 1 << 20)
            if dest.stat().st_size != end - start + 1:
                raise ValueError("Truncated archive range")
            return
        except (OSError, ValueError) as err:
            last_error = err
    raise last_error


def fetch_metadata(folder):
    config = Path(__file__).resolve().parents[2] / "results" / "rdv70_sx.json"
    manifest = json.loads(config.read_text())["provenance"]
    extra = {
        "README": (
            512,
            611,
            "cdba666abe7739db626db847ee024d7ff1405f8bcba1c96b1cba5704e1554747",
        ),
        "reference_1.difxlog": (
            1117184,
            17360,
            "e5a6d86d17ae5eff8d072efa7967948d10714914dd66fc56d60f642facc3c195",
        ),
        "reference_1.flag": (
            1135104,
            2,
            "9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa",
        ),
    }
    for name, (offset, size, digest) in extra.items():
        manifest[name] = dict(tar_offset=offset, size=size, sha256=digest)
    folder.mkdir(parents=True, exist_ok=True)
    for name in [
        "rdv70.vex",
        "reference_1.input",
        "reference_1.im",
        "DIFX_54656_074996.s0000.b0000",
        *extra,
    ]:
        item = manifest[name]
        path = folder / name
        start = item["tar_offset"]
        end = start + item["size"] - 1
        if path.is_file() and digest_of(path) == item["sha256"]:
            continue
        with TemporaryDirectory(dir=folder) as tmp:
            dest = Path(tmp) / name
            request = Request(URL, headers={"Range": f"bytes={start}-{end}"})
            download_range(request, start, end, dest)
            if digest_of(dest) != item["sha256"]:
                raise ValueError(f"Metadata digest mismatch: {name}")
            dest.replace(path)


def fetch_one(root, station, offset, length):
    base, _, _ = STATIONS[station]
    path = root / f"{station}.{offset}.{length}.part"
    if path.exists() and path.stat().st_size == length:
        return
    start, end = base + offset, base + offset + length - 1
    request = Request(URL, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with TemporaryDirectory(dir=root) as tmp:
                partial = Path(tmp) / "part"
                download_range(request, start, end, partial)
                partial.replace(path)
            return
        except (OSError, ValueError):
            if attempt == 3:
                raise
            sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--reference-dir",
        type=Path,
        help="retrieve hashed reference, model, VEX, README, log and flag files",
    )
    args = p.parse_args()
    if args.reference_dir:
        fetch_metadata(args.reference_dir)
    frozen = Path(__file__).with_name("station_members.json")
    expected = (
        json.loads(frozen.read_text())["station_members"] if frozen.is_file() else {}
    )
    if expected and all(
        (args.cache / d["member"]).is_file()
        and digest_of(args.cache / d["member"]) == d["sha256"]
        for d in expected.values()
    ):
        if args.manifest:
            args.manifest.write_text(frozen.read_text())
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for part in range(80):
        for name, (_, size, fmt) in STATIONS.items():
            chunk = size // 80
            jobs.append((args.cache, name, part * chunk, chunk))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda job: fetch_one(*job), jobs))
    results = {}
    for name, (off, length, fmt) in STATIONS.items():
        filename = f"RDV70-{name}-00205015.{fmt}"
        path = args.cache / filename
        digest = hashlib.sha256()
        with TemporaryDirectory(dir=args.cache) as tmp:
            temp = Path(tmp) / filename
            with temp.open("wb") as out:
                for root, stat, start, count in jobs:
                    if stat != name:
                        continue
                    piece = root / f"{name}.{start}.{count}.part"
                    with piece.open("rb") as f:
                        for block in iter(lambda: f.read(1 << 20), b""):
                            digest.update(block)
                            out.write(block)
            if temp.stat().st_size != length:
                raise ValueError(f"Incorrect station length: {name}")
            if expected and digest.hexdigest() != expected[name]["sha256"]:
                raise ValueError(
                    f"Full archive SHA-256 mismatch for {name} in {args.cache}"
                )
            temp.replace(path)
        results[name] = dict(
            member=filename, tar_offset=off, bytes=length, sha256=digest.hexdigest()
        )
    if args.manifest:
        args.manifest.write_text(
            json.dumps({"url": URL, "station_members": results}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
