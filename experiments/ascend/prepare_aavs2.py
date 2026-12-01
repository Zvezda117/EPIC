"""Prepare a center-channel dual-polarization AAVS2 replay from Zenodo 10039078.

Fetch the three published files with their fixed Zenodo MD5 checksums:
  python prepare_aavs2.py --download --data-dir /tmp/aavs2 --output /tmp/full.npz
  python prepare_aavs2.py --data-dir /tmp/aavs2 --reference-flags --output /tmp/flags.npz
  python compare_aavs2.py --data-dir /tmp/aavs2 --input /tmp/flags.npz --npu /tmp/npu.npz
Every input may also be fetched from https://zenodo.org/records/10039078. All paths
under --data-dir use their published names. The default reproduces the
published integration. Use --frames 64 for a shorter imaging smoke test.
The 32-point forward FFT is unwindowed. The zero-offset bin has both the true
sampled RF and UVFITS header RF of 159375000 Hz. Neighboring bins do not:
sample cadence gives 28.935185 kHz, while UVFITS declares 24.41406 kHz.
The station converter Lfile2uvfits_eda.sh sets BANDWIDTH to 0.78125 MHz;
its sibling volt2uv.sh truncates the first timestamp to a whole second.
UVFITS JD decodes to 04:47:39.070 UTC, consistent with a nominal midpoint
after the truncated second. The recorded first sample is 04:47:39.852110 UTC.
We identify the matching window by numerical correlation and station code.

Station script: https://github.com/ska-sci-ops/aavs-calibration/blob/d2da2453087dda8ddaeb27cea0c4319b044580b9/volt2uv.sh
Correlator: https://github.com/MWATelescope/corr_GPU/blob/6f0beba805c49987fc36431cfe7d3524fe9470ff/corr_gpu_complex.cu
Its default batch of 25 overshoots the requested 4096 frames to 4100.
The zero-offset complex voltage is exactly sum(x)/sqrt(32). This leaves
raw receiver phases and gains untouched. The reference comparison applies
the published geometric phase to baseline products and masks UVFITS weights.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import os
import shutil
import tempfile
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener, getproxies
from public_download import open_public
from pathlib import Path

import h5py
import numpy as np


RAW = "channel_cont_20221130_17259_0.hdf5"
POSITIONS = "antenna_locations_aavs2.txt"
UVFITS = "chan_204_20221130T04473900.uvfits"
CALIBRATION = "chan_204_20221130T04473900.uv_aver_phc.zip"
CHECKSUMS = {
    CALIBRATION: "0c33169de2db1daa573a591ce5ee03c1",
    RAW: "a41429a72888b59df3d9a9d769fcdf07",
    POSITIONS: "f31ba56129ad3706e59b9b7f8a6076a2",
    UVFITS: "8fc5f766e62270b84d020121349a1542",
}
FFT_LENGTH = 32
INTEGRATION_FRAMES = 4100
CENTER_HZ = 159375000.0


def file_md5(path):
    with path.open("rb") as stream:
        digest = hashlib.md5()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# Byte lengths in the v2 record metadata. Both files support HTTP Range.
LARGE_FILES = {RAW: 287325784, UVFITS: 51217920}
RANGE_BYTES = 8 << 20


def download_ranges(path, name):
    """Validate byte intervals independently and verify the assembled file upstream."""
    size = LARGE_FILES[name]
    direct = build_opener(ProxyHandler({})).open
    routes = [direct, build_opener().open] if getproxies() else [direct]
    url = f"https://zenodo.org/records/10039078/files/{name}?download=1"

    def read_range(start, open_route, probe):
        end = min(size, start + RANGE_BYTES) - 1
        request = Request(
            f"{url}&offset={start}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        expected = f"bytes {start}-{end}/{size}"
        with open_route(request, timeout=20 if probe else 90) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected
            ):
                raise OSError(f"Unexpected HTTP range for {name}: expected {expected}")
            contents = bytearray()
            began = time.monotonic()
            while len(contents) < end - start + 1:
                block = response.read1(1 << 16)
                if not block:
                    raise OSError(f"Incomplete HTTP range for {name} at byte {start}")
                contents.extend(block)
                if (
                    probe
                    and time.monotonic() - began > 15
                    and len(contents) < end - start + 1
                ):
                    raise TimeoutError(
                        "Direct transfer is slow, trying the configured proxy"
                    )
            if len(contents) != end - start + 1 or response.read(1):
                raise OSError(f"Unexpected range length for {name} at byte {start}")
        with path.open("r+b") as out:
            out.seek(start)
            out.write(contents)

    def transfer(start, choices, first=False):
        for attempt in range(3):
            for route in choices:
                try:
                    read_range(
                        start,
                        route,
                        first and route is direct and len(choices) > 1 and attempt == 0,
                    )
                    return route
                except HTTPError as error:
                    if error.code not in (403, 407, 408, 429, 500, 502, 503, 504):
                        raise
                    if error.code == 429:
                        time.sleep(int(error.headers.get("Retry-After", "60")))
                    last_error = error
                except (OSError, URLError, IncompleteRead) as error:
                    last_error = error
            if attempt < 2:
                time.sleep(2**attempt)
        raise OSError(f"Could not fetch {name} at byte {start}") from last_error

    with path.open("wb") as out:
        out.truncate(size)
    # Probe an actual 8 MiB range. Header success alone does not establish
    # the route can sustain a data transfer. Keep the verified interval.
    preferred = transfer(0, routes, first=True)
    choices = [preferred] + [route for route in routes if route is not preferred]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(
            lambda start: transfer(start, choices),
            range(RANGE_BYTES, size, RANGE_BYTES),
        ):
            pass


def download_inputs(directory, names=(RAW, POSITIONS, UVFITS)):
    """Download to a local temporary file, verify and atomically publish."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (directory / name).exists():
            checked(directory, name)
            continue
        url = f"https://zenodo.org/api/records/10039078/files/{name}/content"
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            temp = Path(scratch) / name
            if name in LARGE_FILES:
                download_ranges(temp, name)
            else:
                with open_public(url, timeout=90) as response, temp.open("wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
            checked(temp.parent, name)
            os.replace(temp, directory / name)


def checked(directory, name):
    path = directory / name
    if file_md5(path) != CHECKSUMS[name]:
        raise ValueError(f"Official Zenodo checksum mismatch for {path}")
    return path


POLS = ("XX", "YY", "XY", "YX")
LEFT = (0, 1, 0, 1)
RIGHT = (0, 1, 1, 0)


def uv_reference(directory):
    from astropy.io import fits
    from astropy.time import Time

    positions = checked(directory, POSITIONS)
    enu = np.loadtxt(positions, usecols=(1, 2, 3))
    ids = np.loadtxt(positions, usecols=0, dtype=str)
    with fits.open(checked(directory, UVFITS)) as f:
        primary, an = f[0], f["AIPS AN"].data
        n = len(enu)
        np.testing.assert_array_equal(an["ANNAME"], ids)
        np.testing.assert_array_equal(an["NOSTA"], np.arange(1, n + 1))
        np.testing.assert_array_equal(an["POLTYA"], np.repeat("X", n))
        np.testing.assert_array_equal(an["POLTYB"], np.repeat("Y", n))
        h = primary.header
        stokes_codes = h["CRVAL3"] + (np.arange(1, 5) - h["CRPIX3"]) * h["CDELT3"]
        np.testing.assert_array_equal(stokes_codes, [-5, -6, -7, -8])
        if h["CRPIX4"] != 17 or h["CRVAL4"] != CENTER_HZ:
            raise ValueError("Expected RF center in UVFITS bin 17")
        g = primary.data
        encoded = np.asarray(g.par("BASELINE"), np.int64)
        extended = encoded >= 65536
        code = np.where(extended, encoded - 65536, encoded)
        divisor = np.where(extended, 2048, 256)
        i, j = code // divisor - 1, code % divisor - 1
        if set(zip(i, j)) != set(zip(*np.triu_indices(n))):
            raise ValueError(
                "UVFITS does not contain the unique upper-triangle baselines"
            )
        if len(np.unique(g.par("DATE"))) != 1 or len(i) != n * (n + 1) // 2:
            raise ValueError("Expected one integrated visibility per baseline")
        julian_date = np.float64(g.par("DATE")[0])
        q = g.data[:, 0, 0, 16, :, :].astype(np.float64)
        vis = q[..., 0] + 1j * q[..., 1]
        weight = q[..., 2]
        phase = np.exp(-2j * np.pi * CENTER_HZ * g.par("WW").astype(np.float64))
        metadata = dict(
            uvfits_jd=float(julian_date),
            uvfits_utc=Time(julian_date, format="jd").utc.isot,
            header_bin_width_hz=h["CDELT4"],
            sample_derived_bin_width_hz=1.0 / (1.08e-6 * FFT_LENGTH),
        )
    valid = weight > 0
    feed = np.zeros((n, 2), bool)
    auto = i == j
    feed[i[auto]] = valid[auto, :2]
    for k, (a, b) in enumerate(zip(LEFT, RIGHT)):
        mask = feed[i, a] & feed[j, b]
        if k == 3:
            mask &= ~auto  # the writer omits redundant YX on all autocorrelations
        np.testing.assert_array_equal(mask, valid[:, k])
    return i, j, vis, weight, phase, feed, enu, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--download", action="store_true", help="fetch and verify missing public inputs"
    )
    parser.add_argument("--frames", type=int, default=INTEGRATION_FRAMES)
    parser.add_argument(
        "--reference-flags",
        action="store_true",
        help="zero individual feeds excluded by publisher weight flags",
    )
    args = parser.parse_args()
    if not 1 <= args.frames <= INTEGRATION_FRAMES:
        parser.error(f"--frames must lie within [1, {INTEGRATION_FRAMES}]")
    if args.download:
        download_inputs(args.data_dir)
    enu = np.loadtxt(checked(args.data_dir, POSITIONS), usecols=(1, 2, 3))
    if enu.shape != (256, 3):
        raise ValueError("Expected 256 ENU antenna positions")
    with h5py.File(checked(args.data_dir, RAW)) as f:
        d = f["chan_/data"]
        attrs = f["root"].attrs
        if (
            d.shape != (262144, 512)
            or d.dtype.names != ("real", "imag")
            or attrs["channel_id"] != 204
            or attrs["tsamp"] != 1.08e-6
        ):
            raise ValueError("Unexpected channel configuration")
        start = f["sample_timestamps/data"][0].item()
        voltage = np.empty((args.frames, 1, 256, 2), dtype=np.complex64)
        for begin in range(0, args.frames, 128):
            end = min(begin + 128, args.frames)
            raw = d[begin * FFT_LENGTH : end * FFT_LENGTH]
            # Integer sums are exact. Accumulate before casting to complex64.
            frame_shape = (end - begin, FFT_LENGTH, 256, 2)
            re = raw["real"].reshape(frame_shape).sum(axis=1, dtype=np.int32)
            im = raw["imag"].reshape(frame_shape).sum(axis=1, dtype=np.int32)
            voltage[begin:end, 0] = (re + 1j * im) / np.sqrt(FFT_LENGTH)
    if args.reference_flags:
        feeds = uv_reference(args.data_dir)[5]
        voltage *= feeds[None, None, :, :]
    metadata = {"reference_flags": True} if args.reference_flags else {}
    np.savez(
        args.output,
        **metadata,
        voltage=voltage,
        enu_m=enu,
        freq_hz=np.array([CENTER_HZ]),
        frame_count=args.frames,
        fft_length=FFT_LENGTH,
        sample_start=0,
        sample_start_unix=start,
        sample_interval_s=1.08e-6,
    )
    print(f"{args.output} {voltage.shape}, {args.frames * FFT_LENGTH * 1.08e-6:.8f} s")


if __name__ == "__main__":
    main()
