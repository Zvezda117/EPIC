"""Independent 2-s RR correlator for DiFX RDV70, KK–NY, two USB receiver bands.

Requires numpy, astropy and baseband (for verified Mark4 frame/track headers;
32-track 8-channel 1-bit payload unpacking below follows the VEX track table).
Rerun with --fetch to retrieve the bounded archive entries.
"""

import argparse
import hashlib
import json
import re
import shutil
import struct
import tempfile
from public_download import open_public
import urllib.request
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.time import Time
from baseband import mark4

ARCHIVE = "https://ftp.mpifr-bonn.mpg.de/vlbiarchive/DiFX_testdata/rdv70.tar"
RANGES = {
    "rdv70.vex": (4096, 343277),
    "reference_1.calc": (348160, 3144),
    "DIFX_54656_074996.s0000.b0000": (352768, 609840),
    "reference_1.im": (1136128, 46412),
    "reference_1.input": (1183232, 22841),
    # The cut begins 0.9 s into the station file and brackets the correlator window.
    "RDV70-KK-00205015.mark4.cut": (1211904 + 14400000, 35200000),
    "RDV70-NY-00205015.mark4.cut": (2576573952 + 14400000, 35200000),
}
SAMPLE_RATE = 16_000_000
LO_MHZ = np.array([8405.99, 2232.99])
FINE_HZ = np.arange(32) * 250_000
STATIONS = ((0, "KK"), (4, "NY"))
HEADER = struct.Struct("<Iiiidiii2sidddd")
SECONDS = 75016
MJD = 54656
FRAME = 64
FRAME_COUNT = 500000


def verified_range(path, start, count, expected, download):
    """Check cached and new slices against the frozen replay's SHA-256."""

    def valid(candidate):
        if not candidate.is_file() or candidate.stat().st_size != count:
            return False
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest() == expected

    if valid(path):
        return
    if not download:
        raise ValueError(
            f"Missing or incorrect SHA-256/length for {path}; rerun with --fetch"
        )
    end = start + count - 1
    req = urllib.request.Request(ARCHIVE, headers={"Range": f"bytes={start}-{end}"})
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / path.name
        with open_public(req, timeout=90) as resp, candidate.open("wb") as out:
            if (
                resp.status != 206
                or resp.headers.get("Content-Range")
                != f"bytes {start}-{end}/3856578560"
            ):
                raise ValueError(f"Invalid partial response for {path.name}")
            shutil.copyfileobj(resp, out, 1 << 20)
        if not valid(candidate):
            raise ValueError(f"Incorrect downloaded SHA-256/length for {path.name}")
        candidate.replace(path)


def fetch(root, download=True):
    root.mkdir(parents=True, exist_ok=True)
    reference = Path(__file__).with_name("results") / "rdv70_sx.json"
    manifest = json.loads(reference.read_text())["provenance"]
    for name, (start, count) in RANGES.items():
        rec = manifest[name]
        if (start, count) != (rec["tar_offset"], rec["size"]):
            raise ValueError(f"Range differs from the frozen record for {name}")
        verified_range(root / name, start, count, rec["sha256"], download)
    return manifest


def field(contents, name):
    return re.search(r"^" + re.escape(name) + r": *([^\n]+)", contents, re.M)[1].strip()


def station(root, number, name, raw=None):
    if raw is None:
        raw = root / f"RDV70-{name}-00205015.mark4.cut"
    with mark4.open(raw, "rb", ntrack=32, ref_time=Time("2008-07-09")) as f:
        h = f.find_header()
        offset = f.tell()
        start = (h.time - Time("2008-07-09")).to_value(u.s)
        if h.frame_nbytes != 80000 or h.samples_per_frame != 80000 or h.nbytes != 640:
            raise ValueError("Unexpected Mark4 packing")
        if abs(start - 75015.9) > 1e-7 or h["lsb_output"].any():
            raise ValueError("Unexpected first frame time or sideband")
        # VEX CH01 covers sign tracks 02:04:06:08, CH05 03:05:07:09.
        assert np.array_equal(h.track_assignment[:, :2, 0], np.arange(8).reshape(4, 2))
        # Check every complete frame for slips and clock/data validity.
        for i in range((raw.stat().st_size - offset) // h.frame_nbytes):
            f.seek(offset + i * h.frame_nbytes)
            frame_header = f.read_header()
            if abs(
                (frame_header.time - h.time).to_value(u.s) - i * 0.005
            ) > 1e-7 or any(
                frame_header[k].any()
                for k in [
                    "time_sync_error",
                    "communication_error",
                    "track_roll_enabled",
                ]
            ):
                raise ValueError(f"Invalid {name} frame {i}")
    words = np.memmap(
        raw, "<u4", mode="r", offset=offset, shape=((raw.stat().st_size - offset) // 4,)
    )
    inp = (root / "reference_1.input").read_text()
    im = (root / "reference_1.im").read_text().split("SCAN 0 POLY 1 MJD:")[1]
    poly_epoch = int(field(im, "SCAN 0 POLY 1 SEC"))
    coeff = np.fromstring(field(im, f"SRC 0 ANT {number} DELAY (us)"), sep=" ")
    ref_mjd = float(field(inp, f"CLOCK REF MJD {number}"))
    c0, c1 = (float(field(inp, f"CLOCK COEFF {number}/{i}")) for i in (0, 1))

    def delay_us(t):
        return (
            np.polynomial.polynomial.polyval(t - poly_epoch, coeff)
            + c0
            + c1 * ((MJD - ref_mjd) * 86400 + t)
        )

    return words, start, delay_us


def spectra(st, t):
    words, epoch, delay_us = st
    s = np.arange(FRAME)
    delay_center = delay_us(t + FRAME / 2 / SAMPLE_RATE)
    target_index = (t - epoch) * SAMPLE_RATE - delay_center * (SAMPLE_RATE / 1e6)
    first = np.rint(target_index).astype(int)
    remainder_s = (target_index - first) / SAMPLE_RATE
    sample = first[:, None] + s
    bits = (
        words[sample // 4][:, :, None] >> ((sample % 4 * 2)[:, :, None] + np.arange(2))
    ) & 1
    real = 2.0 * bits - 1.0
    # Header replaces the first 640 voltage samples of each physical Mark4 frame.
    real[sample % 80000 < 640] = 0.0
    delay0 = delay_us(t)
    change = delay_us(t + FRAME / SAMPLE_RATE) - delay0
    cycles = (delay0[:, None] + change[:, None] * s / FRAME)[:, :, None] * LO_MHZ
    rotated = real * np.exp(-2j * np.pi * np.remainder(cycles, 1))
    z = np.fft.fft(rotated, axis=1)[:, :32].transpose(0, 2, 1)
    return z * np.exp(2j * np.pi * remainder_s[:, None, None] * FINE_HZ)


def reference(root):
    data = (root / "DIFX_54656_074996.s0000.b0000").read_bytes()
    cross, auto0, auto4 = (np.empty((2, 32), complex) for _ in range(3))
    spectra_by_baseline = {261: cross, 257: auto0, 1285: auto4}
    weights = {}
    timestamps = set()
    for i in range(0, len(data), HEADER.size + 32 * 8):
        sync, version, base, mjd, sec, _, _, band, pol, _, weight, *uvw = (
            HEADER.unpack_from(data, i)
        )
        if sync != 0xFF00FF00 or version != 1 or mjd != MJD:
            raise ValueError("Unexpected DiFX SWIN header")
        timestamps.add(sec)
        if (
            base in spectra_by_baseline
            and band in (0, 4)
            and sec == SECONDS + 1
            and pol == b"RR"
        ):
            spectra_by_baseline[base][band // 4] = np.frombuffer(
                data, "<c8", 32, i + HEADER.size
            )
            weights[f"{base}/{band}"] = weight
    if len(weights) != 6:
        raise ValueError("Selected RR spectral products missing")
    return cross / np.sqrt(auto0.real * auto4.real), weights, sorted(timestamps)


def describe(q):
    return {"real": q.real.tolist(), "imag": q.imag.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    a = parser.parse_args()
    provenance = fetch(a.raw, download=a.fetch)
    # Time alignment and S/X mapping are determined without using any SWIN phases.
    stations = [station(a.raw, i, n) for i, n in STATIONS]
    calc = (a.raw / "reference_1.calc").read_text()
    itrf = np.array(
        [
            [float(field(calc, f"TELESCOPE {n} {axis} (m)")) for axis in "XYZ"]
            for n, _ in STATIONS
        ]
    )
    powers = np.zeros((2, 2, 32))
    cross = np.zeros((2, 32), complex)
    keep = 12  # one preselected interior channel from each band in the replay.
    volts = np.zeros((FRAME_COUNT, 2, 2, 2), np.complex64)
    for start in range(0, FRAME_COUNT, 2500):
        t = SECONDS + np.arange(start, start + 2500) * FRAME / SAMPLE_RATE
        z0, z4 = (spectra(st, t) for st in stations)
        cross += (z0 * z4.conj()).sum(axis=0)
        powers[0] += (abs(z0) ** 2).sum(axis=0)
        powers[1] += (abs(z4) ** 2).sum(axis=0)
        volts[start : start + len(t), :, 0, 0] = z0[:, :, keep]
        volts[start : start + len(t), :, 1, 0] = z4[:, :, keep]
    rho = cross / np.sqrt(powers[0] * powers[1])
    ref, weights, stamps = reference(a.raw)
    dot = np.sum(rho * ref.conj(), axis=1) / (
        np.linalg.norm(ref, axis=1) * np.linalg.norm(rho, axis=1)
    )
    result = dict(
        archive=ARCHIVE,
        window_utc="2008-07-09T20:50:16Z/2008-07-09T20:50:18Z",
        source="4C39.25",
        baseline="KK times conjugate(NY)",
        hand="RR",
        sideband="upper",
        provenance=provenance,
        swinnormalization="RR cross-spectrum divided by sqrt of same-time same-bin RR station auto products",
        cpu_normalization="sum of KK*conj(NY) / sqrt(sum|KK|^2 sum|NY|^2); zero-fill Mark4 header gaps",
        actual_swin_integrations_sod=stamps,
        swindataweights=weights,
        lo_mhz=LO_MHZ.tolist(),
        fine_hz=FINE_HZ.tolist(),
        time_samples=FRAME_COUNT * FRAME,
        replay_shape=list(volts.shape),
        replay_rf_hz=(LO_MHZ * 1e6 + FINE_HZ[keep]).tolist(),
        reference_rr_coherence=describe(ref),
        reconstructed_rr_coherence=describe(rho),
        normalized_spectral_inner_product=describe(dot),
        spectral_similarity_abs=abs(dot).tolist(),
        spectrum_phase_offset_deg=np.angle(dot, deg=True).tolist(),
        complex_relative_L2=(
            np.linalg.norm(rho - ref, axis=1) / np.linalg.norm(ref, axis=1)
        ).tolist(),
        sensitivity="Single baseline, two seconds. Delay, clocks and band layout are supplied by DiFX. No phase offset fitted. Scientific imaging and independent station-clock calibration untested.",
    )
    np.savez(
        a.output,
        voltage=volts,
        positions_itrf_m=itrf,
        freq_hz=LO_MHZ * 1e6 + FINE_HZ[keep],
        pol_basis="R recorded in slot 0; slot 1 has no measurement",
        cpu_cross=cross[:, keep] / FRAME_COUNT,
        difx_rr_coherence=ref[:, keep],
        cpu_rr_coherence=rho[:, keep],
    )
    a.report.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "X/S spectral similarity",
        abs(dot),
        "phase offsets deg",
        np.angle(dot, deg=True),
    )


if __name__ == "__main__":
    main()
