"""Replay short slices of the 2023 Psyche ATA observation (Zenodo 10003647).

Inputs in --raw: four ci16_le .sigmf-data.part prefixes of exactly 8 MiB and
matching .sigmf-meta, antenna_coordinates_enu.txt, horizons_1s.txt. The JSON
records source URLs, byte ranges, hashes and sign conventions. Only relative
fringe phase is externally predicted. Receiver phases and flux are uncalibrated.
"""

import argparse
import csv
import hashlib
import json
from public_download import open_public
import urllib.request
from pathlib import Path

import numpy as np

FRAME = 1024
CHUNK = 8388608
SPEED = 299792458.0
STATIONS = ("1a", "5c")
START = "2023-10-13T15:51:27.1382727905273438Z"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(root):
    """Rehydrate the verified prefix slices and the model/geometry of this replay."""
    root.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(__file__).parent / "results/ata_psyche.json").read_text())

    def save(name, url, expected=None, partial=False):
        path = root / name
        if path.exists() and (expected is None or digest(path) == expected):
            return
        req = urllib.request.Request(
            url, headers={"Range": f"bytes=0-{CHUNK - 1}"} if partial else {}
        )
        with open_public(req, timeout=90) as resp:
            if partial and (
                resp.status != 206
                or not resp.headers.get("Content-Range", "").startswith(
                    f"bytes 0-{CHUNK - 1}/"
                )
            ):
                raise ValueError(f"Unexpected prefix response for {name}")
            data = resp.read()
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Incorrect SHA256 for {name}")
        path.write_bytes(data)

    for rec in spec["archives"]:
        filename = rec["name"]
        base = "https://zenodo.org/api/records/10003647/files/"
        save(
            filename + ".part", base + filename + "/content", rec["sha256_prefix"], True
        )
        meta = filename.replace("-data", "-meta")
        save(meta, base + meta + "/content", rec["sha256_metadata"])
    save("antenna_coordinates_enu.txt", spec["antenna_source"], spec["antenna_sha256"])
    # Horizons text can include updated service headers; validate the actual numeric table on replay.
    save("horizons_1s.txt", spec["horizons_url"])
    (root / "horizons_1s.url").write_text(spec["horizons_url"] + "\n")


def unpack(root):
    records = []
    waves = []
    for stream in ("0x", "0y", "1x", "1y"):
        prefix = f"Psyche_2023-10-13T15_51_16_128ksps_{stream}.sigmf"
        meta = root / (prefix + "-meta")
        data = root / (prefix + "-data.part")
        obj = json.loads(meta.read_text())
        hdr = obj["global"]
        (capture,) = obj["captures"]
        if (
            hdr["core:datatype"] != "ci16_le"
            or hdr["core:sample_rate"] != 128000
            or capture["core:datetime"] != START
            or capture["core:sample_start"] != 0
            or capture["core:frequency"] != 8417525000
            or data.stat().st_size != CHUNK
            or f"antenna {STATIONS[int(stream[0])]}, polarization {stream[1].upper()}"
            not in hdr["core:hw"]
        ):
            raise ValueError(f"Unexpected capture metadata or byte count for {stream}")
        packed = np.fromfile(data, "<i2").reshape(-1, 2)
        waves.append((packed[:, 0] + 1j * packed[:, 1]).astype(np.complex64))
        records.append(
            dict(
                stream=stream,
                name=prefix + "-data",
                bytes_inclusive=[0, CHUNK - 1],
                sha256_prefix=digest(data),
                sha256_metadata=digest(meta),
            )
        )
    return np.stack(waves, axis=-1).reshape(-1, FRAME, 2, 2), records


def geometry(root, mid):
    with (root / "antenna_coordinates_enu.txt").open() as f:
        coords = {
            r[0]: list(map(float, r[1:])) for r in csv.reader(f) if r[0] in STATIONS
        }
    enu = np.array([coords[k] for k in STATIONS])
    rows = (
        (root / "horizons_1s.txt")
        .read_text()
        .split("$$SOE")[1]
        .split("$$EOE")[0]
        .strip()
        .splitlines()
    )
    if len(rows) != 18:
        raise ValueError("Expected 18 one-second topocentric Horizons samples")
    az_el = np.deg2rad([[float(v.split(",")[i]) for i in (3, 4)] for v in rows])
    # Interpolate airless apparent az/el locally; capture begins .13827279 s after the table start.
    hdr_seconds = np.array([float(v.split(",")[0].split(":")[-1]) - 27 for v in rows])
    az, el = [
        np.interp(mid + 0.1382727905273438, hdr_seconds, component)
        for component in az_el.T
    ]
    unit = np.stack(
        [np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], axis=1
    )
    return enu, unit @ (enu - enu[0]).T / SPEED


def visibility(z):
    return np.mean(z[:, 0, :, None] * z[:, 1, None, :].conj(), axis=0)


def coherence(z):
    cross = visibility(z)
    power = np.mean(np.abs(z) ** 2, axis=0)
    return abs(cross) / np.sqrt(power[0, :, None] * power[1, None, :])


def encode(z):
    return {"real": z.real.tolist(), "imag": z.imag.tolist()}


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--raw", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--report", type=Path, required=True)
    arg.add_argument("--fetch", action="store_true")
    args = arg.parse_args()
    if args.fetch:
        fetch(args.raw)
    frames, records = unpack(args.raw)
    # Use double for the independent CPU correlation and direct single-bin DFT.
    spectra = np.fft.fft(frames.astype(np.complex128), axis=1, norm="ortho")
    rf = 8417525000.0 + np.fft.fftfreq(FRAME, 1 / 128000.0)
    mid = (np.arange(len(frames)) + 0.5) * FRAME / 128000.0
    enu, delays = geometry(args.raw, mid)
    # Track the Doppler sweep using ONLY 1a X auto-power once per second.
    peak = np.empty(len(mid), dtype=int)
    for second in np.unique(mid.astype(int)):
        use = mid.astype(int) == second
        peak[use] = np.argmax(np.mean(abs(spectra[use, :, 0, 0]) ** 2, axis=0))
    r = np.arange(len(mid))
    track = np.exp(-2j * np.pi * rf[peak, None] * delays)
    source = spectra[r, peak]
    corrected = source * track[:, :, None]
    off = spectra[r, (peak + 100) % FRAME]
    # A fixed frequency and time selection can also be replayed on another device.
    # First second is used to select a single reported bin, subsequent times are held out.
    fixed = peak[0]
    selection = slice(125, 381)
    x = frames[selection].astype(np.complex128)
    factors = np.exp(-2j * np.pi * fixed * np.arange(FRAME) / FRAME) / np.sqrt(FRAME)
    direct = np.einsum("tsap,s->tap", x, factors)
    by_fft = spectra[selection, fixed]
    np.testing.assert_allclose(by_fft, direct, rtol=1e-11, atol=1e-7)
    np.savez(
        args.output,
        voltage=by_fft[:, None].astype(np.complex64),
        enu_m=enu,
        freq_hz=rf[[fixed]],
        voltage_phase_tracked=(
            by_fft * np.exp(-2j * np.pi * rf[fixed] * delays[selection])[:, :, None]
        )[:, None].astype(np.complex64),
        geometric_advance_s=delays[selection],
        cpu_cross_1a_conj5c=visibility(direct),
    )
    hfile = args.raw / "horizons_1s.url"
    report = dict(
        publication="https://zenodo.org/records/10003647",
        capture_utc=START,
        antenna_source="https://raw.githubusercontent.com/SETIatHCRO/gr-ata/efe778f85657bd3091a70da3a29ae5a0f050a284/apps/antenna_coordinates_enu.txt",
        horizons_url=hfile.read_text().strip(),
        horizons_sha256=digest(args.raw / "horizons_1s.txt"),
        antenna_sha256=digest(args.raw / "antenna_coordinates_enu.txt"),
        archives=records,
        station_order=list(STATIONS),
        enu_m=enu.tolist(),
        sample_rate_hz=128000,
        rf_center_hz=8417525000,
        utc_duration_s=len(mid) * FRAME / 128000,
        fft_length=FRAME,
        channel_width_hz=125,
        input_iq="I+iQ",
        rf_convention="rf_center + fftfreq; orthonormal rectangular FFT; ADU",
        phase_convention="1a * conj(5c); multiply station volts by exp(-2pi*i*RF*(r-r1a).s/c)",
        geometric_delay_1a_minus_5c_ns=(-delays[[0, -1], 1] * 1e9).tolist(),
        carrier_offset_start_end_hz=(rf[peak[[0, -1]]] - 8417525000).tolist(),
        hands=["XX", "XY", "YX", "YY"],
        untracked_carrier_coherence=coherence(source).ravel().tolist(),
        tracked_carrier_coherence=coherence(corrected).ravel().tolist(),
        off_carrier_coherence=coherence(off).ravel().tolist(),
        holdout_tracked_carrier_coherence=coherence(corrected[mid >= 1])
        .ravel()
        .tolist(),
        replay_fixed_bin=int(fixed),
        replay_rf_hz=float(rf[fixed]),
        replay_frame_range=[125, 381],
        replay_cross_1a_conj5c=encode(visibility(direct)),
        direct_vs_fft_max_voltage_error=float(abs(direct - by_fft).max()),
        limits="Two antennas. No independent instrument gain solution, absolute phase, flux, or sky position.",
        concrete_reference="Independent direct DFT & sample products check implementation. JPL-predicted fringe rotation tested on data. No external observation correlator.",
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "tracked coherence",
        report["tracked_carrier_coherence"],
        "off",
        report["off_carrier_coherence"],
    )


if __name__ == "__main__":
    main()
