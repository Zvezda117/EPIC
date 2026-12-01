"""Repeat the frozen RDV70 alignment on KK/NY/ON and a held-out 2-second window."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from rdv70_sx import (
    FRAME,
    FRAME_COUNT,
    HEADER,
    LO_MHZ,
    SAMPLE_RATE,
    fetch as fetch_inputs,
    spectra,
    station,
    verified_range,
)


NAMES = ("KK", "NY", "ON")
PAIRS = ((0, 1), (1, 2), (2, 0))
IDENTIFIERS = (0, 4, 5)
EXTRA = {
    "KK": (1211904 + 49600000, 32000000),
    "NY": (2576573952 + 49600000, 32000000),
    "ON": (3216574464 + 14400000, 67200000),
}


def load_extended(root, fetch):
    fetch_inputs(root, download=fetch)
    stations = []
    reference = Path(__file__).with_name("results") / "rdv70_closure.json"
    ranges = json.loads(reference.read_text())["additional_ranges"]
    for i, name in zip(IDENTIFIERS, NAMES):
        start, count = EXTRA[name]
        prefix = f"RDV70-{name}-00205015.mark4"
        extra = root / (prefix + ".extension")
        rec = ranges[name]
        if (start, count) != (rec["tar_offset"], rec["bytes"]):
            raise ValueError(
                f"Extension range differs from the frozen record for {name}"
            )
        verified_range(extra, start, count, rec["sha256"], download=fetch)
        combined = extra
        if name != "ON":
            combined = root / (prefix + ".four_seconds")
            with tempfile.TemporaryDirectory(dir=root) as directory:
                candidate = Path(directory) / combined.name
                with candidate.open("wb") as out:
                    for src in (root / (prefix + ".cut"), extra):
                        with src.open("rb") as inp:
                            shutil.copyfileobj(inp, out)
                candidate.replace(combined)
        stations.append(station(root, i, name, raw=combined))
    return stations, ranges


def read_swin(root):
    raw = (root / "DIFX_54656_074996.s0000.b0000").read_bytes()
    records = {}
    for k in range(0, len(raw), HEADER.size + 256):
        magic, version, base, mjd, time, _, _, band, pol, _, weight, *uvw = (
            HEADER.unpack_from(raw, k)
        )
        if magic != 0xFF00FF00 or version != 1:
            raise ValueError("SWIN version mismatch")
        if (
            mjd == 54656
            and time in (75017, 75019)
            and pol == b"RR"
            and band in (0, 4)
            and weight > 0
        ):
            records[time, base, band] = np.frombuffer(raw, "<c8", 32, k + HEADER.size)
    return records


def normalize_and_score(p, q):
    dot = (p * q.conj()).sum(axis=-1) / (
        np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1)
    )
    return dict(
        spectral_similarity=abs(dot).tolist(),
        offset_deg=np.angle(dot, deg=True).tolist(),
        relative_l2=(
            np.linalg.norm(p - q, axis=-1) / np.linalg.norm(q, axis=-1)
        ).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    a = parser.parse_args()
    stations, ranges = load_extended(a.raw, a.fetch)
    refs = read_swin(a.raw)
    info = {}
    for start_s in (75016, 75018):
        cross = np.zeros((3, 2, 32), complex)
        power = np.zeros((3, 2, 32))
        center = start_s + 1
        for start in range(0, FRAME_COUNT, 2500):
            t = start_s + np.arange(start, start + 2500) * FRAME / SAMPLE_RATE
            v = [spectra(st, t) for st in stations]
            for idx, (i, j) in enumerate(PAIRS):
                cross[idx] += (v[i] * v[j].conj()).sum(axis=0)
            for idx, volt in enumerate(v):
                power[idx] += (abs(volt) ** 2).sum(axis=0)
        reconstructed = []
        expected = []
        result = {}
        for aidx, (i, j) in enumerate(PAIRS):
            a1, a2 = IDENTIFIERS[i] + 1, IDENTIFIERS[j] + 1
            base = min(a1, a2) * 256 + max(a1, a2)
            actual = cross[aidx] / np.sqrt(power[i] * power[j])
            ref = np.array(
                [
                    refs[center, base, k]
                    / np.sqrt(
                        refs[center, 257 * a1, k].real * refs[center, 257 * a2, k].real
                    )
                    for k in (0, 4)
                ]
            )
            if a1 > a2:
                ref = ref.conj()
            reconstructed.append(actual)
            expected.append(ref)
            label = f"{NAMES[i]}-conj({NAMES[j]})"
            result[label] = normalize_and_score(actual, ref)
            rates = [
                (stations[x][2](center + 0.05) - stations[x][2](center - 0.05)) / 0.1
                for x in (i, j)
            ]
            fringe_hz = (rates[0] - rates[1]) * LO_MHZ
            result[label]["model_differential_delay_rate_us_per_s"] = float(
                rates[0] - rates[1]
            )
            result[label]["equivalent_fringe_model_epoch_us"] = (
                np.array(result[label]["offset_deg"]) / (360 * fringe_hz) * 1e6
            ).tolist()
            # Secondary diagnostic chosen after the first KK-NY comparison.
            # A common 4-us epoch shift of the LO model, no per-band fitted term.
            # Keep the primary reconstruction and both reference spectra untouched.
            single_fft_model_shift = np.exp(
                -2j * np.pi * fringe_hz * (FRAME / SAMPLE_RATE)
            )
            result[label]["diagnostic_model_plus_one_fft"] = normalize_and_score(
                actual * single_fft_model_shift[:, None], ref
            )
        bispectrum = np.prod(reconstructed, axis=0)
        ext_bispectrum = np.prod(expected, axis=0)
        result["bispectrum"] = normalize_and_score(bispectrum, ext_bispectrum)
        residual = np.angle(bispectrum * ext_bispectrum.conj(), deg=True)
        result["unweighted_per_bin_closure_residual_median_abs_deg"] = np.median(
            abs(residual), axis=-1
        ).tolist()
        result["unweighted_per_bin_closure_residual_p90_abs_deg"] = np.percentile(
            abs(residual), 90, axis=-1
        ).tolist()
        info[str(center)] = result
    record = dict(
        additional_ranges=ranges,
        center_seconds_UTC=info,
        band_order_MHz=LO_MHZ.tolist(),
        product="KK*NY^H, NY*ON^H, ON*KK^H. Product across 3 pairs in each fine channel; compare with independent DiFX.",
        blind_window="20:50:18–20, same time, phase and normalization conventions as first window; no learned phase correction.",
        caveat="The one-FFT phase probe was selected after the first KK-NY window; it is diagnostic and is not applied to reported voltages or primary scores. The historical implementation does not establish an epoch shift. Unweighted closure residuals include low-amplitude channels.",
    )
    a.report.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({c: v["bispectrum"] for c, v in info.items()}))


if __name__ == "__main__":
    main()
