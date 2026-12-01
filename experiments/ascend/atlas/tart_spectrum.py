"""Prepare every non-negative Fourier bin of the verified Ghana recording."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_tart import FRAME, BIN, RAW_SHA, GEO_SHA, RAW_URL, GEO_URL, verified_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    with (
        h5py.File(verified_bytes(args.raw, RAW_URL, RAW_SHA)) as raw,
        h5py.File(verified_bytes(args.geometry, GEO_URL, GEO_SHA)) as geo,
    ):
        config = json.loads(raw["config"][0])
        if (
            config != json.loads(geo["config"][0])
            or config["axes"] != ["East", "North", "Up"]
            or config["orientation"] != 0
        ):
            raise ValueError("Incompatible station coordinates")
        bits = np.unpackbits(raw["data"][:], axis=1, bitorder="big")
        enu = geo["antenna_positions"][:].astype("f8")
    frames = (2 * bits.astype("i2") - 1).reshape(24, -1, FRAME)
    spectra = np.fft.rfft(frames, axis=-1, norm="ortho")
    # Parseval cross-check for the complete real-input spectrum, including both endpoints.
    weights = np.full(spectra.shape[-1], 2)
    weights[[0, -1]] = 1
    np.testing.assert_allclose(
        np.sum(abs(spectra) ** 2 * weights, axis=-1), FRAME, rtol=3e-15
    )
    frequencies = config["L0_frequency"] + np.fft.rfftfreq(
        FRAME, 1 / config["sampling_frequency"]
    )
    assert frequencies[BIN] == config["frequency"]
    voltage = np.zeros((*spectra.shape[1:], 24, 2), dtype="c8")
    voltage[..., 0] = spectra.transpose(1, 2, 0)
    with args.output.open("xb") as out:
        np.savez(out, voltage=voltage, enu_m=enu, freq_hz=frequencies)
    print(voltage.shape, frequencies[[0, BIN, -1]].tolist())


if __name__ == "__main__":
    main()
