"""Create a bounded 131200-sample AAVS2 transport file from verified originals."""

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_aavs2 import (
    CENTER_HZ,
    FFT_LENGTH,
    INTEGRATION_FRAMES,
    RAW,
    checked,
    uv_reference,
)
from solar_aavs2 import read_gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, _, _, _, _, feeds, enu, _ = uv_reference(args.source)
    gains, jd = read_gains(args.source)
    with h5py.File(checked(args.source, RAW)) as handle:
        raw = handle["chan_/data"][: INTEGRATION_FRAMES * FFT_LENGTH]
        start = handle["sample_timestamps/data"][0].item()
    np.savez_compressed(
        args.output,
        raw=raw.view(np.int8).reshape(-1, 256, 2, 2),
        enu_m=enu,
        feeds=feeds,
        gains=gains,
        gain_jd=jd,
        start_unix=start,
        freq_hz=CENTER_HZ + np.arange(-16, 16) / (1.08e-6 * FFT_LENGTH),
        uv_hz=CENTER_HZ + np.arange(-16, 16) * 24414.06,
    )
    print(args.output, args.output.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
