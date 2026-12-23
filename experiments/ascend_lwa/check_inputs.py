"""Verify session status and the first spectrum in both selected bands."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from fetch import acquire

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lwa_sky"))
from decode_lwa import FFT, TICKS, index, read


def check(root):
    acquire(root)
    # LWA1 DP-format offsets as in experiments/lwa_sky/check_lwa.py.
    with tarfile.open(root / "LH011_0036.tgz") as arc:
        if (
            b"[056761_000099453]"
            not in arc.extractfile("LH011_0036_metadata.txt").read()
        ):
            raise ValueError("Unexpected recording ID")
        sdm = np.frombuffer(arc.extractfile("dynamic/sdm.dat").read(), dtype="<i4")
    fee = 9 * 280 // 4
    ant = fee + 260 + 520 + 520 + 33 * 16 + 26 * 20 + 2 + 5
    static = {}
    for line in (root / "SSMIF_131031.txt").read_text().splitlines():
        tokens = line.partition("#")[0].split()
        if tokens:
            static[tokens[0]] = tokens[1]
    results = {}
    for name, off, n in [("ANT_STAT", ant, 520), ("FEE_STAT", fee, 260)]:
        expected = [int(static.get(f"{name}[{i + 1}]", 3)) for i in range(n)]
        np.testing.assert_array_equal(sdm[off : off + n], expected)
        results[f"matched_{name}"] = n
    path = root / "lwa_1800.tbn"
    ix = index(path)
    packets, rows, first = ix
    meta, blocks = read(path, 1800, indexed=ix)
    b = next(blocks)
    start = (meta["tag"] - first) // TICKS
    t = np.arange(start, start + FFT)
    raw = packets["iq"][
        rows[(t // 512)[:, None], np.arange(520)[None, :]], (t % 512)[:, None], :
    ]
    base = raw[..., 0].astype(float) + 1j * raw[..., 1]
    for ch in [8, 24]:
        ref = (
            np.exp(-2j * np.pi * (ch - 16) * np.arange(FFT) / FFT) @ base / np.sqrt(FFT)
        )
        obs = (
            ref[meta["digitizer"] - 1]
            * np.exp(2j * np.pi * meta["hz"][ch] * meta["delay"][ch])
            * meta["valid"]
        )
        gap = np.linalg.norm(obs - b[ch, 0]) / np.linalg.norm(obs)
        if not gap < 1e-6:
            raise ArithmeticError(f"Direct Fourier check failed at channel {ch}")
        results[f"first_DFT_{ch}_relative_l2"] = float(gap)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    opts = parser.parse_args()
    data = check(opts.root)
    opts.report.mkdir(exist_ok=True, parents=True)
    (opts.report / "decode.json").write_text(json.dumps(data, indent=2) + "\n")
