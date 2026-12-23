"""Build single-feed TART spectra from four hash-pinned raw/geometry pairs."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ascend"))
from prepare_tart import RAW_URL, RAW_SHA, GEO_URL, GEO_SHA, verified_bytes


def spectrum(packed):
    if (
        packed.ndim != 2
        or len(packed) != 24
        or packed.shape[1] % 128
        or packed.dtype != np.uint8
    ):
        raise ValueError("expected 24 packed streams in whole 1024-sample frames")
    frames = (
        2 * np.unpackbits(packed, axis=1, bitorder="big").astype("i2") - 1
    ).reshape(24, -1, 1024)
    s = np.fft.rfft(frames, axis=-1, norm="ortho")
    weights = np.full(513, 2)
    weights[[0, -1]] = 1
    np.testing.assert_allclose((abs(s) ** 2 * weights).sum(-1), 1024, rtol=3e-15)
    v = np.zeros((s.shape[1], 513, 24, 2), dtype="c8")
    v[..., 0] = s.transpose(1, 2, 0)
    return v


def rebuild(source, output):
    source.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    samples = json.loads((HERE / "tart_sources.json").read_text())
    samples["tart-all-513"] = [RAW_URL, RAW_SHA, GEO_URL, GEO_SHA]
    for name, (url, sha, geo, gsha) in samples.items():

        def get(path, link, digest):
            if not path.exists():
                data = verified_bytes(None, link, digest)
                path.write_bytes(data.getvalue())
                return data
            return verified_bytes(path, link, digest)

        files = (
            (Path(url).name, Path(geo).name)
            if name == "tart-all-513"
            else (name + ".hdf", name + "-geo.hdf")
        )
        with h5py.File(get(source / files[0], url, sha)) as a, h5py.File(
            get(source / files[1], geo, gsha)
        ) as b:
            cfg = json.loads(a["config"][0])
            if (
                cfg != json.loads(b["config"][0])
                or cfg["orientation"] != 0
                or cfg["axes"] != ["East", "North", "Up"]
            ):
                raise ValueError("incompatible TART geometry")
            pos = b["antenna_positions"][:].astype(float)
            hz = cfg["L0_frequency"] + np.fft.rfftfreq(
                1024, 1 / cfg["sampling_frequency"]
            )
            if (
                hz[256] != 1575420000
                or cfg["frequency"] != hz[256]
                or cfg["bandwidth"] != 2500000
            ):
                raise ValueError("unexpected RF setup")
            v = spectrum(a["data"][:])
            print(name, v.shape, a["timestamp"][0], b["timestamp"][0], flush=True)
            np.savez(output / (name + ".npz"), voltage=v, enu_m=pos, freq_hz=hz)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rebuild(args.source, args.output)
