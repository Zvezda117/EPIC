"""Frozen channel mapping and calibration on the unused 4092-frame AAVS2 tail."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from models import DIRECTIONS, GRIDS, model_images, save_csv
from compensation import correction
from study import check_file, measure, summarize, FILES

RAW = "channel_cont_20221130_17259_0.hdf5"


def one_channel(args):
    c, hz, enu, v = args
    x, y = v.astype(complex).transpose(2, 0, 1).copy()
    cov = np.asarray([a.T @ b.conj() / len(v) for a, b in [(x, x), (y, y), (x, y)]])
    images = model_images(enu, hz, cov)
    rows = []
    measure(rows, "AAVS2-tail", c, hz, images)
    for k in GRIDS:
        images[k] *= correction(k, DIRECTIONS)[:, None]
    corr = []
    measure(corr, "AAVS2-tail", c, hz, images)
    for r in corr:
        r["grid"] += "_corrected"
    return rows + corr, cov


def run(folder, archive, out, inputs):
    raw = folder / RAW
    with raw.open("rb") as f:
        if (
            hashlib.file_digest(f, "md5").hexdigest()
            != "a41429a72888b59df3d9a9d769fcdf07"
        ):
            raise ValueError("incorrect raw bytes")
    file = "aavs2/full_comparison.h5"
    check_file(archive / file, FILES[file])
    with h5py.File(archive / file) as h:
        enu = h["axes/enu_m"][:]
        hz = h["axes/physical_hz"][:]
        feeds = h["axes/feed_mask"][:]
        gains = feeds * h["axes/gains"][:]
    with h5py.File(raw) as h:
        t = h["sample_timestamps/data"][:].ravel()
        first = 4100 * 32
        residual = abs(t - t[0] - np.arange(len(t)) * 1.08e-6).max()
        if len(t) != 262144 or residual > np.spacing(t[0]):
            raise ValueError("unexpected time grid")
        raw = h["chan_/data"][first:].reshape(4092, 32, 256, 2)
    energy = np.zeros((4092, 256, 2))
    v = np.empty_like(raw, dtype=np.complex64)
    for i in range(0, len(v), 64):
        sl = slice(i, i + 64)
        x = raw[sl]["real"] + 1j * raw[sl]["imag"]
        energy[sl] = (abs(x) ** 2).sum(1)
        v[sl] = np.fft.fftshift(np.fft.fft(x, axis=1, norm="ortho"), axes=1)
    live = gains != 0
    if np.any(energy[:, live].sum(1) == 0) or np.any(energy[:, live].sum(0) == 0):
        raise ValueError("empty frame or active feed")
    for c, f in enumerate(hz):
        height = np.exp(2j * np.pi * (f / 299792458.0) * (enu[:, 2] - enu[:, 2].mean()))
        v[:, c] = v[:, c].conj() * gains * height[:, None]
    out.mkdir(parents=True, exist_ok=True)
    with (inputs / "aavs2-tail.npz").open("xb") as handle:
        np.savez(handle, voltage=v, enu_m=enu, freq_hz=hz)
    rows = []
    r = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for values, matrix in pool.map(
            one_channel, ((c, hz[c], enu, v[:, c]) for c in range(32))
        ):
            rows.extend(values)
            r.append(matrix)
    np.savez(inputs / "tail-reference.npz", R=r, hz=hz, enu=enu)
    save_csv(out / "tail_channels.csv", rows)
    save_csv(out / "tail_summary.csv", summarize(rows))
    info = dict(
        start_unix=t[first],
        samples=len(t) - first,
        frames=len(v),
        max_time_error_s=residual,
        active_feeds=live.sum(0).tolist(),
        empty_active_feed_frames=int((energy[:, live] == 0).sum()),
        protocol_sha256=hashlib.sha256(
            Path(__file__).with_name("ADJACENT.md").read_bytes()
        ).hexdigest(),
    )
    (out / "tail.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.source, args.archive, args.out, args.inputs)
