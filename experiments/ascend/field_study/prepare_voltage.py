"""Build calibrated 32-channel voltage for replay, following atlas/aavs2_device.py."""

import argparse
from pathlib import Path

import h5py
import numpy as np


def prepare(transport, archive, output):
    with np.load(transport) as z, h5py.File(archive / "aavs2/full_comparison.h5") as h:
        raw = z["raw"]
        enu, hz = z["enu_m"], z["freq_hz"]
        if raw.shape != (131200, 256, 2, 2) or raw.dtype != np.int8:
            raise ValueError("expected AAVS2 raw signed IQ")
        for k, field in (
            ("feeds", "feed_mask"),
            ("gains", "gains"),
            ("enu_m", "enu_m"),
            ("freq_hz", "physical_hz"),
            ("uv_hz", "archive_hz"),
        ):
            np.testing.assert_array_equal(z[k], h["axes/" + field][:])
        v = np.empty((4100, 32, 256, 2), dtype=np.complex64)
        for i in range(0, 4100, 64):
            j = min(i + 64, 4100)
            x = raw[i * 32 : j * 32].reshape(-1, 32, 256, 2, 2)
            v[i:j] = np.fft.fftshift(
                np.fft.fft(x[..., 0] + 1j * x[..., 1], axis=1, norm="ortho"), axes=1
            )
        gains = z["feeds"] * z["gains"]
        for ch, f in enumerate(hz):
            height = np.exp(
                2j * np.pi * (f / 299792458.0) * (enu[:, 2] - enu[:, 2].mean())
            )
            v[:, ch] = v[:, ch].conj() * gains * height[:, None]
            ref = h["reference/solar_R"][ch]
            x, y = v[:, ch].astype(complex).transpose(2, 0, 1).copy()
            measured = np.array(
                [a.T @ b.conj() / len(a) for a, b in [(x, x), (y, y), (x, y)]]
            )
            if np.linalg.norm(measured - ref) > 1e-6 * np.linalg.norm(ref):
                raise ValueError(f"public covariance mismatch in {ch}")
        with np.load(archive / "aavs2/legacy/aavs2_solar_full.npz") as previous:
            np.testing.assert_array_equal(v[:, 16:17], previous["voltage"])
        with output.open("xb") as out:
            np.savez(out, voltage=v, freq_hz=hz, enu_m=enu)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("transport", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.transport, args.archive, args.output)
