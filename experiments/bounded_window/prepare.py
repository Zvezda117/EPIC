"""Reconstruct both AAVS2 windows and the first-window UVFITS reference from Zenodo."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ascend"))
from compare_aavs2 import image_reference
from prepare_aavs2 import RAW, UVFITS, CENTER_HZ, LEFT, RIGHT, checked, uv_reference
from solar_aavs2 import read_gains


def channelize(raw):
    if raw.ndim != 3 or not len(raw) or len(raw) % 32:
        raise ValueError("expected whole 32-sample frames")
    shaped = raw.reshape(-1, 32, *raw.shape[1:])
    return np.fft.fftshift(np.fft.fft(shaped, axis=1, norm="ortho"), axes=1)


def published_covariance(i, j, vis, weight, phase, gain):
    raw = image_reference(i, j, vis, weight, phase, len(gain), False)
    # The station has the opposite voltage-phase convention. Reverse it
    # after removing the archive fringe, then apply the complex corrections.
    return np.array(
        [
            gain[:, a, None] * r.conj() * gain[None, :, b].conj()
            for r, a, b in zip(raw, LEFT, RIGHT)
        ]
    )


def rebuild(source, output):
    output.mkdir(parents=True, exist_ok=True)
    i, j, _, _, _, feeds, enu, meta = uv_reference(source)
    gains, _ = read_gains(source)
    gains *= feeds
    np.testing.assert_array_equal((gains != 0).sum(0), [239, 226])
    hz = CENTER_HZ + np.arange(-16, 16) * meta["sample_derived_bin_width_hz"]
    archive = CENTER_HZ + np.arange(-16, 16) * meta["header_bin_width_hz"]
    height = enu[:, 2] - enu[:, 2].mean()
    cal = np.exp(2j * np.pi * hz[:, None] * height / 299792458.0)[:, :, None] * gains
    errors = []
    with h5py.File(checked(source, RAW)) as h, fits.open(checked(source, UVFITS)) as hd:
        ts = h["sample_timestamps/data"][:].ravel()
        if len(ts) != 262144 or not np.allclose(
            ts - ts[0], np.arange(len(ts)) * 1.08e-6, rtol=0, atol=np.spacing(ts[0])
        ):
            raise ValueError("unexpected timestamp spacing")
        uv = hd[0].data
        ref = []
        for ch, f in enumerate(archive):
            row = uv.data[:, 0, 0, ch].astype(float)
            vis = row[..., 0] + 1j * row[..., 1]
            phase = np.exp(-2j * np.pi * f * uv.par("WW").astype(float))
            for k, (a, b) in enumerate(zip(LEFT, RIGHT)):
                valid = feeds[i, a] & feeds[j, b]
                if k == 3:
                    valid &= i != j
                np.testing.assert_array_equal(row[:, k, 2] > 0, valid)
            ref.append(published_covariance(i, j, vis, row[..., 2], phase, cal[ch]))
        for tag, first, count in [
            ("aavs2-all-32", 0, 4100),
            ("aavs2-tail", 4100, 4092),
        ]:
            v = np.empty((count, 32, 256, 2), dtype=np.complex64)
            for lo in range(0, count, 64):
                hi = min(count, lo + 64)
                q = h["chan_/data"][(first + lo) * 32 : (first + hi) * 32].reshape(
                    -1, 256, 2
                )
                x = channelize(q["real"].astype(float) + 1j * q["imag"])
                v[lo:hi] = x.astype("c8").conj() * cal
            if first == 0:
                for ch, r in enumerate(ref):
                    x, y = v[:, ch].astype(complex).transpose(2, 0, 1)
                    measured = np.array(
                        [a.T @ b.conj() / count for a, b in [(x, x), (y, y), (x, y)]]
                    )
                    norm = lambda z: np.linalg.norm(z, axis=(1, 2))
                    errors.append((norm(measured - r) / norm(r)).tolist())
                if not np.isfinite(errors).all() or np.max(errors) > 1e-6:
                    raise ValueError(f"calibrated UVFITS mismatch {np.max(errors)}")
                np.save(output / "published.npy", ref)
            np.savez(output / (tag + ".npz"), voltage=v, enu_m=enu, freq_hz=hz)
    info = dict(
        meta,
        start_unix=float(ts[0]),
        feeds=(gains != 0).sum(0).tolist(),
        calibrated_covariance_l2_XX_YY_XY=errors,
    )
    (output / "reference.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print("max calibrated per-hand covariance relative L2", np.max(errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rebuild(args.source, args.output)
