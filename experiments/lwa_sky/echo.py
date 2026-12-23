"""Angular and spectral time series of a 12-second stretch of 55.25 MHz TBN."""

import argparse
from pathlib import Path
import numpy as np
from north import (
    RADIUS,
    SPACING,
    directions,
    channels,
    coords,
    zenith,
    exact_field,
    CAP,
    padded,
    transferred,
    angles,
    save_csv,
    separation,
    ranked,
)
from decode_lwa import index, FFT, RATE
from field_imager import configure
from bounded_cuda import CudaImager
import torch

BINS = (15, 16, 17)
START = 120
LEN = 12
FINE = 512
FS = RATE / FFT


class Snapshots(CudaImager):
    """Unintegrated parallel-hand mean at every time-frequency sample."""

    def _sum(self, v, auto):
        if not auto:
            v = v.index_select(2, self.pixels.long())
        return (v.real.square() + v.imag.square()).mean(1 if not auto else 2)

    def series(self, v):
        x = torch.as_tensor(
            np.ascontiguousarray(v), device=self.device, dtype=torch.complex64
        )
        out = []
        for block in x.split(256):
            sky, auto = self._block(block)
            out.append((sky * self.corr.T - auto @ self.auto.T).cpu().numpy())
        return np.vstack(out)


def periodograms(v):
    # FFT within each 3125 Hz channel, in native I+iQ convention.
    win = np.hanning(FINE)
    frames = len(v) // FINE
    x = v[: frames * FINE].reshape(frames, FINE, *v.shape[1:])
    x = x * (win / np.linalg.norm(win))[None, :, None, None].astype(np.float32)
    sub = np.fft.fftfreq(FINE, 1 / FS)
    i = np.argsort(sub)[FINE // 2 - 16 : FINE // 2 + 16]
    return np.fft.fft(x, axis=1)[:, i], sub[i]


def zoom(v, m, lm, out, device):
    fine, sub = periodograms(v)
    nt, nf = fine.shape[:2]
    x = coords(m["enu"], m["hz"][16])
    # Preserve phase and geometry of channel 16 over its central +/- 98 Hz.
    fit = transferred(x, RADIUS, budget=CAP)
    raw = zenith(fine.reshape(-1, *v.shape[1:]), x)
    job = Snapshots(fit, device)
    native = job.series(raw).reshape(nt, nf, -1)
    np.testing.assert_allclose(
        native.mean((0, 1)),
        CudaImager(fit, device).image(raw)[:, :2].mean(1),
        rtol=3e-4,
        atol=1.0,
    )
    coarse, _ = directions(64, SPACING, RADIUS)
    flat = native.max(2)
    i, j = np.unravel_index(flat.argmax(), flat.shape)
    # Dense map of every time sample at the most luminous narrow channel.
    band = raw.reshape(nt, nf, *v.shape[1:])[:, j]
    dense = Snapshots(padded(fit, 256), device).series(band)
    exact = exact_field(x, lm) @ band[i]
    reference = (abs(exact) ** 2).mean(1) - (abs(band[i]) ** 2).sum(0).mean()
    print(
        "peak",
        i,
        j,
        sub[j],
        flat[i, j],
        angles(lm[dense[i].argmax()]),
        "rel",
        np.linalg.norm(dense[i] - reference) / np.linalg.norm(reference),
        flush=True,
    )
    time = (np.arange(nt) + 0.5) * FINE / FS
    rows = []
    for k, t in enumerate(time):
        f = flat[k].argmax()
        az, za = angles(coarse[native[k, f].argmax()])
        rows.append(dict(time=t, baseband_hz=sub[f], az=az, za=za, power=flat[k, f]))
    save_csv(out / "fine.csv", rows)
    np.savez_compressed(
        out / "zoom.npz",
        time=time,
        sub=sub,
        coarse=coarse,
        native=native,
        dense=dense,
        reference=reference,
        i=i,
        j=j,
        hz=m["hz"][16],
        lm=lm,
        station_spectrum=(abs(fine) ** 2).mean((2, 3)),
    )


def process(root, out, device):
    configure(device)
    path = root / "lwa_continuous.tbn"
    ix = index(path)
    lm, idx = directions(256, SPACING, RADIUS)
    images = []
    center = []
    for sec in range(START, START + LEN):
        m, v = channels(path, sec, BINS, ix)
        if sec == START:
            xyz = [coords(m["enu"], m["hz"][ch]) for ch in BINS]
            jobs = [
                CudaImager(padded(transferred(x, RADIUS, budget=CAP), 256), device)
                for x in xyz
            ]
        center.append(v[1].copy())
        p = np.stack(
            [job.image(zenith(a, x))[:, :2].mean(1) for job, a, x in zip(jobs, v, xyz)]
        )
        images.append(p)
        print(
            sec,
            p.max(1).round(0),
            np.array(angles(lm[p.argmax(1)])).round(2).tolist(),
            flush=True,
        )
    images = np.array(images)
    np.savez_compressed(
        out / "movie.npz", images=images, idx=idx, lm=lm, hz=m["hz"][list(BINS)]
    )
    rows = []
    for k, delta in enumerate(np.diff(images, axis=0)):
        for j, ch in enumerate(BINS):
            for sign in [1, -1]:
                pix = np.argmax(delta[j] * sign)
                az, za = angles(lm[pix])
                rows.append(
                    dict(
                        second=START + k + 1,
                        channel=ch,
                        sign=sign,
                        l=lm[pix, 0],
                        m=lm[pix, 1],
                        az=az,
                        za=za,
                        change=delta[j, pix],
                    )
                )
    save_csv(out / "changes.csv", rows)
    zoom(np.concatenate(center), m, lm, out, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    process(args.raw, args.out, args.device)
