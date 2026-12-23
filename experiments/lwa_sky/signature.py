"""Raw 100 kS/s direction-resolved spectral fingerprints of the LH011 event."""

import argparse, json
from pathlib import Path
import numpy as np
from north import (
    channels,
    directions,
    coords,
    zenith,
    RADIUS,
    SPACING,
    CAP,
    padded,
    transferred,
    angles,
    exact_field,
    separation,
    save_csv,
    vectors,
    C,
)
from decode_lwa import index, EPOCH, CLOCK, RATE, TICKS, station
from field_imager import configure
from bounded_cuda import CudaImager

LINE = 15734.264
FRAME = 59.94
OFFSETS = np.array(
    [0, -FRAME, FRAME, -LINE, LINE, -2 * LINE, 2 * LINE, -3 * LINE, 3 * LINE]
)


def read_window(indexed, start, ids):
    packets, rows, tag = indexed
    a, rem = divmod((EPOCH + 120) * CLOCK + round(start * RATE) * TICKS - tag, TICKS)
    b = a + RATE // 2
    if rem or a < 0 or b > len(rows) * 512:
        raise ValueError("invalid raw interval")
    iq = packets["iq"][rows[a // 512 : (b + 511) // 512][:, ids - 1]]
    data = iq[..., 0].astype("c8")
    data.imag = iq[..., 1]
    return data.transpose(0, 3, 1, 2).reshape(-1, *ids.shape)[a % 512 : a % 512 + b - a]


def cable(st, hz):
    return np.exp(2j * np.pi * hz[:, None, None] * st["delay"]) * st["valid"]


def spectrum(raw, st, hz, lm):
    """Fixed beams near each harmonic. Interpolate peak positions on a 0.05 Hz grid."""
    geo = st["enu"] @ vectors(lm) / C
    w = cable(st, hz) * np.exp(-2j * np.pi * hz[:, None, None] * geo[None, :, None])
    win = np.hanning(len(raw))
    z = np.einsum("tnp,fnp->ftp", raw, w) * win[None, :, None]
    grid = 20
    lines = []
    for off, beam in zip(OFFSETS, z):
        df = round(off * grid) + np.arange(-400 * grid, 400 * grid + 1)
        amp = np.fft.fft(beam, n=grid * RATE, axis=0)[df]
        p = (abs(amp) ** 2).mean(1) / np.dot(win, win)
        lines.append((df / grid, p))
    return np.array(lines)


def envelope(out, root, lm):
    with np.load(out / "follow.npz") as d:
        t, p, k = d["time"], d["power"], int(d["k"])
    base = np.median(p[:, t < 11], axis=1)
    stats = dict(peak=float(t[k]), over_background=(p[:, k] / base).tolist())
    for duration in [0.5, 1.0]:
        mask = (t >= t[k]) & (t < t[k] + duration) & (p[1] > base[1])
        z = 0.5 * np.log(p[1, mask] - base[1])
        fit = np.polyfit(t[mask] - t[k], z, 1)
        stats[str(duration)] = dict(
            amplitude_decay_s=-1 / fit[0],
            points=mask.sum().item(),
            r2=1 - np.var(z - np.polyval(fit, t[mask] - t[k])) / np.var(z),
        )
    m, v = channels(root / "lwa_continuous.tbn", 131, [16])
    geo = m["enu"] @ vectors(lm) / C
    y = np.einsum("tnp,n->tp", v[0], np.exp(-2j * np.pi * m["hz"][16] * geo))
    time = 11 + (np.arange(len(y)) * 32 + 15.5) / RATE
    use = (time >= 11.76) & (time < 11.83)
    t = time[use] - 11.8
    series = []
    for pol, beam in zip(["ns", "ew"], y.T):
        phase = np.unwrap(
            np.angle(np.convolve(beam, np.hanning(11) / 5, mode="same")[use])
        ) / (2 * np.pi)
        a, b, c = np.polyfit(t, phase, 2)
        stats[pol] = dict(
            hz_per_s=2 * a, hz=b, rms_cycles=np.std(phase - np.polyval([a, b, c], t))
        )
        series.append(phase - c)
    (out / "pulse.json").write_text(json.dumps(stats, indent=2) + "\n")
    return t, np.array(series)


def run(root, out, device):
    configure(device)
    path = root / "lwa_follow.tbn"
    ix = index(path)
    center = int(ix[0]["word"][0]) * CLOCK / 2**32
    stpath = root / "SSMIF_131031.txt"
    hz = center + OFFSETS
    st = station(stpath, hz)
    candidate = np.load(out / "follow.npz")["candidate"]
    raw = read_window(ix, 11.86, st["digitizer"])
    spec = spectrum(raw, st, hz, candidate)
    measured = np.array(
        [
            f[np.argmax(np.where(abs(f - o) < 12, p, -np.inf))]
            for o, (f, p) in zip(OFFSETS, spec)
        ]
    )
    hz = center + measured
    st = station(stpath, hz)
    taper = np.hanning(len(raw))
    time = np.arange(len(raw)) / RATE
    basis = (
        np.exp(-2j * np.pi * np.outer(measured, time)) * taper / np.linalg.norm(taper)
    )
    spectra = np.einsum("ft,tnp->fnp", basis, raw) * cable(st, hz)
    lm, idx = directions(256, SPACING, RADIUS)
    images = []
    rows = []
    for off, freq, offset, v, (df, p) in zip(OFFSETS, hz, measured, spectra, spec):
        x = coords(st["enu"], freq)
        job = CudaImager(padded(transferred(x, RADIUS, budget=CAP), 256), device)
        pmap = job.image(zenith(v[None], x))[:, :2].mean(1)
        pos = lm[pmap.argmax()]
        images.append(pmap)
        az, za = angles(pos)
        rows.append(
            dict(
                expected=off,
                baseband_hz=offset,
                relative_hz=offset - measured[0],
                departure=offset - measured[0] - off,
                az=az,
                za=za,
                separation=separation(pos, candidate),
                db_contrast=10
                * np.log10(pmap.max() / pmap[separation(lm, candidate) > 10].max()),
                db_local=10 * np.log10(p[df == offset].item() / np.median(p)),
                peak=pmap.max(),
            )
        )
        print(rows[-1], flush=True)
    save_csv(out / "lines.csv", rows)
    t, phase = envelope(out, root, candidate)
    np.savez_compressed(
        out / "signature.npz",
        maps=np.array(images),
        lm=lm,
        idx=idx,
        spec=spec,
        freq=measured,
        t=t,
        phase=phase,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.raw, args.out, args.device)
