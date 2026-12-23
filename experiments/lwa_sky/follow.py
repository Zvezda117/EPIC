"""Follow-up of the peak at the edge of the original tutorial interval."""

import argparse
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
)
from echo import BINS, FS, FINE, Snapshots, configure, index


def analyze(root, out, device):
    configure(device)
    with np.load(out / "zoom.npz") as ar:
        lm = ar["lm"]
        candidate = lm[ar["dense"][int(ar["i"])].argmax()]
    x = []
    for name, lo, hi in [("continuous", 130, 132), ("follow", 132, 140)]:
        path = root / f"lwa_{name}.tbn"
        ix = index(path)
        for sec in range(lo, hi):
            m, v = channels(path, sec, BINS, ix)
            x.append(v)
    s = np.concatenate(x, axis=1)
    del x
    # Track the direction selected in the initial interval in all three bands.
    # Raw complex convention is retained to keep the physical frequency sign.
    beams = []
    for ch, v in zip(BINS, s):
        xyz = coords(m["enu"], m["hz"][ch])
        w = exact_field(xyz, candidate[None])[0] * np.exp(2j * np.pi * xyz[:, 2])
        beams.append(np.einsum("tnp,n->tp", v, w.conj()))
    beams = np.array(beams)
    frames = len(beams[0])
    step = 16
    end = frames // step * step
    power = np.mean(abs(beams[:, :end].reshape(3, -1, step, 2)) ** 2, axis=(2, 3))
    time = 10 + (np.arange(power.shape[1]) + 0.5) * step / FS
    # Signed baseband offsets at a 163.84 ms resolution with 75% overlap.
    win = np.hanning(FINE)
    series = np.lib.stride_tricks.sliding_window_view(beams[1], FINE, axis=0)[
        :: FINE // 4
    ]
    spec = np.fft.fftshift(
        np.fft.fft(series * win / np.linalg.norm(win), axis=2), axes=2
    )
    st = 10 + (np.arange(len(series)) * FINE / 4 + FINE / 2) / FS
    df = np.fft.fftshift(np.fft.fftfreq(FINE, 1 / FS))
    mask = abs(df) <= 160
    spec = (abs(spec[:, :, mask]) ** 2).mean(1)
    # Broadside-independent 5.12 ms images made by summing power after the FFT.
    xyz = coords(m["enu"], m["hz"][16])
    v = zenith(s[1, :end], xyz)
    ap = transferred(xyz, RADIUS, budget=CAP)
    job = Snapshots(ap, device)
    native, nidx = directions(64, SPACING, RADIUS)
    movie = job.series(v).reshape(-1, step, len(nidx)).mean(1)
    top = movie.argmax(1)
    center = (time >= 11.7968) & (time < 12.5)
    k = np.argmax(power[1] * center)
    t0 = time[k]
    print(
        "brightest",
        t0,
        power[:, k],
        "reference",
        np.median(power[:, (time >= 10) & (time < 11)], axis=1),
        flush=True,
    )
    rows = []
    dense = Snapshots(padded(ap, 256), device)
    scenes = {}
    selections = [
        ("pre", -0.25),
        ("rise", -0.041),
        ("peak", 0),
        ("tail", 0.041),
        ("late", 0.25),
    ]
    for name, sec in selections:
        b = np.argmin(abs(time - (t0 + sec)))
        part = v[b * step : (b + 1) * step]
        for group, valid in [
            ("array", True),
            ("odd", m["stand"] % 2 == 1),
            ("even", m["stand"] % 2 == 0),
        ]:
            samples = part * np.asarray(valid).reshape(-1, 1)
            img = dense.series(samples).mean(0)
            pos = lm[img.argmax()]
            ref = exact_field(xyz, lm) @ samples.transpose(1, 0, 2).reshape(
                len(xyz), -1
            )
            ref = np.mean(abs(ref) ** 2, 1) - np.sum(abs(samples) ** 2) / (2 * step)
            az, za = angles(pos)
            rows.append(
                dict(
                    label=name,
                    group=group,
                    time=time[b],
                    az=az,
                    za=za,
                    l=pos[0],
                    m=pos[1],
                    peak=img.max(),
                    distance=separation(pos, candidate),
                    exact_offset=separation(pos, lm[ref.argmax()]),
                    relative_l2=np.linalg.norm(img - ref) / np.linalg.norm(ref),
                )
            )
            scenes[f"{name}_{group}"] = img
    save_csv(out / "split.csv", rows)
    print(rows[6:9], flush=True)
    np.savez_compressed(
        out / "follow.npz",
        lm=lm,
        candidate=candidate,
        time=time,
        power=power,
        st=st,
        df=df[mask],
        spec=spec,
        k=k,
        top=top,
        native=native,
        nidx=nidx,
        movie=movie,
        **scenes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    analyze(args.raw, args.out, args.device)
