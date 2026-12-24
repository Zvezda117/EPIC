"""Paired voltage injections and independent scoring of width/phase coverage."""

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from measure import HERE, DEVICE, C, configure, load, exact_field, write, read
from field_kernel import directions
from pulse_cuda import WIDTHS, HISTORY, intensity, trace

sys.path.insert(0, str(HERE.parent / "sky_validation"))
from sky import targets, separation

STRIDES = ("whole", "half", "slide")
LENGTHS = (4, 7, 13, 24, 45)
LEVELS = (6, 12, 24)
LM, INDEX = directions(64, 0.5, 45.0)
WIDTH = np.array(WIDTHS)
SIZE = 512
N = 7


def sun():
    start = json.loads(
        (HERE.parent / "bounded_window/results/reference.json").read_text()
    )["start_unix"]
    return targets(start + 0.142)[0]


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), device=DEVICE)


def model(x, lm=LM):
    return tensor(exact_field(x, lm).T.astype("c8"))


def normalise(p, valid):
    std = p.std(0, correction=0)
    if not (std > 0).all():
        raise ValueError("invalid noise scale")
    return tensor(valid.astype("f4")) / std


def peaks(z):
    # z[width,end sample,power or pixel], inclusive time indices.
    values = []
    for step in (WIDTH, WIDTH // 2, np.ones(len(WIDTH), int)):
        selected = []
        for i, d in enumerate(step):
            j = (1 + z[i, d - 1 :: d, 0].argmax()) * d - 1
            selected.append([*z[i, j], j + 1])
        values.append(selected)
    return np.array(values)


def background(p, scale, offset, count):
    return np.array(
        [
            peaks(trace(p[j - HISTORY : j + SIZE], scale).cpu().numpy())
            for j in range(offset, offset + count * SIZE, SIZE)
        ]
    )


def injection(ch, block, length, x, solar, active, amp):
    rng = np.random.default_rng([241224, ch, block, length])
    while True:
        n = rng.uniform(np.cos(np.deg2rad(42)), 1)
        az = rng.uniform(0, 2 * np.pi)
        lm = np.sqrt(1 - n * n) * np.array([np.sin(az), np.cos(az)])
        if separation(lm, solar) >= 13:
            break
    onset = int(rng.integers(0, SIZE - 64 - length + 1))
    phase = exact_field(x, lm[None])[0].conj()
    wave = rng.normal(size=(length, 2, 2)).view("c16")[..., 0] / np.sqrt(2)
    signal = (
        phase[None, :, None]
        * wave[:, None, :]
        * active[None, :, :]
        * np.sqrt(amp / np.sqrt(length))
    )
    return lm, onset, signal


def simulate(root):
    configure(DEVICE)
    out = root / "cuda-cadence"
    head, enu, hz = load(root, "all-32")
    tail, pos, freq = load(root, "tail")
    np.testing.assert_array_equal(enu, pos)
    np.testing.assert_array_equal(hz, freq)
    solar = sun()
    valid = separation(LM, solar) >= 10
    blank = []
    injected = []
    truth = []
    for ch in range(32):
        x = enu * (hz[ch] / C)
        steering = model(x)
        train = head[:1024, ch]
        base = tail[:, ch]
        p = intensity(tensor(head[:4096, ch]), steering)
        q = normalise(p[:1024], valid)
        future = intensity(tensor(base), steering)
        blank.append(
            np.concatenate(
                (background(p, q, 1024, 6), background(future, q, HISTORY, N))
            )
        )
        active = abs(train).max(0) > 0
        assert np.array_equal(active, (abs(base).max(0) > 0))
        count = active.sum(0)
        amp = (abs(train.astype(complex)) ** 2).sum(1).mean(0) / (count * (count - 1))
        for block in range(N):
            start = HISTORY + block * SIZE
            clean = base[start - HISTORY : start + SIZE].copy()
            for length in LENGTHS:
                lm, onset, signal = injection(ch, block, length, x, solar, active, amp)
                sl = slice(HISTORY + onset, HISTORY + onset + length)
                for strength in LEVELS:
                    v = clean.copy()
                    v[sl] += signal * np.sqrt(strength)
                    z = trace(intensity(tensor(v), steering), q).cpu().numpy()
                    injected.append(peaks(z))
                    truth.append([ch, block, length, strength, *lm, onset])
        print(ch, flush=True)
    np.savez(out / "trials.npz", blank=blank, injected=injected, truth=truth)


def calibrate(blank):
    # Disjoint end samples for scale, width calibration, threshold, and test.
    scale = np.quantile(blank[:, :2, :, :, 0], 0.95, axis=(0, 1))
    weights = np.stack([np.ones_like(scale), 1 / scale])
    values = (blank[:, :, None, :, :, 0] * weights).max(-1)
    threshold = np.quantile(values[:, 2:6], 0.95, axis=(0, 1))
    return weights, threshold, values[:, 6:]


def score(root):
    out = root / "cuda-cadence"
    with np.load(out / "trials.npz") as ar:
        blank = ar["blank"]
        data = ar["injected"]
        t = ar["truth"]
    assert data.shape == (32 * N * len(LENGTHS) * len(LEVELS), 3, 5, 3)
    assert np.isfinite(data).all() and np.isfinite(blank).all()
    weights, threshold, quiet = calibrate(blank)
    ch, block, length, power, l, m, onset = t.T
    loc = t[:, 4:6]
    rows = []
    summary = []
    details = []
    hits = {}
    records = []
    for h, label in enumerate(("raw", "scaled")):
        for s, name in enumerate(STRIDES):
            w = weights[h, s]
            cut = threshold[h, s]
            z = data[:, s, :, 0] * w
            pick = z.argmax(1)
            cand = data[np.arange(len(t)), s, pick]
            width = WIDTH[pick]
            end = cand[:, 2]
            d = separation(loc, LM[cand[:, 1].astype(int)])
            overlap = np.maximum(
                0, np.minimum(end, onset + length) - np.maximum(end - width, onset)
            )
            iou = overlap / (width + length - overlap)
            found = (d <= 3) & (iou >= 0.5)
            trigger = z.max(1) > cut
            hit = found & trigger
            hits[label, name] = hit
            rows.append(
                dict(
                    method=label,
                    stride=name,
                    threshold=cut,
                    quiet=int((quiet[:, :, h, s] > cut).sum()),
                    total=32 * N,
                    **{f"weight{u}": e for u, e in zip(WIDTHS, w)},
                )
            )
            for u in [0, *LENGTHS]:
                for level in [0, *LEVELS]:
                    mask = ((u == 0) | (length == u)) & (
                        (level == 0) | (power == level)
                    )
                    summary.append(
                        dict(
                            method=label,
                            stride=name,
                            length=u,
                            strength=level,
                            n=mask.sum(),
                            angle=(d[mask] <= 3).sum(),
                            top=found[mask].sum(),
                            detected=hit[mask].sum(),
                            **{f"width{j}": (width[mask] == j).sum() for j in WIDTHS},
                        )
                    )
            for j, row in enumerate(t):
                records.append(
                    dict(
                        id=j,
                        method=label,
                        stride=name,
                        ch=int(ch[j]),
                        block=int(block[j]),
                        length=int(length[j]),
                        strength=int(power[j]),
                        onset=int(onset[j]),
                        l=l[j],
                        m=m[j],
                        score=z[j, pick[j]],
                        pixel=int(cand[j, 1]),
                        width=width[j],
                        end=int(end[j]),
                        deg=d[j],
                        iou=iou[j],
                        top=int(found[j]),
                        detected=int(hit[j]),
                    )
                )
    # Cluster entire frequency channels, including all blocks, widths and levels.
    rng = np.random.default_rng(76111)
    idx = rng.integers(32, size=(5000, 32))
    for base, new in [(("raw", s), ("scaled", s)) for s in STRIDES] + [
        ((label, a), (label, b))
        for label in ("raw", "scaled")
        for a, b in (("whole", "half"), ("half", "slide"), ("whole", "slide"))
    ]:
        diff = hits[new].astype(int) - hits[base]
        for u in [0, *LENGTHS]:
            delta = diff[(u == 0) | (length == u)]
            cl = delta.reshape(32, -1).mean(1)
            lo, hi = np.quantile(cl[idx].mean(1), [0.025, 0.975])
            details.append(
                dict(
                    base="_".join(base),
                    new="_".join(new),
                    length=u,
                    n=len(delta),
                    gain=(delta > 0).sum(),
                    lost=(delta < 0).sum(),
                    difference=delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write(out / "pulses.csv", records)
    write(HERE / "results/pulse.csv", summary)
    write(HERE / "results/thresholds.csv", rows)
    write(HERE / "results/paired.csv", details)
    for row in summary:
        if not row["length"] and not row["strength"]:
            print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    if not a.score_only:
        simulate(a.root)
    score(a.root)
