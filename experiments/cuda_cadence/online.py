"""Replay the 3360 single-channel trials packed into independent 32-channel streams."""

import argparse
from pathlib import Path
import numpy as np
import torch
from measure import C, DEVICE, configure, HERE, load, write, read, STEP
from search import (
    LM,
    WIDTH,
    HISTORY,
    SIZE,
    N,
    LENGTHS,
    LEVELS,
    sun,
    model,
    separation,
    calibrate,
    tensor,
    normalise,
    intensity,
    injection,
)
from pulse_cuda import RollingBank


def run(root):
    configure(DEVICE)
    out = root / "cuda-cadence"
    chs = np.arange(32)
    head, enu, hz = load(root, "all-32")
    tail, _, _ = load(root, "tail")
    solar = sun()
    xyz = [enu * (h / C) for h in hz]
    steering = torch.stack([model(x) for x in xyz])
    valid = separation(LM, solar) >= 10
    scales = torch.stack(
        [
            normalise(intensity(tensor(head[:1024, ch]), a), valid)
            for ch, a in enumerate(steering)
        ]
    )
    train = head[:1024].copy()
    active = abs(train).max(0) > 0
    count = active.sum(1)
    amp = (abs(train.astype(complex)) ** 2).sum(2).mean(0) / (count * (count - 1))
    del head
    weights, threshold, quiet = calibrate(np.load(out / "trials.npz")["blank"])
    w = tensor(weights[1, 2].astype("f4"))
    cut = threshold[1, 2]
    reference = {
        (int(r["block"]), int(r["length"]), int(r["strength"]), int(r["ch"])): r
        for r in read(out / "pulses.csv")
        if r["method"] == "scaled" and r["stride"] == "slide"
    }
    rows = []
    null = []
    t = 32
    for block in range(N):
        j = block * SIZE
        past = torch.stack(
            [
                intensity(tensor(tail[j : j + HISTORY, ch]), a)
                for ch, a in enumerate(steering)
            ]
        )
        base = tail[j + HISTORY : j + HISTORY + SIZE]

        def detect(raw):
            job = RollingBank(steering, scales, w, past)
            z = torch.stack([job(v) for v in tensor(raw).split(t)]).cpu().numpy()
            z[:, :, 2] += np.arange(0, SIZE, t)[:, None] + 1
            return z

        clean = detect(base)
        np.testing.assert_allclose(
            clean[:, :, 0].max(0), quiet[:, block, 1, 2], rtol=3e-5
        )
        null.extend((clean[:, :, 0] > cut).sum(0))
        for length in LENGTHS:
            waves = [
                injection(ch, block, length, xyz[ch], solar, active[ch], amp[ch])
                for ch in chs
            ]
            for strength in LEVELS:
                mixed = base.copy()
                for ch, (lm, start, wave) in enumerate(waves):
                    mixed[start : start + length, ch] += wave * np.sqrt(strength)
                z = detect(mixed)
                for ch, (lm, start, _) in enumerate(waves):
                    score, choice, end, pix = z[:, ch].T
                    width = WIDTH[choice.astype(int)]
                    peak = score.argmax()
                    ref = reference[block, length, strength, ch]
                    old = np.array(
                        [float(ref[k]) for k in ("score", "width", "end", "pixel")]
                    )
                    values = np.array([score[peak], width[peak], end[peak], pix[peak]])
                    same = np.array_equal(values[1:], old[1:])
                    distance = separation(LM[pix.astype(int)], lm)
                    overlap = np.maximum(
                        0,
                        np.minimum(end, start + length)
                        - np.maximum(end - width, start),
                    )
                    iou = overlap / (width + length - overlap)
                    trigger = score > cut
                    match = trigger & (distance <= 3) & (iou >= 0.5)
                    first = trigger.argmax()

                    def updated(k):
                        limit = min(len(score), first + 1 + k)
                        return int(match[score[:limit].argmax()])

                    rows.append(
                        dict(
                            ch=ch,
                            block=block,
                            length=length,
                            strength=strength,
                            same=int(same),
                            rel=abs(values[0] / old[0] - 1),
                            original=int(ref["detected"]),
                            top=int(match[peak]),
                            any=int(match.any()),
                            first=int(match[first]),
                            update1=updated(1),
                            update2=updated(2),
                            update3=updated(3),
                            reports=trigger.sum(),
                            collect_ms=(
                                ((match.argmax() + 1) * t - start) * STEP
                                if match.any()
                                else ""
                            ),
                        )
                    )
    write(out / "online.csv", rows)
    summary = []
    for length in [0, *LENGTHS]:
        q = [r for r in rows if not length or r["length"] == length]
        d = [r["collect_ms"] for r in q if r["any"]]
        summary.append(
            dict(
                length=length,
                n=len(q),
                **{
                    k: sum(r[k] for r in q)
                    for k in (
                        "same",
                        "original",
                        "top",
                        "any",
                        "first",
                        "update1",
                        "update2",
                        "update3",
                        "reports",
                    )
                },
                worst_rel=max(r["rel"] for r in q),
                collect50_ms=np.median(d),
                collect95_ms=np.quantile(d, 0.95)
            )
        )
    write(HERE / "results/online.csv", summary)
    write(
        HERE / "results/quiet.csv",
        [
            dict(
                blocks=len(null),
                positive=np.count_nonzero(null),
                chunks=len(null) * SIZE // t,
                reports=sum(null),
            )
        ],
    )
    print(summary[0], len(null), np.count_nonzero(null), sum(null))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
