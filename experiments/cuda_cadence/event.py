"""Replay the 55.25 MHz LH011 event on the same five causal filter widths."""

import argparse, sys
from pathlib import Path
import numpy as np
from measure import HERE, DEVICE, configure, write
from search import LM, WIDTH, model, normalise, separation, tensor, peaks
from pulse_cuda import HISTORY, trace, intensity

sys.path.insert(0, str(HERE.parent / "lwa_sky"))
from north import channels, coords, zenith
from echo import BINS, FS, index


def run(root):
    configure(DEVICE)
    path = root / "archive-search/lwa_continuous.tbn"
    ix = index(path)
    meta, train = channels(path, 130, BINS, ix)
    _, test = channels(path, 131, BINS, ix)
    rows = []
    maps = []
    traces = []
    times = []
    for ch, past, now in zip(BINS, train, test):
        hz = meta["hz"][ch]
        xyz = coords(meta["enu"], hz)
        a = model(xyz)
        p = intensity(tensor(zenith(np.concatenate((past, now)), xyz)), a)
        scale = normalise(p[: len(past)], np.ones(len(LM), bool))
        history = p[len(past) - HISTORY :]
        z = trace(history, scale).cpu().numpy()
        hi = peaks(z)[2]
        i = hi[:, 0].argmax()
        peak, pix, end = hi[i]
        pix, end = int(pix), int(end)
        length = WIDTH[i]
        winner = LM[pix]
        t = HISTORY + end
        raw = history.cpu().numpy().astype(float)
        # Independent FP64 time-window average of the stored intensity images.
        on = raw[t - length : t].mean(0)
        off = raw[t - length - 128 : t - length].mean(0)
        image = (on - off) * scale.cpu().numpy() / np.sqrt(1 / length + 1 / 128)
        np.testing.assert_allclose(image[pix], peak, rtol=2e-5)
        assert pix == image.argmax()
        maps.append(image)
        traces.append(z[:, :, 0].max(0))
        times.append(11 + (np.arange(len(now)) + 1) / FS)
        for j, (score, k, b) in enumerate(hi):
            lm = LM[int(k)]
            rows.append(
                dict(
                    channel=ch,
                    hz=hz,
                    width=WIDTH[j],
                    best=int(j == i),
                    start=11 + (b - WIDTH[j]) / FS,
                    end=11 + b / FS,
                    score=score,
                    l=lm[0],
                    m=lm[1],
                    az=np.rad2deg(np.arctan2(*lm)) % 360,
                    alt=np.rad2deg(np.arccos(np.linalg.norm(lm))),
                    offset_deg=separation(lm, [0.15573, -0.31147]),
                )
            )
        print(ch, peak, winner, length, 11 + (end - length) / FS, 11 + end / FS)
    write(HERE / "results/event.csv", rows)
    np.savez(root / "cuda-cadence/event.npz", maps=maps, traces=traces, times=times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
