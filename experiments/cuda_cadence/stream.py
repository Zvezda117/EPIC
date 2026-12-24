"""End-to-end measurement for causal, simultaneous per-channel peak delivery."""

import argparse, time
from pathlib import Path
import numpy as np
import torch
from measure import DEVICE, configure, C, load, write, read, HERE, STEP
from search import model, normalise, LM, sun, separation, tensor, calibrate
from pulse_cuda import Bank, RollingBank, HISTORY, trace, intensity


def check(job, head, weights, volt, frames):
    # Replay contiguous real chunks and compare all per-channel block winners.
    job.reset(head) if isinstance(job, RollingBank) else job.history.copy_(head)
    peaks = []
    for i in range(0, len(volt), frames):
        z = job(volt[i : i + frames]).cpu().numpy()
        z[:, 2] += i
        peaks.append(z)
    z = np.array(peaks)
    return z[z[:, :, 0].argmax(0), np.arange(z.shape[1])]


def bench(volt, job, rounds, device_only):
    # Calibrated host inputs are in pinned memory, ready for I/O.
    x = volt[0].to(DEVICE)

    def step():
        y = job(x)
        finite = torch.isfinite(torch.view_as_real(x).abs().amax()).float()
        return torch.cat((y.flatten(), finite[None]))

    for _ in range(5):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = step()
    out = torch.empty_like(y, device="cpu", pin_memory=True)

    def run(j):
        if not device_only:
            x.copy_(volt[j % len(volt)], non_blocking=True)
        graph.replay()
        out.copy_(y, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        a = out.numpy()
        if a[-1] != 1 or not np.isfinite(a).all():
            raise ValueError("invalid data or peak")

    for j in range(10):
        run(j)
    stamp = [time.perf_counter_ns()]
    for j in range(rounds):
        run(j)
        stamp.append(time.perf_counter_ns())
    return np.diff(stamp) / 1e6


def main(root, rep, rounds):
    configure(DEVICE)
    data, enu, hz = load(root, "all-32")
    tail, _, _ = load(root, "tail")
    valid = separation(LM, sun()) >= 10
    steering = torch.stack([model(enu * (h / C)) for h in hz])
    weights = tensor(
        calibrate(np.load(root / "cuda-cadence/trials.npz")["blank"])[0][1, 2].astype(
            "f4"
        )
    )
    scales = torch.stack(
        [
            normalise(intensity(tensor(data[:1024, ch]), a), valid)
            for ch, a in enumerate(steering)
        ]
    )
    del data
    past = torch.stack(
        [intensity(tensor(tail[:HISTORY, ch]), a) for ch, a in enumerate(steering)]
    )
    volt = tensor(tail[HISTORY : HISTORY + 512])
    if rep == 0:
        ref = []
        for ch, a in enumerate(steering):
            z = trace(
                torch.cat((past[ch], intensity(volt[:, ch].contiguous(), a))),
                scales[ch],
            )
            score = (z[:, :, 0] * weights[:, None]).cpu().numpy()
            i, j = np.unravel_index(score.argmax(), score.shape)
            ref.append([score[i, j], i, j, z[i, j, 1].item()])
        job = backend(steering, scales, weights, past)
        for frames in (13, 32, 64, 128, 256, 512):
            got = check(job, past, weights, volt, frames)
            np.testing.assert_allclose(got, ref, rtol=2e-5, atol=2e-6)
        print("32 channels, every split matches the one-pass replay", flush=True)
    options = [
        (c, t, device)
        for c in (1, 8, 16, 32)
        for t in (16, 32, 64, 128, 256, 512)
        for device in (False, True)
    ]
    rng = np.random.default_rng(60128 + rep)
    rng.shuffle(options)
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for c, t, device in options:
            job = backend(steering[:c], scales[:c], weights, past[:c])
            buf = torch.from_numpy(
                tail[HISTORY : HISTORY + 7 * 512, :c].copy()
            ).pin_memory()
            v = buf.view(-1, t, c, 256, 2)
            times = bench(v, job, rounds, device)
            mode = "resident" if device else "pinned"
            print(
                c,
                t,
                mode,
                round(np.median(times), 4),
                round(times.mean() / (t * STEP), 3),
                flush=True,
            )
            rows.extend(
                dict(rep=rep, channels=c, frames=t, mode=mode, slot=j, ms=ms)
                for j, ms in enumerate(times)
            )
    write(root / "cuda-cadence" / f"{stem}{rep}.csv", rows)


def summary(root):
    from collections import defaultdict
    from delivery import latency

    groups = defaultdict(lambda: defaultdict(list))
    for rep in range(3):
        for r in read(root / "cuda-cadence" / f"{stem}{rep}.csv"):
            a = groups[int(r["channels"]), int(r["frames"]), r["mode"]][rep]
            assert len(a) == int(r["slot"])
            a.append(float(r["ms"]))
    rows = []
    for (c, t, mode), g in sorted(groups.items()):
        assert len(g) == 3
        v = np.array(list(g.values()))
        first = np.array([latency(ms, t, 1) for ms in v])
        rows.append(
            dict(
                channels=c,
                frames=t,
                mode=mode,
                n=v.size,
                period_ms=t * STEP,
                median_ms=np.median(v),
                mean_ms=v.mean(),
                p95_ms=np.quantile(v, 0.95),
                worst_mean_ms=v.mean(1).max(),
                stable=int(v.mean(1).max() < t * STEP),
                first95_ms=np.quantile(first, 0.95),
            )
        )
    assert len(rows) == 48
    write(HERE / f"results/{stem}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("rep", choices=["0", "1", "2", "summary"])
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--rolling", action="store_true")
    a = p.parse_args()
    backend, stem = (RollingBank, "rolling") if a.rolling else (Bank, "stream")
    if a.rep == "summary":
        summary(a.root)
    else:
        main(a.root, int(a.rep), a.rounds)
