"""Paced replay with a copy stream, two device slots and ordered search on one stream."""

import argparse, time
from pathlib import Path
import numpy as np
import torch
from measure import DEVICE, configure, C, load, write, read, HERE, STEP
from search import model, normalise, LM, sun, separation, tensor, calibrate
from pulse_cuda import HISTORY, intensity, RollingBank


def run(job, past, buf, rounds, overlap):
    # Both captures refer to one common detector history and run in the same FIFO.
    compute = torch.cuda.current_stream()
    upload = torch.cuda.Stream() if overlap else compute
    x = [buf[j].to(DEVICE) for j in range(2)]
    graphs = []
    outputs = []

    def step(v):
        a = job(v)
        good = torch.isfinite(torch.view_as_real(v).abs().amax()).float()
        return torch.cat((a.flatten(), good[None]))

    for v in x:
        for _ in range(5):
            step(v)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=compute):
            y = step(v)
        graphs.append(g)
        outputs.append(y)
    ready = [torch.cuda.Event() for j in range(rounds)]
    done = [torch.cuda.Event() for j in range(rounds)]
    out = torch.empty((rounds, outputs[0].numel()), device="cpu", pin_memory=True)
    for e in ready + done:
        e.record()
    # Preserve captured history addresses.
    saved = job.history
    job.reset(past)
    saved.copy_(job.history)
    job.history = saved
    torch.cuda.synchronize()
    t = buf.shape[1]
    period = round(t * STEP * 1e6)
    start = time.perf_counter_ns() + 1000000
    arrivals = [start + j * period for j in range(rounds)]
    complete = []
    launch = []
    j = 0
    while len(complete) < rounds:
        k = len(complete)
        if k < j and done[k].query():
            complete.append(time.perf_counter_ns())
        if j < rounds and time.perf_counter_ns() >= arrivals[j]:
            launch.append(time.perf_counter_ns())
            slot = j % 2
            with torch.cuda.stream(upload):
                if j >= 2:
                    upload.wait_event(done[j - 2])
                x[slot].copy_(buf[j % len(buf)], non_blocking=True)
                ready[j].record()
            compute.wait_event(ready[j])
            graphs[slot].replay()
            out[j].copy_(outputs[slot], non_blocking=True)
            done[j].record()
            j += 1
    a = out.numpy()
    if not (a[:, -1] == 1).all() or not np.isfinite(a).all():
        raise ValueError("nonfinite input or output")
    return (
        (np.array(complete) - arrivals) / 1e6,
        (np.array(launch) - arrivals) / 1e6,
        a[:, :-1].copy(),
    )


def main(root, rep, n):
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
    past = torch.stack(
        [intensity(tensor(tail[:HISTORY, ch]), a) for ch, a in enumerate(steering)]
    )
    del data
    buf = torch.from_numpy(tail[HISTORY : HISTORY + 3584].copy()).pin_memory()
    opts = [(t, overlap) for t in batches for overlap in modes]
    np.random.default_rng(38915 + rep).shuffle(opts)
    rows = []
    compare = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for t, overlap in opts:
            job = RollingBank(steering, scales, weights, past)
            l, delay, got = run(job, past, buf.view(-1, t, 32, 256, 2), n, overlap)
            cycle = 3584 // t
            if n > 2 * cycle:
                np.testing.assert_array_equal(got[cycle:-cycle], got[2 * cycle :])
            if t in compare:
                np.testing.assert_array_equal(compare[t], got)
            compare[t] = got
            print(t, overlap, np.percentile(l, [50, 95, 100]), flush=True)
            for i in range(n):
                rows.append(
                    dict(
                        rep=rep,
                        frames=t,
                        overlap=overlap,
                        batch=i,
                        end_ms=l[i],
                        launch_ms=delay[i],
                    )
                )
    write(root / "cuda-cadence" / f"{stem}{rep}.csv", rows)


def summary(root):
    rows = []
    raw = [read(root / "cuda-cadence" / f"{stem}{j}.csv") for j in range(3)]
    for t in batches:
        for m in modes:
            subset = [
                [r for r in run if int(r["frames"]) == t and int(r["overlap"]) == m]
                for run in raw
            ]
            l = np.array([[float(r["end_ms"]) for r in run] for run in subset])
            delay = np.array([[float(r["launch_ms"]) for r in run] for run in subset])
            first = l + (t - 1) * STEP
            rows.append(
                dict(
                    frames=t,
                    overlap=m,
                    n=l.size,
                    period_ms=t * STEP,
                    launch95_ms=np.quantile(delay, 0.95),
                    end50_ms=np.median(l),
                    end95_ms=np.quantile(l, 0.95),
                    end_max_ms=l.max(),
                    first95_ms=np.quantile(first, 0.95),
                    pending2=(l > 2 * t * STEP).sum(),
                    early50_ms=np.median(l[:, :32]),
                    late50_ms=np.median(l[:, -32:]),
                )
            )
    write(HERE / f"results/{stem}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("rep", choices=["0", "1", "2", "summary"])
    p.add_argument("--rounds", type=int, default=256)
    p.add_argument("--long", action="store_true")
    a = p.parse_args()
    batches, modes, stem = (
        ((16, 32, 64), (1,), "sustain") if a.long else ((32, 64, 128), (0, 1), "pace")
    )
    if a.rep == "summary":
        summary(a.root)
    else:
        main(a.root, int(a.rep), a.rounds)
