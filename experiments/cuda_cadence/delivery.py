"""Measure warm API service and model the queue for a regularly sampled input."""

import argparse, time
import numpy as np
import torch
from measure import (
    configure,
    DEVICE,
    load,
    C,
    STEP,
    design,
    WindowsCuda,
    write,
    read,
    HERE,
)


class Replay:
    """One input buffer and one captured device graph per shape. Host copies outside."""

    def __init__(self, fn, example):
        self.x = torch.as_tensor(example, device=DEVICE)
        for _ in range(4):
            fn(self.x)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.y = fn(self.x)

    def __call__(self, v):
        if (
            v.shape != self.x.shape
            or v.dtype != np.complex64
            or not np.isfinite(v.view("f4")).all()
        ):
            raise ValueError("invalid input")
        self.x.copy_(torch.from_numpy(v))
        self.graph.replay()
        result = self.y.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("invalid output")
        return result


def latency(ms, b, f):
    # Completion time relative to the end of each batch, FIFO single server.
    period = b * f * STEP
    elapsed = 0.0
    first = []
    for service in ms:
        elapsed = max(0.0, elapsed - period) + service
        first.append((b - 1) * f * STEP + elapsed)
    return np.array(first)


def main(root, rep, count):
    configure(DEVICE)
    rng = np.random.default_rng(106613 + rep)
    data, enu, hz = load(root, "all-32")
    x = enu * (hz[16] / C)
    volt = data[:, 16].copy()
    del data
    job = WindowsCuda(design(x), x, DEVICE)
    rows = []
    pairs = [(f, 2**b) for f in (4, 8, 16) for b in range((512 // f).bit_length())]
    rng.shuffle(pairs)
    with torch.cuda.stream(torch.cuda.Stream()):
        for f, b in pairs:
            t = f * b
            inputs = [volt[j : j + t] for j in range(0, len(volt) - t + 1, t)]
            methods = [
                (path, api)
                for path in ("exact", "sparse", "dense")
                for api in ("eager", "graph")
            ]
            rng.shuffle(methods)
            for path, api in methods:
                plain = lambda v: job.image(v, f, path)
                fn = (
                    plain
                    if api == "eager"
                    else Replay(lambda v: job.compute(v, f, path), inputs[0])
                )
                for j in range(2):
                    np.testing.assert_array_equal(fn(inputs[j]), plain(inputs[j]))
                for j in range(12):
                    fn(inputs[j % len(inputs)])
                stamps = [time.perf_counter_ns()]
                for j in range(count):
                    fn(inputs[j % len(inputs)])
                    stamps.append(time.perf_counter_ns())
                rows.extend(
                    dict(rep=rep, frames=f, batch=b, path=path, api=api, round=j, ms=ms)
                    for j, ms in enumerate(np.diff(stamps) / 1e6)
                )
                del fn
            print(f, b, flush=True)
    write(root / "cuda-cadence" / f"delivery{rep}.csv", rows)


def summary(root):
    from collections import defaultdict

    groups = defaultdict(lambda: defaultdict(list))
    for rep in range(3):
        for r in read(root / "cuda-cadence" / f"delivery{rep}.csv"):
            group = groups[int(r["frames"]), int(r["batch"]), r["path"], r["api"]][rep]
            assert len(group) == int(r["round"]) and rep == int(r["rep"])
            group.append(float(r["ms"]))
    report = []
    for (f, b, path, api), g in sorted(groups.items()):
        assert len(g) == 3
        v = np.array(list(g.values()))
        first = np.array([latency(q, b, f) for q in v])
        report.append(
            dict(
                frames=f,
                batch=b,
                path=path,
                api=api,
                n=v.size,
                period_ms=f * b * STEP,
                mean_ms=v.mean(),
                median_ms=np.median(v),
                p95_ms=np.quantile(v, 0.95),
                worst_mean=v.mean(1).max(),
                stable=int(v.mean(1).max() < f * b * STEP),
                wait_ms=(b - 1) * f * STEP,
                first50_ms=np.median(first),
                first95_ms=np.quantile(first, 0.95),
            )
        )
    assert len(report) == 126
    write(HERE / "results/delivery.csv", report)
    for f in (4, 8, 16):
        for path in ("exact", "sparse", "dense"):
            for api in ("eager", "graph"):
                q = [
                    r
                    for r in report
                    if r["frames"] == f
                    and r["path"] == path
                    and r["api"] == api
                    and r["stable"]
                ]
                if q:
                    best = min(q, key=lambda r: r["first95_ms"])
                    print(
                        f,
                        path,
                        api,
                        q[0]["batch"],
                        best["batch"],
                        round(best["first95_ms"], 4),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=__import__("pathlib").Path)
    p.add_argument("run", choices=["0", "1", "2", "summary"])
    p.add_argument("--count", type=int, default=256)
    args = p.parse_args()
    if args.run == "summary":
        summary(args.root)
    else:
        main(args.root, int(args.run), args.count)
