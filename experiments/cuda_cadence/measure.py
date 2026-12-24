"""Replay the fixed-512-frame API measurements with all four polarization planes."""

import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
import triton

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src/python"))
from cadence_cuda import WindowsCuda
from field_kernel import design, exact_field, C
from field_imager import configure
from bounded_window import design_window, R

DEVICE = "cuda:0"
STEP = 0.03456  # milliseconds per fine-channel sample


def write(path, rows):
    with open(path, "w", newline="") as f:
        data = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        data.writeheader()
        data.writerows(rows)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load(root, segment):
    with np.load(root / "inputs" / f"aavs2-{segment}.npz") as z:
        enu = z["enu_m"]
        return z["voltage"], enu - enu.mean(0), z["freq_hz"]


def capped(x):
    cap = design_window(np.zeros((1, 3)), "kb_ls").inverse(np.array([[R, 0.0]]))[0] ** 2
    return design_window(x, budget=cap)


def oracle(v, a):
    # Independent NumPy double electric sums with per-station directional self terms.
    x, y = v.astype(complex).transpose(2, 0, 1)
    u, w = x @ a.T, y @ a.T
    power = abs(a.T) ** 2

    def cross(i, j, p, q):
        return p * q.conj() - (i * j.conj()) @ power

    xy = cross(x, y, u, w)
    return np.stack(
        (cross(x, x, u, u).real, cross(y, y, w, w).real, xy.real, xy.imag), -1
    )


def relative(x, y):
    den = np.linalg.norm(y, axis=1)
    err = np.linalg.norm(x - y, axis=1)
    if np.any(err[den == 0]):
        raise ValueError("unexpected signal on an absent plane")
    return (err / np.where(den, den, 1)).max()


def measure(root, out, rep):
    out.mkdir(exist_ok=True, parents=True)
    meta = configure(DEVICE)
    meta.update(
        torch=torch.__version__,
        numpy=np.__version__,
        triton=triton.__version__,
        tf32=torch.backends.cuda.matmul.allow_tf32,
    )
    (out / f"config{rep}.json").write_text(json.dumps(meta, indent=2) + "\n")
    rng = np.random.default_rng(261224 + rep)
    rows = []
    errors = []
    for segment, channels in (("all-32", [16]), ("tail", [0, 16, 31])):
        data, enu, hz = load(root, segment)
        for ch in channels:
            x = enu * (hz[ch] / C)
            v = data[:512, ch].copy()
            ap = design(x)
            fit = capped(x)
            job = WindowsCuda(ap, x, DEVICE)
            new = WindowsCuda(fit, x, DEVICE)
            if not rep:
                refs = [
                    oracle(v, a)
                    for a in (
                        exact_field(x, job.lm),
                        ap.response(job.lm),
                        fit.response(job.lm),
                    )
                ]
            for f in rng.permutation(
                [4, 8, 16, 32, 64, 128, 256, 512]
                if segment == "all-32"
                else [4, 16, 64, 512]
            ):
                f = int(f)
                w = 512 // f
                opts = {
                    name: (job, name, None, idx)
                    for name, idx in (("exact", 0), ("dense", 1), ("sparse", 1))
                }
                opts["capped"] = (new, "sparse", None, 2)
                for path in ("fx", "split"):
                    for b in [w] + [q for q in (8, 32) if q < w]:
                        opts[path + ("" if b == w else str(b))] = (job, path, b, 0)
                values = {}
                for r in range(-4, 12):
                    for slot, k in enumerate(rng.permutation(list(opts))):
                        model, path, group, i = opts[k]
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        got = model.image(v, f, path, group)
                        torch.cuda.synchronize()
                        ms = (time.perf_counter_ns() - start) / 1e6
                        if r >= 0:
                            rows.append(
                                dict(
                                    segment=segment,
                                    ch=ch,
                                    frames=f,
                                    rep=rep,
                                    method=k,
                                    round=r,
                                    slot=slot,
                                    ms=ms,
                                )
                            )
                        if k not in values:
                            if not np.isfinite(got).all():
                                raise ValueError(k)
                            values[k] = got
                            if not rep:

                                def ref(j):
                                    return refs[j].reshape(w, f, -1, 4).mean(1)

                                same = relative(got, ref(i))
                                if same > 2e-5:
                                    raise ValueError((k, same))
                                errors.append(
                                    dict(
                                        segment=segment,
                                        ch=ch,
                                        frames=f,
                                        method=k,
                                        matching=same,
                                        sky=relative(got, ref(0)),
                                    )
                                )
                        elif not np.array_equal(values[k], got):
                            raise ValueError("unstable output " + k)
                print(segment, ch, f, flush=True)
    write(out / f"samples{rep}.csv", rows)
    if not rep:
        write(out / "errors.csv", errors)


def summary(out, dest):
    rows = sum((read(out / f"samples{rep}.csv") for rep in range(3)), [])
    errors = read(out / "errors.csv")
    cases = sorted(set((r["segment"], int(r["ch"]), int(r["frames"])) for r in rows))
    assert len(cases) == 20
    report = []
    for segment, ch, f in cases:

        def subset(data):
            return [
                r
                for r in data
                if r["segment"] == segment
                and int(r["ch"]) == ch
                and int(r["frames"]) == f
            ]

        stats = subset(rows)
        sky = {r["method"]: float(r["sky"]) for r in subset(errors)}
        times = {}
        for key in sorted(sky):
            block = [
                [
                    float(r["ms"])
                    for r in stats
                    if r["method"] == key and int(r["rep"]) == rep
                ]
                for rep in range(3)
            ]
            assert all(len(q) == 12 for q in block)
            times[key] = np.median(np.median(block, axis=1))
        best = min((k for k in sky if k.startswith(("fx", "split"))), key=times.get)
        report.append(
            dict(
                segment=segment,
                ch=ch,
                frames=f,
                images=512 // f,
                fx_method=best,
                fx_ms=times[best],
                exact_ms=times["exact"],
                dense_ms=times["dense"],
                sparse_ms=times["sparse"],
                capped_ms=times["capped"],
                fx_over_exact=times[best] / times["exact"],
                fx_over_sparse=times[best] / times["sparse"],
                base_error=sky["sparse"],
                capped_error=sky["capped"],
                exact_error=sky["exact"],
                worst_numeric=max(float(r["matching"]) for r in subset(errors)),
            )
        )
    write(dest / "cuda.csv", report)
    print(len(rows), "samples", len(errors), "checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", choices=["0", "1", "2", "summary"])
    a = p.parse_args()
    out = a.root / "cuda-cadence"
    if a.run == "summary":
        summary(out, HERE / "results")
    else:
        measure(a.root, out, int(a.run))
