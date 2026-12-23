"""Validate the 45-degree NPU API timings against the corresponding images."""

from pathlib import Path
import argparse
import json
import numpy as np

from replay import ROOT, sha, sources
from synthetic import covariance
from field_kernel import C, design, directions
from models import exact, project, save_csv


def check(data, base, out):
    summary = []
    samples = []
    src = sources("npu:0")
    for rel in ("src/ascend/dual_imager.py", "experiments/epic_widefield/timing.py"):
        src[rel] = sha(ROOT / rel)
    lm, _ = directions(64, 0.5, 45)
    for name in ("tart-all-513", "aavs2-all-32"):
        path = data / (name + ".npz")
        digest = sha(path)
        with np.load(path) as z:
            ch = len(z["freq_hz"]) // 2
            hz = z["freq_hz"][ch]
            enu = z["enu_m"]
            v = np.ascontiguousarray(z["voltage"][:, ch])
        xyz = (enu - enu.mean(0)) * (hz / C)
        ref = exact(xyz, lm)
        field = design(xyz).response(lm)
        for t in (64, len(v)):
            cov = covariance(v[:t])
            target = dict(fx=project(ref, cov), joint=project(field, cov))
            for rep in range(3):
                meta = json.loads((base / f"timing-{rep}.json").read_text())
                if (
                    meta["sources"] != src
                    or meta["fft"] != "ASDSIP"
                    or meta["hf32"]
                    or meta["rep"] != rep
                    or meta["device"] != "npu:0"
                ):
                    raise ValueError("mismatched code or device")
                (case,) = [
                    r for r in meta["cases"] if r["name"] == name and r["frames"] == t
                ]
                if (case["source"], case["ch"], case["hz"], len(case["samples"])) != (
                    digest,
                    ch,
                    hz,
                    24,
                ):
                    raise ValueError("mismatched input")
                with np.load(base / f"{name}-{t}-{rep}.npz") as z:
                    for key in ("fx", "joint"):
                        y = target[key]
                        got = z[key].astype(float)
                        valid = np.linalg.norm(y, axis=0) > 0
                        rel = np.linalg.norm(
                            got[:, valid] - y[:, valid], axis=0
                        ) / np.linalg.norm(y[:, valid], axis=0)
                        if np.any(got[:, ~valid]) or not np.max(rel) < 1e-4:
                            raise ValueError(f"bad benchmark image {name}, {key}")
                        rows = [r for r in case["samples"] if r["method"] == key]
                        if [(r["round"], r["slot"]) for r in rows] != [
                            (k, (k + rep + int(key == "joint")) % 2) for k in range(12)
                        ]:
                            raise ValueError("unbalanced order")
                        ms = [r["ms"] for r in rows]
                        if not np.all(np.isfinite(ms)) or min(ms) <= 0:
                            raise ValueError("invalid time")
                        info = dict(name=name, ch=ch, frames=t, rep=rep, grid=key)
                        summary.append(
                            dict(
                                **info,
                                p50_ms=np.median(ms),
                                p95_ms=np.percentile(ms, 95),
                                max_matched_l2=max(rel),
                            )
                        )
                        samples.extend(
                            dict(**info, round=r["round"], slot=r["slot"], ms=r["ms"])
                            for r in rows
                        )
            for k in ("fx", "joint"):
                times = [
                    r["p50_ms"]
                    for r in summary
                    if r["name"] == name and r["grid"] == k and r["frames"] == t
                ]
                print(name, t, k, np.round(times, 3), np.median(times))
    save_csv(out / "times.csv", summary)
    save_csv(out / "samples.csv", samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("data", "base", "out"):
        p.add_argument(a, type=Path)
    a = p.parse_args()
    check(a.data, a.base, a.out)
