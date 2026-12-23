"""Check each later integration and retain the fastest tested FX for that case."""

from pathlib import Path
import argparse
import json
import hashlib
import numpy as np

from score import METHODS, ROOT, digest, read, relative, require, write


def score(data, out):
    summary = []
    samples = []
    errors = []
    metadata = {}
    for rep in range(3):
        meta = read(data / f"tail{rep}" / "meta.json")
        require(meta["rep"] == rep and not meta.get("hf32", False), "tail metadata")
        if rep:
            require({**meta, "rep": 0} == metadata["tail0"], "environment")
        metadata[f"tail{rep}"] = meta
        for f, h in meta["sources"].items():
            require(
                hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, "source " + f
            )
    for ch in (0, 16, 31):
        src = read(data / "tail" / f"{ch}.json")
        metadata[f"input{ch}"] = src
        with np.load(data / "tail_oracle" / f"{ch}.npz") as z:
            base = z["base"]
            require(
                z["voltage"] == src["voltage"] and z["enu"] == src["enu"],
                "tail reference inputs",
            )
        for w in (1, 8, 32, 128):
            tag = f"{ch}-{w}"
            joint, exact = base.reshape(2, w, 128 // w, 1605, 4).mean(2)
            methods = METHODS.copy()
            if w == 1:
                methods.add("fx_old")
            for chunk in (8, 32):
                if w > chunk:
                    methods.update(f"{m}_{chunk}" for m in ["fx_gram", "fx_split"])
            times = {k: [] for k in sorted(methods)}
            conf = dict(ch=ch, images=w, frames=512 // w)
            for rep in range(3):
                d = data / f"tail{rep}"
                info = read(d / (tag + ".json"))
                require(
                    info["ch"] == ch
                    and info["images"] == w
                    and all(info[k] == src[k] for k in ["voltage", "enu", "hz"]),
                    "inputs " + tag,
                )
                if not rep:
                    hashes = info["hashes"]
                require(hashes == info["hashes"], "tail stability " + tag)
                with np.load(d / (tag + ".npz")) as arrays:
                    require(
                        set(arrays.files) == methods == set(hashes), "methods " + tag
                    )
                    for k in sorted(methods):
                        a = arrays[k]
                        require(
                            a.dtype == np.float32
                            and a.shape == ((1605, 4) if w == 1 else exact.shape)
                            and digest(a) == hashes[k],
                            "array " + k,
                        )
                        got = a.reshape(exact.shape).astype(float)
                        same = relative(
                            got,
                            joint
                            if k.startswith("fft_") or k == "project_joint"
                            else exact,
                        )
                        sky = relative(got, exact)
                        require(
                            np.all(same < 1.0e-4) and np.isfinite(sky).all(),
                            "tail check " + tag + k,
                        )
                        errors.append(
                            dict(
                                **conf,
                                rep=rep,
                                method=k,
                                matching_l2=same.max(),
                                sky_l2=sky.max(),
                            )
                        )
                rows = info["api"]
                require(len(rows) == 12 * len(methods), "rounds")
                for j in range(12):
                    cycle = [r for r in rows if r["round"] == j]
                    require(
                        {r["method"] for r in cycle} == methods
                        and {r["slot"] for r in cycle} == set(range(len(methods))),
                        "incomplete cycle",
                    )
                for r in rows:
                    require(np.isfinite(r["ms"]) and r["ms"] > 0, "time")
                    samples.append(dict(**conf, rep=rep, **r))
                for k in times:
                    times[k].append(
                        np.median([r["ms"] for r in rows if r["method"] == k])
                    )
            ms = {k: np.median(seq) for k, seq in times.items()}
            fx = min((m for m in ms if m.startswith("fx_")), key=ms.get)
            row = dict(**conf, best_fx=fx, fx_ms=ms[fx])
            for k in sorted(
                METHODS
                | {"fx_old", "fx_split_8", "fx_split_32", "fx_gram_8", "fx_gram_32"}
            ):
                row[k] = ms.get(k, "")
            for k in ("fft_dense", "fft_sparse", "project_joint", "project_3d"):
                row[k + "_vs_fx"] = ms[fx] / ms[k]
            summary.append(row)
            print(
                ch,
                w,
                fx,
                *[
                    round(row[k], 3)
                    for k in (
                        "fx_ms",
                        "fft_dense",
                        "fft_dense_vs_fx",
                        "project_3d_vs_fx",
                    )
                ],
            )
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("summary", summary), ("samples", samples), ("errors", errors)]:
        write(out, "tail_" + name + ".csv", rows)
    (out / "tail_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        len(samples),
        "samples, maximum same-target error",
        max(r["matching_l2"] for r in errors),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    score(a.data, a.out)
