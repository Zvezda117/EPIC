"""Extend the FP64 archive to four baseline scales without altering the first run."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ascend_power"))
import oracle as ref  # noqa: E402

SCALES = (1.25, 2.5, 5, 10)
ANCHORS = ("first", "tail12", "eda23")
NAMES = ANCHORS + tuple(f"tail{i:02}" for i in range(32) if i != 12)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extend(root, name, meta):
    """Use the original moments. Check the same physical inputs at two scales."""
    path = root / "kit/data" / f"{name}.npz"
    if sha(path) != meta[name]["hash"]:
        raise ValueError(f"Input mismatch for {name}")
    with np.load(path) as a:
        x = a["xyz"]
        if name == "eda23":
            with np.load(root / "eda23.npz") as d:
                np.testing.assert_array_equal(d["xyz"], x)
                r = ref.after_sun(d)[0]["cov"]
                h = d["valid"].T
        else:
            v = a["v"].astype(complex)
            h = np.any(v != 0, 0)
            r = np.stack(
                [
                    z.T @ z.conj() / len(z) - np.outer(b, b.conj())
                    for z, b in zip(v.transpose(2, 0, 1), a["model"].T, strict=True)
                ]
            )
    for c in r:
        np.fill_diagonal(c, 0)
    original = root / "oracle" / f"{name}.npz"
    with np.load(original) as z:
        values = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(values["valid"], h)
    ap = ref.transferred(x, 55, budget=ref.CAP)
    lm, idx = ref.directions(256, ap.spacing, 55)
    f = ref.periodic(ap)
    matched, exact = ap.response(lm), ref.exact_field(x, lm)
    counts = h.sum(0)
    for s in SCALES:
        w = ref.highpass(x, s)
        maps = ref.spectral(ap, lm, idx, values["moments"], f, matched, 256, s)
        maps["gain"] = counts * (counts - 1) / (h * (w @ h)).sum(0)
        # Check both inherited scales on every 101st direction against a fresh covariance.
        check = s in (2.5, 5)
        sample = slice(None, None, 101) if check else slice(None)
        maps["goal"] = ref.project(matched[sample], r * w).T
        maps["exact"] = ref.project(exact[sample], r * w).T
        for method, a in maps.items():
            key = f"{method}_{s}"
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite image {name} {key}")
            if check:
                b = values[key][sample] if method in ("goal", "exact") else values[key]
                if np.linalg.norm(a - b) > 1e-10 * np.linalg.norm(b):
                    raise ValueError(f"Archive mismatch for {name} {key}")
            else:
                values[key] = a
    dest = root / "scale/oracle" / f"{name}.npz"
    with dest.with_suffix(".npz.part").open("wb") as stream:
        np.savez(stream, **values)
    dest.with_suffix(".npz.part").replace(dest)
    return dict(input=meta[name]["hash"], original=sha(original), result=sha(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--anchors", action="store_true", help="Only the three device checks"
    )
    args = parser.parse_args()
    root = args.root
    dest = root / "scale/oracle"
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "kit/data/inputs.json").read_text())
    if set(meta) != set(NAMES):
        raise ValueError("Expected both AAVS2 windows and the EDA2 snapshot")
    checks = {}
    for name in ANCHORS if args.anchors else NAMES:
        checks[name] = extend(root, name, meta)
        print(name, checks[name]["result"], flush=True)
    manifest = "anchors.json" if args.anchors else "checksums.json"
    (dest / manifest).write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
