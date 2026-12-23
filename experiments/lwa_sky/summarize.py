"""Read the archived science products and regenerate key quantities without a GPU."""

import csv, hashlib, json
from pathlib import Path
import numpy as np
from astropy.io import fits
from north import NAMES, separation

HERE = Path(__file__).resolve().parent
NORTH = HERE / "results"
SOUTH = HERE.parent / "sunbeam/results"


def table(root, name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


def summarize(north=NORTH, south=SOUTH):
    manifest = json.loads((north / "skyfits.json").read_text())
    for item in manifest["products"]:
        path = north / item["file"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"FITS checksum mismatch for {path}")
        with fits.open(path) as z:
            for h in z:
                if h.verify_checksum() != 1 or h.verify_datasum() != 1:
                    raise ValueError((path, h.name))
    result = {}
    paths = table(north, "drift.csv")
    for name in NAMES:
        rows = [r for r in paths if r["source"] == name and r["method"] == "bounded21"]

        def travel(prefix):
            xy = np.array([[float(r[prefix + c]) for c in "lm"] for r in rows])
            return float(separation(xy[-1], xy[0]))

        result[name] = dict(
            travel=travel(""),
            expected=travel("predicted_"),
            max_error=max(float(x["error"]) for x in rows),
        )
    measurements = table(north, "errors.csv") + table(north, "tilt.csv")
    for name in sorted({r["method"] for r in measurements}):
        z = [r for r in measurements if r["method"] == name]
        result[name] = {
            k: max(float(row[k]) for row in z)
            for k in ["xx", "yy", "real_xy", "imag_xy", "mean", "implementation_max"]
        }
    times = table(north, "timing.csv")
    result["median_ms"] = {
        n: {
            name: float(
                np.median(
                    [
                        float(row["ms"])
                        for row in times
                        if row["samples"] == n and row["method"] == name
                    ]
                )
            )
            for name in sorted({r["method"] for r in times})
        }
        for n in ["32", "3125"]
    }
    events = table(north, "lines.csv")
    result["spectral_lines"] = dict(
        count=len(events),
        max_separation=max(float(e["separation"]) for e in events),
        minimum_contrast_db=min(float(e["db_contrast"]) for e in events),
    )
    shots = table(south, "gpu.csv")
    result["quadrants"] = dict(
        matches=sum(int(r["peak_match"]) for r in shots),
        total=len(shots),
        max_relative=max(float(r["rel"]) for r in shots),
    )
    rows = [row for row in table(south, "forecast.csv") if float(row["fraction"]) > 0]
    modes = ["raw", "subtract", "null", "quadrant"]
    pairs = sorted({(int(x["ch"]), float(x["fraction"])) for x in rows})
    keyed = {(int(x["ch"]), float(x["fraction"]), x["method"]): x for x in rows}

    def matrix(col):
        return np.array([[float(keyed[c, f, m][col]) for m in modes] for c, f in pairs])

    actual, guess = matrix("actual"), matrix("forecast")
    err = abs(actual - guess)
    result["forecast"] = dict(
        cells=err.size,
        mae=err.mean(),
        active_mae=err[(actual > 0.01) & (actual < 0.99)].mean(),
        best_fixed=actual.mean(0).max(),
        selected=actual[np.arange(len(pairs)), guess.argmax(1)].mean(),
        upper=actual.max(1).mean(),
        by_method={
            m: dict(mae=x.mean(), max=x.max(), rate=y.mean())
            for m, x, y in zip(modes, err.T, actual.T)
        },
    )
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
