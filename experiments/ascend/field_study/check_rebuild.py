"""Compare all HDF5 datasets produced by the repaired public reconstruction."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from models import save_csv


def datasets(f):
    names = []
    f.visititems(
        lambda name, value: (
            names.append(name) if isinstance(value, h5py.Dataset) else None
        )
    )
    return names


def compare(old, new):
    with h5py.File(old) as a, h5py.File(new) as b:
        if datasets(a) != datasets(b):
            raise ValueError("dataset list changed")
        for name in datasets(a):
            x, y = a[name][()], b[name][()]
            if x.dtype != y.dtype or x.shape != y.shape:
                raise ValueError(f"schema mismatch {name}")
            if x.dtype.kind in "fc":
                np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
                good = np.isfinite(x)
                max_abs = float(abs(x[good] - y[good]).max(initial=0))
                tolerance = 2e-7 if name == "axes/sun_enu" else 1e-9
                np.testing.assert_allclose(
                    x, y, atol=tolerance, rtol=1e-10, equal_nan=True, err_msg=name
                )
            else:
                np.testing.assert_array_equal(x, y)
                max_abs = 0.0
            yield dict(path=name, values=x.size, dtype=str(x.dtype), max_abs=max_abs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("rebuilt", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    rows = list(compare(args.archive, args.rebuilt))
    save_csv(args.csv, rows)
    print(
        len(rows), "datasets,", sum(r["max_abs"] == 0 for r in rows), "identical values"
    )
