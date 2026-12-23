"""Rescore three process runs, testing NPU and host decoding with identical inputs."""

import argparse
from pathlib import Path
import sys
import numpy as np
from astropy.utils import iers
from astropy.io import fits
from score import records, write, read, cardinal, rel, HERE, separation

sys.path.insert(0, str(HERE.parent / "lwa_sky"))
from skyfits import sky  # noqa: E402


def report(root, out):
    rows = []
    methods = ("full", "full512", "compact", "compact512", "device", "device512")
    for process in range(3):
        items = records(root / f"decode/run{process}/hybrid.csv")
        assert len(items) == 648
        rows.extend(dict(process=process, **r) for r in items)
    assert all(
        0 < float(r["ms"]) < np.inf
        and 0 <= float(r["vs_full"]) < 5e-5
        and 0 <= float(r["repeat_error"]) < 5e-5
        for r in rows
    )
    write(out, "decoder_samples.csv", rows)
    groups = []
    for r in rows:
        key = r["dataset"], int(r["n"]), int(r["order"])
        if key not in groups:
            groups.append(key)
    assert len(groups) == 12
    stats = []
    for name, n, order in groups:
        m = [
            r
            for r in rows
            if (r["dataset"], int(r["n"]), int(r["order"])) == (name, n, order)
        ]
        times = {}
        row = dict(dataset=name, n=n, order=order)
        for method in methods:
            by = []
            for run in range(3):
                q = [r for r in m if r["method"] == method and r["process"] == run]
                assert sorted(int(r["rep"]) for r in q) == list(range(9))
                by.append(float(np.median([float(r["ms"]) for r in q])))
            times[method] = np.array(by)
            row[method] = float(np.median(by))
        for suffix in ("", "512"):
            ratio = times["full" + suffix] / times["device" + suffix]
            row["worst_run" + suffix] = ratio.min()
            row["best_run" + suffix] = ratio.max()
        row["best_ratio"] = min(row["full"], row["full512"]) / min(
            row["device"], row["device512"]
        )
        row["worst_delta"] = max(float(r["vs_full"]) for r in m)
        stats.append(row)
        print(name, n, order, *[round(row[k], 3) for k in (*methods, "best_ratio")])
    write(out, "decoder.csv", stats)
    refs = read(root / "lwa/product/maps.npz")
    results = []
    tilt = {}
    for i, ch in enumerate((8, 24)):
        a = read(root / "kit/data" / f"lwa{ch}.npz")
        u, v = (a["uv"] * a["spacing"]).T
        x, y = cardinal(u, 128), cardinal(v, 128)
        for run in range(3):
            data = read(root / f"decode/run{run}/lwa{ch}.npz")
            for key in ("device", "device512"):
                z = (
                    np.column_stack(
                        [np.einsum("pi,pi->p", y @ p, x) for p in data[key]]
                    )
                    * a["inv"][:, None] ** 2
                )
                exact = refs["exact"][i]
                results.append(
                    dict(
                        channel=ch,
                        process=run,
                        method=key,
                        mean_l2=rel(z[:, :2].mean(1), exact[:, :2].mean(1)),
                        same_kernel_max=max(
                            rel(p, q) for p, q in zip(z.T, refs["tilt"][i].T)
                        ),
                        exact_max=max(rel(p, q) for p, q in zip(z.T, exact.T)),
                    )
                )
                if key == "device512" and run == 0:
                    tilt[f"1800_{ch}_tilt"] = z
    write(out, "north_device.csv", results)
    target = out / "LWA1-1800.fits"
    drift = dict(
        lm=refs["lm"],
        idx=refs["idx"],
        bounded21_1800=refs["horizontal"][:, :, :2].mean(2),
        exact_1800=refs["exact"][:, :, :2].mean(2),
    )
    info = sky(out, drift, tilt, 1800)
    with fits.open(target, mode="update", checksum=True) as handle:
        for hdu in handle:
            hdu.header.add_history(
                "TILT: 910C cyclic 11250 samples, device512 run0, CPU interpolation."
            )
            hdu.header.add_history("BOUNDED21 and EXACT: host complex128 controls.")
            hdu.add_checksum(when="910C sky verification")
    with fits.open(target, checksum=True) as handle:
        assert all(h.verify_checksum() == h.verify_datasum() == 1 for h in handle)
        y, col = np.divmod(refs["idx"], 256)
        z = handle["TILT"].data[y, 256 - col]
        np.testing.assert_allclose(
            z, np.mean([v[:, :2].mean(1) for v in tilt.values()], axis=0), rtol=1e-6
        )
        d = refs["lm"]
        j = z.argmax()
        k = np.argmax(np.where(separation(d, d[j]) >= 10, z, -np.inf))
        print(
            "NPU TILT peaks",
            np.min(separation(d[[j, k], None], refs["catalog"][None]), axis=0),
        )
        print("Northern frequencies", info["frequencies_hz"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with iers.conf.set_temp("auto_download", False):
        report(a.root, a.out)
