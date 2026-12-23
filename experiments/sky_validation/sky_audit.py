"""Audit committed tables and independently recover sky measurements from exported FITS."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from astropy.coordinates import SkyCoord
from acquire import sha, acquire
from sky import HERE, ROOT, targets, separation
from wide import cen

RESULTS = HERE / "results"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_cases(rows, control=False):
    cases = {"EDA2": [191], "AAVS2": [16], "AAVS2-tail": range(32)}
    target = {
        (s, ch, h, k, r)
        for s, channels in cases.items()
        for ch in channels
        for h in ("XX", "YY", "mean")
        for k in (
            ("beam", "east10")
            if control
            else (("bounded21",) if s == "AAVS2-tail" else ("bounded21", "exact"))
        )
        for r in ([1.0] if control else (0.0, 0.9, 1.0, 1.1))
    }
    items = {}
    for row in rows:
        idx = (
            row["station"],
            int(row["ch"]),
            row["hand"],
            row["method"],
            float(row.get("scale", 1.0)),
        )
        d = float(row["offset"])
        if not 0 <= d <= 180 or int(row["within3"]) != int(d < 3) or idx in items:
            raise ValueError("incorrect or duplicate case")
        items[idx] = d
    if set(items) != target:
        raise ValueError("incomplete subtraction grid")
    return items


def audit(base, archive=None):
    sub = check_cases(read(base / "subtraction.csv"))
    ctrl = check_cases(read(base / "voltage_control.csv"), True)
    main = json.loads((base / "imaging.json").read_text())
    wide = json.loads((base / "wide.json").read_text())
    for manifest, prefix in ((main, ROOT), (wide, HERE)):
        for name, expected in manifest["sources"].items():
            if sha(prefix / name) != expected:
                raise ValueError("source differs: " + name)
        if archive:
            for name, expected in manifest["outputs"].items():
                if sha(archive / name) != expected:
                    raise ValueError("archive differs: " + name)
    if archive:
        acquire(archive, offline=True)
    worst = 0
    stations = ("EDA2", "AAVS2")
    for rad, file, methods in [
        (45, "metrics.csv", ["gaussian", "bounded6", "kb_ls", "bounded21"]),
        (
            55,
            "wide_metrics.csv",
            ["gaussian05", "gaussian", "paraxial", "bounded6", "kb_ls", "bounded21"],
        ),
    ]:
        items = read(base / file)
        expected = {
            (s, str(k), m, h)
            for s in stations
            for k in (64, 256)
            for m in methods
            for h in ("XX", "YY", "ReXY", "ImXY", "mean")
        }
        actual = {(r["station"], r["size"], r["method"], r["plane"]) for r in items}
        if expected != actual or len(actual) != len(items):
            raise ValueError("missing imaging metric")
        for r in items:
            val = float(r["matched"])
            if not (0 <= val < 1e-4 and 0 <= float(r["total"]) < np.inf):
                raise ValueError("imaging accuracy")
            worst = max(worst, val)
    orientation = read(base / "orientation.csv")
    if len(orientation) != 90:
        raise ValueError("missing survey control")
    for r in orientation:
        q = np.array([float(r[f"rot{k:03d}"]) for k in range(0, 360, 10)])
        if not (
            np.all(abs(q) <= 1)
            and q[0] == float(r["true"])
            and int(r["rank"]) == 1 + (q[1:] > q[0]).sum()
            and max(q[1:]) == float(r["best_other"])
        ):
            raise ValueError("invalid rotation ranking")
    files = read(base / "products.csv")
    if len(files) != 4 or {r["file"] for r in files} != {
        f"{s}-{rad}.fits" for s in stations for rad in [45, 55]
    }:
        raise ValueError("missing FITS")
    max_wcs = 0.0
    for f in files:
        path = base / f["file"]
        if sha(path) != f["sha256"]:
            raise ValueError("incorrect sky file")
        with fits.open(path, checksum=True) as hd:
            hd.verify("exception")
            if not all(
                a.verify_checksum() == 1 and a.verify_datasum() == 1 for a in hd
            ):
                raise ValueError("invalid checksum")
            hdr = hd[0].header
            s, rad = hdr["TELESCOP"], hdr["ZAMAX"]
            t = main["inputs"][s]["mid_unix"]
            obs = hd[0].data.astype(float)
            if len(hd) != int(f["layers"]) or np.isfinite(obs).sum() != int(f["n"]):
                raise ValueError("wrong field size")
            y, x = np.where(np.isfinite(obs))
            xy = np.column_stack((128 - x, y - 128)) / (256 * hdr["APSPACE"])
            coords = SkyCoord(
                hd["RA_ICRS"].data[y, x] * u.deg, hd["DEC_ICRS"].data[y, x] * u.deg
            )
            w = WCS(hdr, naxis=2)
            max_wcs = max(
                max_wcs, float(w.pixel_to_world(x, y).separation(coords).deg.max())
            )
            if max_wcs >= 0.02:
                raise ValueError("projection discrepancy")
            np.testing.assert_allclose(
                obs, (hd["XX"].data + hd["YY"].data) / 2, atol=2.0e-7
            )
            np.testing.assert_allclose(
                obs - hd["EXACT"].data, hd["RESID"].data, atol=2.0e-7
            )
            if rad != 55:
                continue
            sun, _ = targets(t)
            mask = (abs(coords.galactic.b.deg) >= 12) & (separation(xy, sun) >= 10)
            for power in [0.0, 0.9, 1.0, 1.1]:
                z = obs[y, x] - power * hd["SUNMODEL"].data[y, x].astype(float)
                best = xy[np.argmax(np.where(mask, z, -np.inf))]
                target = sub[s, 191 if s == "EDA2" else 16, "mean", "bounded21", power]
                np.testing.assert_allclose(separation(best, cen(t)), target, atol=1e-9)

    def hits(table, key, r):
        return sum(int(table["AAVS2-tail", k, "mean", key, r] < 3) for k in range(32))

    return dict(
        max_matched=worst,
        wcs_max_deg=max_wcs,
        primary_hits_before=int(sub["AAVS2", 16, "mean", "bounded21", 0.0] < 3),
        primary_after_deg=sub["AAVS2", 16, "mean", "bounded21", 1.0],
        tail_hits_before=hits(sub, "bounded21", 0.0),
        tail_hits_after=hits(sub, "bounded21", 1.0),
        voltage_control_hits=hits(ctrl, "beam", 1.0),
        offset_control_hits=hits(ctrl, "east10", 1.0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.results, args.archive), indent=2))
