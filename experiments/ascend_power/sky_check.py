"""Re-image the BLINK observation and evaluate 910C maps against two HEALPix surveys."""

import argparse
import json

# ruff: noqa: E402
from pathlib import Path
import sys
import numpy as np
import matplotlib.font_manager as fm
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.utils import iers
from astropy_healpix import HEALPix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / "power_domain/eda23"),
    str(HERE.parent / "sky_validation"),
]
from eda23 import MAPS, annuli, visibility, run, sha
from plate_eda23 import sky_arrays, export_fits, figure, STEP
from sky import separation


def templates(maps, frame, lm, sun):
    n = np.sqrt(1 - (lm**2).sum(1))
    use = lm @ sun + n * np.sqrt(1 - sun @ sun) < np.cos(np.deg2rad(10))
    rings = np.floor(np.rad2deg(np.arccos(n)) / 5).astype(int)
    angles = np.arange(36) * 10.0
    az = np.arctan2(lm[:, 0], lm[:, 1]) - np.deg2rad(angles)[:, None]
    pos = SkyCoord(
        az=az * u.rad, alt=np.broadcast_to(np.arcsin(n), az.shape) * u.rad, frame=frame
    ).icrs
    output = {}
    for tag, file in MAPS.items():
        with fits.open(maps / file) as hd:
            h = hd[1].header
            if tag == "159":
                assert h["COORDSYS"] == "C"
            else:
                assert hd[0].header["SKYCOORD"] == "Galactic"
            hp = HEALPix(nside=h["NSIDE"], order=h["ORDERING"].lower())
            sky = (pos if tag == "159" else pos.galactic).spherical
            vals = hp.interpolate_bilinear_lonlat(
                sky.lon, sky.lat, hd[1].data.field(0).flatten().astype(float)
            )
            output[tag] = annuli(vals.T, rings, use)
    assert use.sum() == 1536
    return output, rings, use


def check(root, out):
    maps = root / "sky/maps"
    out.mkdir(exist_ok=True, parents=True)
    ref = json.loads((HERE.parent / "power_domain/eda23/eda23.json").read_text())
    for tag, file in MAPS.items():
        if sha(maps / file) != ref["map_sha256"][tag]:
            raise ValueError("wrong survey " + tag)
    product = root / "sky_products"
    product.mkdir(exist_ok=True)
    info = run(root / "eda", maps, product)
    with np.load(product / "eda23.npz") as d, np.load(root / "eda23.npz") as saved:
        for key in ("raw", "cov", "valid", "xyz", "sun"):
            np.testing.assert_allclose(saved[key], d[key], rtol=1e-12, atol=1e-14)
        hdr, planes, rows, gc, sun = sky_arrays(dict(d), maps)
    export_fits(product / "eda23.fits", hdr, planes, rows)
    figure(product, product, planes, rows, gc, sun)
    _, frame = visibility(root / "eda")
    y, col = np.nonzero(np.isfinite(planes["SUBTRACT"][:, ::-1]))
    # col already indexes the reversed array. Undo the reversal once.
    x = planes["SUBTRACT"].shape[1] - 1 - col
    lm = np.column_stack((128 - x, y - 128)) * STEP
    from field_kernel import directions

    expected, _ = directions(256, 1 / (256 * STEP), 55)
    np.testing.assert_allclose(lm, expected, rtol=0, atol=2e-15)
    native = (x % 4 == 0) & (y % 4 == 0)
    assert len(x) == 25741 and native.sum() == 1605
    tmp, rings, keep = templates(maps, frame, lm[native], sun)
    record = {
        "utc": info["utc"],
        "valid": info["valid"],
        "uvw_max_m": info["uvw_max_m"],
        "solar_coherence": info["solar_coherence"],
        "map_sha256": info["map_sha256"],
        "native_unmasked": int(keep.sum()),
        "reversed": {
            k: v["correct"] for k, v in info["reversed"]["comparison"].items()
        },
    }
    for mode in ("exact", "matrix", "fft"):
        pl = planes.copy()
        h = hdr.copy()
        if mode != "exact":
            h.add_history(
                "910C " + mode + " from XX/YY covariance factors, 5x5 EPIC kernel."
            )
            with np.load(root / mode / "eda23.npz") as a:
                xx, yy = a["uniform"].astype(float).T
                pre = a["before"].astype(float).mean(1)
                for key, z in dict(
                    SUBTRACT=(xx + yy) / 2,
                    OBSERVED=pre,
                    XX_SUB=xx,
                    YY_SUB=yy,
                    SUNMODEL=pre - (xx + yy) / 2,
                ).items():
                    pl[key] = np.full((256, 256), np.nan)
                    pl[key][y, x] = z
        vals = pl["SUBTRACT"][y, x]
        oracle = planes["SUBTRACT"][y, x]
        stats = dict(
            peak_deg=float(separation(lm[vals.argmax()], gc)),
            l2=float(np.linalg.norm(vals - oracle) / np.linalg.norm(oracle)),
        )
        curves = {"ANGLE": rows["ANGLE"]}
        for prefix, key in [("PRE", "OBSERVED"), ("R", "SUBTRACT")]:
            obs = annuli(pl[key][y, x][native], rings, keep)
            for tag, t in tmp.items():
                r = obs @ t
                curves[prefix + tag] = r
                stats[prefix + tag] = dict(
                    r=float(r[0]),
                    rank=1 + int(np.sum(r[1:] > r[0])),
                    runner_up=float(max(r[1:])),
                )
                if mode == "exact":
                    np.testing.assert_allclose(
                        r, rows[prefix + tag], atol=1e-10, rtol=0
                    )
        if mode != "exact":
            if stats["l2"] > 0.005 or any(stats["R" + k]["rank"] != 1 for k in MAPS):
                raise ArithmeticError(stats)
            folder = product / mode
            folder.mkdir(exist_ok=True)
            export_fits(folder / "eda23.fits", h, pl, curves)
            figure(folder, folder, pl, curves, gc, sun)
        record[mode] = stats
    print(json.dumps(record, indent=2))
    (out / "sky.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--font", type=Path)
    args = p.parse_args()
    if args.font:
        fm.fontManager.addfont(args.font)
    with iers.conf.set_temp("auto_download", False):
        check(args.root, args.out)
