"""External morphology controls for the two empirical skies."""

from pathlib import Path
import argparse, json
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from sky import frame, ring_residual, separation, rotate, targets, save_csv
from acquire import SOURCES, matches

MAPS = {
    "EDA159": "EDA2_159MHz_I_noPrior_HPXbin.fits",
    "LW150": "lambda_landecker_wielebinski_150MHz_hpx_r8.fits",
    "PRIOR159": "EDA2_159MHz_I_wPrior_HPXbin.fits",
}


def positions(lm, t):
    az = np.arctan2(lm[:, 0], lm[:, 1]) * u.rad
    alt = np.arccos(np.linalg.norm(lm, axis=1)) * u.rad
    return SkyCoord(az=az, alt=alt, frame=frame(t)).icrs


def templates(root, coords):
    from astropy_healpix import HEALPix

    maps = {}
    for name, file in MAPS.items():
        p = root / "maps" / file
        if not matches(p, SOURCES["maps/" + file]):
            raise ValueError(file)
        with fits.open(p) as hd:
            h = hd[1].header
            hp = HEALPix(nside=h["NSIDE"], order=h["ORDERING"].lower())
            values = hd[1].data.field(0).astype(float).ravel()
            v = coords.galactic if name == "LW150" else coords
            maps[name] = hp.interpolate_bilinear_lonlat(
                v.spherical.lon, v.spherical.lat, values
            )
            if not np.isfinite(maps[name]).all():
                raise ValueError(name)
    return maps


def agreement(lm, observed, templates):
    a = ring_residual(lm, observed)
    b = ring_residual(lm, templates)
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b, axis=0))


def rotations(lm):
    return [rotate(lm, k) for k in range(0, 360, 10)] + [lm * [-1, 1], lm * [1, -1]]


def score_rows(name, im, survey, method, mask, lm, sun, radius):
    use = separation(lm, sun) >= radius
    corr = agreement(lm[use], im[use], survey[use])
    return dict(
        station=name,
        method=method,
        survey=mask,
        mask_deg=radius,
        n=int(use.sum()),
        true=corr[0],
        rank=int(1 + (corr[1:36] > corr[0]).sum()),
        best_deg=int(10 * corr[:36].argmax()),
        best_other=corr[1:36].max(),
        ew=corr[36],
        ns=corr[37],
        **{f"rot{k*10:03d}": c for k, c in enumerate(corr[:36])},
    )


def run(root):
    meta = json.loads((root / "imaging.json").read_text())
    rows = []
    for name, item in meta["inputs"].items():
        t = item["mid_unix"]
        sun, gc = targets(t)
        with np.load(root / f"{name}-64.npz") as ar:
            lm = ar["lm"]
            coords = positions(np.vstack(rotations(lm)), t)
            maps = templates(root, coords)
            for source, x in maps.items():
                b = x.reshape(38, len(lm)).T
                for method in ("exact", "gaussian", "bounded6", "bounded21", "kb_ls"):
                    obs = ar[method][:, :2].astype(float).mean(1)
                    for radius in (10, 7, 15):
                        row = score_rows(name, obs, b, method, source, lm, sun, radius)
                        rows.append(row)
                        if method == "bounded21" and radius == 10:
                            print(
                                name,
                                source,
                                *[
                                    (k, round(float(row[k]), 4))
                                    for k in (
                                        "n",
                                        "true",
                                        "rank",
                                        "best_other",
                                        "ew",
                                        "ns",
                                    )
                                ],
                                flush=True,
                            )
        with np.load(root / f"{name}-256.npz") as ar:
            lm = ar["lm"]
            pos = positions(lm, t)
            gal = pos.galactic
            np.savez(
                root / (name + "-templates.npz"),
                sun=sun,
                gc=gc,
                gal_b=gal.b.deg,
                gal_l=gal.l.deg,
                ra=pos.ra.deg,
                dec=pos.dec.deg,
                **templates(root, pos),
            )
    save_csv(root / "orientation.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    run(a.root)
