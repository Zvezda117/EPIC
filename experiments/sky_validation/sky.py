"""Topocentric sky, source searches, and external survey projections. All angles in degrees."""

from pathlib import Path
import sys
import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from scipy.optimize import minimize
from eda import C, steering

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src/python"), str(HERE.parent / "ascend/field_study")]
from field_kernel import directions, exact_field
from models import project, save_csv

iers.conf.auto_download = False
LOCATION = EarthLocation.from_geodetic(
    lon=116.670575 * u.deg, lat=-26.70312 * u.deg, height=0 * u.m
)


def frame(utc):
    return AltAz(
        obstime=Time(utc, format="unix"), location=LOCATION, pressure=0 * u.hPa
    )


def en(coord):
    return np.stack(
        (
            np.cos(coord.alt.rad) * np.sin(coord.az.rad),
            np.cos(coord.alt.rad) * np.cos(coord.az.rad),
        ),
        axis=-1,
    )


def targets(utc):
    f = frame(utc)
    sun = get_sun(f.obstime).transform_to(f)
    gc = SkyCoord(l=0 * u.deg, b=0 * u.deg, frame="galactic").transform_to(f)
    return en(sun), en(gc)


def vectors(xy):
    xy = np.asarray(xy, dtype=float)
    n2 = 1 - np.square(xy).sum(-1)
    if np.any(n2 < -1e-12) or not np.all(np.isfinite(xy)):
        raise ValueError("invalid direction")
    return np.concatenate([xy, np.sqrt(np.maximum(n2, 0))[..., None]], axis=-1)


def separation(xy, other):
    a, b = vectors(xy), vectors(other)
    return np.rad2deg(
        np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))
    )


def rotate(lm, angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    return lm @ np.array([[c, s], [-s, c]])


def ring_residual(lm, x):
    bins = (np.round(separation(lm, [0, 0]), 8) // 5).astype(int).clip(0, 8)
    out = x.copy()
    for b in np.unique(bins):
        mask = bins == b
        out[mask] -= np.mean(x[mask], axis=0)
    return out


def promote(cov, g):
    return np.array(
        [
            r * g[:, i, None] * g[None, :, j].conj()
            for r, (i, j) in zip(cov, [(0, 0), (1, 1), (0, 1)])
        ]
    )


def eda_input(root, sign=1):
    with np.load(root / "eda.npz") as ar:
        enu, hz, utc = ar["enu"], ar["hz"].item(), ar["utc"].item()
        xyz = (enu - enu.mean(0)) * hz / C
        gain = (
            np.exp(1j * (sign * ar["phase"] + 2 * np.pi * xyz[:, 2, None]))
            * ar["valid"]
        )
        r = promote(ar["raw_cov"], gain)
        r[:2] = promote(ar["external"], gain)
    return xyz, r, utc, gain


def peak(xyz, r, lm, sun):
    im = project(exact_field(xyz, lm), r[None])[:, 0]
    pos = lm[im.argmax()]

    def score(x):
        if np.dot(x, x) > 0.5 + 1e-12:
            return 1e9
        return -project(exact_field(xyz, x[None]), r[None])[0, 0] / im.max()

    res = minimize(
        score, pos, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12)
    )
    if not res.success:
        raise ValueError(res.message)
    return dict(
        grid_l=pos[0],
        grid_m=pos[1],
        grid_offset=separation(pos, sun),
        l=res.x[0],
        m=res.x[1],
        offset=separation(res.x, sun),
        power=-res.fun * im.max(),
        sun_fraction=score(sun) / res.fun,
    )


def aav_input(root):
    import json
    from acquire import sha

    folder = root.parent / "inputs"
    path = folder / "aavs2-all-32.npz"
    meta = json.loads((HERE.parent / "bounded_window/results/run.json").read_text())[
        "inputs"
    ]["AAVS2"]
    if (
        sha(path) != meta["input_sha256"]
        or sha(folder / "published.npy") != meta["reference_sha256"]
    ):
        raise ValueError("AAVS2 input fingerprint")
    with np.load(path) as ar:
        hz = ar["freq_hz"][16]
        enu = ar["enu_m"]
        v = np.ascontiguousarray(ar["voltage"][:, 16])
    ref = np.load(folder / "published.npy")[16]
    t = json.loads((HERE.parent / "bounded_window/results/reference.json").read_text())[
        "start_unix"
    ]
    return (enu - enu.mean(0)) * hz / C, ref, t + (len(v) * 32 - 1) * 0.54e-6, v, hz


def solar_checks(root):
    lm, _ = directions(64, 0.5, 45.0)
    rows = []
    for name, sign in [("EDA2", 1), ("EDA2", 0), ("EDA2", -1), ("AAVS2", 1)]:
        xyz, r, t = (eda_input(root, sign) if name == "EDA2" else aav_input(root))[:3]
        sun, gc = targets(t)
        for k, cov in zip(("XX", "YY", "mean"), (r[0], r[1], r[:2].mean(0))):
            item = dict(
                station=name,
                phase_sign=sign,
                hand=k,
                sun_l=sun[0],
                sun_m=sun[1],
                gc_l=gc[0],
                gc_m=gc[1],
                **peak(xyz, cov, lm, sun)
            )
            print(
                name,
                sign,
                k,
                "offset",
                round(item["offset"], 6),
                "power",
                round(item["power"], 2),
                "l,m",
                round(item["l"], 5),
                round(item["m"], 5),
                "sun",
                sun,
                "gc",
                gc,
                flush=True,
            )
            rows.append(item)
    save_csv(root / "solar.csv", rows)
