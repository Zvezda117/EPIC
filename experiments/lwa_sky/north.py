"""LH011 coordinate convention and source-independent peak extraction."""

from pathlib import Path
import sys
import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky_validation"))
from sky import en, vectors, separation, exact_field, directions, project, save_csv
from eda import C, raw_covariance
from wide import transferred, CAP
from imaging import padded
from decode_lwa import EPOCH, read

RADIUS = 70.0
SPACING = np.sqrt(0.125) / np.sin(np.deg2rad(RADIUS))
SITE = EarthLocation.from_geodetic(-107.628 * u.deg, 34.070 * u.deg, 2133.6 * u.m)
SOURCES = SkyCoord(["19h59m28.36s +40d44m02s", "23h23m24s +58d48m54s"], frame="icrs")
NAMES = ["Cyg A", "Cas A"]
TIMES = (120, 1800, 3540)
BANDS = (8, 24)


def targets(utc):
    f = AltAz(obstime=Time(utc, format="unix"), location=SITE, pressure=0 * u.hPa)
    return en(SOURCES.transform_to(f))


def mcs(lm):
    """Convert requested (true) pointing into station beam coordinates, Memo 194."""
    t, p, w = np.deg2rad([28.9, 127.6, 0.6])
    axis = np.array([np.cos(p) * np.sin(t), np.sin(p) * np.sin(t), np.cos(t)])
    return Rotation.from_rotvec(w * axis).apply(vectors(lm))[..., :2]


def ranked(lm, power, n=2, radius=10.0):
    p = np.array(power, float)
    peaks = []
    for _ in range(n):
        j = p.argmax()
        if not np.isfinite(p[j]):
            break
        peaks.append(j)
        p[separation(lm, lm[j]) < radius] = -np.inf
    return np.array(peaks)


def zenith(voltage, xyz):
    phase = np.exp(2j * np.pi * xyz[:, 2, None])
    return np.multiply(voltage.conj(), phase, dtype=np.complex64)


def coords(enu, hz):
    return (enu - enu.mean(0)) * hz / C


def angles(lm):
    return np.rad2deg(np.arctan2(*np.asarray(lm).T)) % 360, separation(lm, [0, 0])


def channels(path, sec, bands=BANDS, ix=None):
    meta, blocks = read(path, second=sec, indexed=ix)
    v = np.concatenate([b[list(bands)] for b in blocks], axis=1)
    return meta, v
