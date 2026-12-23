"""Recover and phase calibrate the 2023-02-05 EDA2 prototype visibilities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from astropy_healpix import HEALPix

from read_uv import NAME, NANTS, decode

C = 299792458.0
MAPS = {
    "159": "EDA2_159MHz_I_noPrior_HPXbin.fits",
    "150": "lambda_landecker_wielebinski_150MHz_hpx_r8.fits",
}


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def visibility(root):
    files = json.loads(Path(__file__).with_name("eda_sources.json").read_text())
    for name, meta in files.items():
        if sha(root / name) != meta["sha256"]:
            raise ValueError(name)
    names = np.loadtxt(
        root / "antenna_locations.txt", skiprows=7, usecols=(0,), dtype=str
    )
    enu = np.loadtxt(root / "antenna_locations.txt", usecols=(1, 2, 3))
    st, r, ok, i, j = decode(root / (NAME + ".uv"))
    raw = np.zeros((2, NANTS, NANTS), dtype="c16")
    flags = np.zeros(raw.shape, dtype=bool)
    for hand, label in enumerate(["XX", "YY"]):
        take = r["pol"] == -5 - hand
        rr = r[take]
        _, s, valid, _, _ = decode(root / f"{NAME}_{label}.uv")
        for key in ("base", "vis", "jd", "pol"):
            np.testing.assert_array_equal(rr[key], s[key])
        np.testing.assert_array_equal(ok[take], valid)
        a, b = i[take], j[take]
        np.testing.assert_array_equal([a, b], np.triu_indices(NANTS))
        # MIRIAD stores <conj(E_a) E_b> at baseline b-a. The EPIC
        # positive steering convention takes x=conj(E), hence R_ab=V_ab.
        raw[hand, a, b] = rr["vis"]
        raw[hand, b, a] = rr["vis"].conj()
        flags[hand, a, b] = flags[hand, b, a] = valid
    # UVW in ns. Check orientation and physical lengths for all baselines.
    delta = enu[j] - enu[i]
    uvw = r["uvw"] * C * 1e-9
    rotation = np.linalg.lstsq(delta, uvw, rcond=None)[0]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
    residual = np.max(np.linalg.norm(delta @ rotation - uvw, axis=1))
    if residual > 1e-4:
        raise ValueError("UVW geometry mismatch")
    t = Time(st["time"], format="jd", scale="utc")
    location = np.array(
        [np.rad2deg(st["longitu"]), np.rad2deg(st["latitud"]), st["height"]]
    )
    site = EarthLocation.from_geodetic(*location)
    frame = AltAz(location=site, obstime=t, pressure=0 * u.hPa)
    sun = get_sun(t).transform_to(frame)
    lmn = np.array(
        [
            np.cos(sun.alt.rad) * np.sin(sun.az.rad),
            np.cos(sun.alt.rad) * np.cos(sun.az.rad),
            np.sin(sun.alt.rad),
        ]
    )
    hz = st["sfreq"] * 1e9
    xyz = (enu - enu.mean(0)) * hz / C
    return (
        dict(
            raw=raw,
            good_baseline=flags,
            xyz=xyz,
            hz=hz,
            utc=t.unix,
            enu=enu,
            ant=names,
            sun=lmn[:2],
            site=location,
            jd=st["time"],
            inttime=st["inttime"],
            channel_step_hz=st["sdf"] * 1e9,
            uvw_error_m=residual,
        ),
        frame,
    )


def calibrate(data):
    raw, xyz = data["raw"], data["xyz"]
    lm = data["sun"]
    target = np.exp(-2j * np.pi * (xyz @ np.r_[lm, np.sqrt(1 - lm @ lm) - 1]))
    long = np.linalg.norm(xyz[:, None] - xyz, axis=-1) >= 5
    good = data["good_baseline"]
    auto = np.diagonal(raw, axis1=1, axis2=2).real
    flags = np.diagonal(good, axis1=1, axis2=2)
    ratio = auto / np.median(auto, axis=1)[:, None]
    valid = flags & (ratio >= 0.1) & (ratio <= 10.0) & (good.sum(axis=-1) > 1)
    mask = valid[:, :, None] & valid[:, None, :] & good
    if not np.array_equal(mask, valid[:, :, None] & valid[:, None, :]):
        raise ValueError("Unexpected isolated bad baseline")
    norm = valid / np.sqrt(np.where(valid, auto, 1.0))
    coherence = raw * norm[:, :, None] * norm[:, None, :]
    value, vec = np.linalg.eigh(coherence * long)
    mode = vec[:, :, -1]
    correction = target * np.exp(-1j * np.angle(mode))
    gain = correction * norm
    cov = raw * gain[:, :, None] * gain[:, None, :].conj()
    idx = np.flatnonzero(valid.all(axis=0))
    return dict(
        cov=cov,
        gain=gain,
        valid=valid,
        idx=idx,
        principal=value[:, -2:],
        mode=mode,
        auto=auto,
    )


def annuli(values, rings, keep):
    a = values[keep].copy()
    for k in np.unique(rings[keep]):
        mask = rings[keep] == k
        a[mask] -= a[mask].mean(axis=0)
    return a / np.linalg.norm(a, axis=0)


def compare(data, frame, maps):
    radius = np.deg2rad(55.0)
    axis = np.arange(-32, 32) * np.sin(radius) / (64 * np.sqrt(0.125))
    lm = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    lm = lm[np.sum(lm * lm, axis=1) <= np.sin(radius) ** 2]
    n = np.sqrt(1 - (lm**2).sum(1))
    field = np.exp(2j * np.pi * (np.column_stack((lm, n - 1)) @ data["xyz"].T))
    m = data["cov"].mean(0)
    np.fill_diagonal(m, 0.0)
    image = ((field @ m) * field.conj()).sum(1).real
    rings = np.floor(np.rad2deg(np.arccos(n)) / 5).astype(int)
    sun = data["sun"]
    keep = lm @ sun + n * np.sqrt(1 - sun @ sun) < np.cos(np.deg2rad(10))
    obs = annuli(image, rings, keep)
    theta = np.deg2rad(np.arange(0, 360, 10))
    az = np.arctan2(lm[:, 0], lm[:, 1])
    az_grid = np.vstack((az - theta[:, None], -az))
    sky = SkyCoord(
        az=az_grid.ravel() * u.rad,
        alt=np.tile(np.arcsin(n), len(az_grid)) * u.rad,
        frame=frame,
    ).icrs
    comparison = {}
    for tag, name in MAPS.items():
        with fits.open(maps / name) as hd:
            h = hd[1].header
            hp = HEALPix(nside=h["NSIDE"], order=h["ORDERING"].lower())
            v = hd[1].data.field(0).flatten().astype(float)
            pos = sky.galactic if tag == "150" else sky
            tpl = hp.interpolate_bilinear_lonlat(
                pos.spherical.lon, pos.spherical.lat, v
            ).reshape(len(az_grid), -1)
        r = obs @ annuli(tpl.T, rings, keep)
        comparison[tag] = dict(
            correct=r[0],
            mirror=r[-1],
            best_rotated=max(r[1:-1]),
            rank=int(1 + (r[1:-1] > r[0]).sum()),
            rotations=r[:-1].tolist(),
        )
    return dict(
        peaks=lm[image.argmax()].tolist(),
        sun=data["sun"].tolist(),
        comparison=comparison,
    )


def after_sun(data):
    """Subtract the least-squares real nonnegative source on baselines >=5 wavelengths."""
    xyz, lm = data["xyz"], data["sun"]
    long = np.linalg.norm(xyz[:, None] - xyz, axis=-1) >= 5
    target = np.exp(-2j * np.pi * (xyz @ np.r_[lm, np.sqrt(1 - lm @ lm) - 1]))
    p = target * data["valid"]
    r = p[:, :, None] * p[:, None, :].conj()
    cov = data["cov"]
    a = np.maximum(
        0,
        (cov[:, long] * r[:, long].conj()).sum(1).real / (abs(r[:, long]) ** 2).sum(1),
    )
    return dict(data, cov=cov - a[:, None, None] * r), a


def run(root, maps, out):
    out.mkdir(exist_ok=True, parents=True)
    data, frame = visibility(root)
    data.update(calibrate(data))
    np.savez(out / "eda23.npz", **data)
    summary = dict(
        utc=frame.obstime.isot,
        hz=data["hz"],
        uvw_max_m=data["uvw_error_m"],
        valid=data["valid"].sum(1).tolist(),
        bad=[np.flatnonzero(~v).tolist() for v in data["valid"]],
        top_eigenvalues=data["principal"].tolist(),
    )
    summary.update(compare(data, frame, maps))
    residual, strength = after_sun(data)
    summary["subtracted"] = compare(residual, frame, maps)
    summary["solar_coherence"] = strength.tolist()
    reverse = dict(data, raw=data["raw"].conj())
    reverse.update(calibrate(reverse))
    summary["reversed"] = compare(reverse, frame, maps)
    summary["reversed_subtracted"] = compare(after_sun(reverse)[0], frame, maps)
    summary["map_sha256"] = {k: sha(maps / v) for k, v in MAPS.items()}
    summary["template_sha256"] = sha(Path(__file__).with_name("eda_sources.json"))
    for h, valid in enumerate(data["valid"]):
        cov = data["cov"][h]
        np.testing.assert_allclose(cov, cov.T.conj(), rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            cov.diagonal(), valid.astype(float), rtol=0, atol=1e-14
        )
        if np.linalg.eigvalsh(cov[valid][:, valid]).min() < 0:
            raise ValueError(f"Indefinite visibility matrix, hand {h}")
    (out / "eda23.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with iers.conf.set_temp("auto_download", False):
        info = run(args.root, args.maps, args.out)
    print({k: v["correct"] for k, v in info["comparison"].items()})
