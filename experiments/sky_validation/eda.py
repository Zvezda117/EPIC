"""Recover independent covariances and holographic beam checks from the EDA2 archive."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from astropy.time import Time
from scipy.io import loadmat
from acquire import SOURCES, matches, sha

C = 299792458.0


def raw_covariance(v):
    mats = np.zeros((3, v.shape[1], v.shape[1]), dtype=complex)
    for start in range(0, len(v), 4096):
        x, y = v[start : start + 4096].astype(complex).transpose(2, 0, 1)
        for s, (a, b) in enumerate(((x, x), (y, y), (x, y))):
            mats[s] += a.T @ b.conj()
    return mats / len(v)


def steering(xyz, lm):
    n = np.sqrt(np.maximum(0, 1 - (lm * lm).sum(1)))
    return np.exp(2j * np.pi * (np.column_stack((lm, n)) @ xyz.T))


def beam_correlation(r, a, ref):
    return a @ (r @ ref.conj())


def rel(got, ref):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def recorded(root):
    fn = root / "eda2/data_ch_191/channel_cont_20191123_43184_0.hdf5"
    with h5py.File(fn) as h:
        ts = h["sample_timestamps/data"][:].ravel()
        np.testing.assert_allclose(
            ts - ts[0], np.arange(262144) * 1.08e-6, rtol=0, atol=np.spacing(ts[0])
        )
        raw = h["chan_/data"][:].reshape(262144, 256, 2)
    v = np.empty(raw.shape, "c8")
    v.real = raw["real"]
    v.imag = raw["imag"]
    return v, (ts[0] + ts[-1]) / 2


def prepare(root):
    for name, e in SOURCES.items():
        if name.startswith("eda2/") and not matches(root / name, e):
            raise ValueError(name)
    d = root / "eda2/data_ch_191"
    pd = root / "eda2/EDA2_parameters"
    par = loadmat(d / "params.mat", squeeze_me=True)
    hz = float(par["channel"]) * 400e6 / 512
    enu = np.loadtxt(pd / "antenna_locations_eda2.txt", usecols=(1, 2, 3))
    xyz = enu * (hz / C)
    cfg = np.array(
        [
            line.split("#")[0].split()
            for line in (pd / "instr_config_eda2.txt").read_text().splitlines()
            if line.split("#")[0].strip()
        ]
    )
    np.testing.assert_array_equal(cfg[:, 0].astype(int), np.arange(512))
    np.testing.assert_array_equal(cfg[:, 1].astype(int), np.arange(256).repeat(2))
    np.testing.assert_array_equal(cfg[:, 2], ["X", "Y"] * 256)
    assert (cfg[:, 3] == "0").all()
    valid = cfg[:, 4].reshape(256, 2) == "0"
    phases = []
    for hand in ("XX", "YY"):
        rows = (pd / f"chan_191_selfcal_pha_{hand}.txt").read_text().splitlines()
        assert len(set(rows)) == 1
        phases.append([float(x) for x in rows[0].split()[2:]])
    phase = np.deg2rad(np.array(phases).T)
    assert phase.shape == valid.shape
    v, utc = recorded(root)
    r = raw_covariance(v)
    az, el = np.deg2rad([par["source_azimuth"], par["source_elevation"]])
    lm = np.cos(el) * np.array([[np.sin(az), np.cos(az)]])
    ref = steering(xyz, lm)[0]
    result = dict(
        mid_unix=utc,
        mid_utc=Time(utc, format="unix").isot,
        frequency_hz=hz,
        frames=len(v),
        valid=valid.sum(0).tolist(),
        archive_lm=lm[0].tolist(),
        checks={},
    )
    for size in (50, 80):
        m = loadmat(d / f"beam_correlation_M_{size}.mat", squeeze_me=True)
        dirs = np.column_stack((m["L"].ravel(), m["M"].ravel()))
        use = (dirs**2).sum(1) <= 1
        arr = steering(xyz, dirs[use])
        errors = dict(steering=rel(ref, m["ref_coeff"]))
        published = []
        for j, h in enumerate("xy"):
            norm = abs(r[j]).max()
            rr = m["R" + h + h]
            published.append(rr * norm)
            errors["R" + h + h] = rel(r[j] / norm, rr)
            a = beam_correlation(r[j], arr, ref)
            b = m["A" + h].ravel()[use]
            errors["A" + h] = rel(a / abs(a).max(), b / abs(b).max())
        print(size, errors, flush=True)
        if not all(0 <= x < 1e-6 for x in errors.values()):
            raise ValueError("archive disagreement")
        result["checks"][str(size)] = dict(visible=int(use.sum()), errors=errors)
    np.savez(
        root / "eda.npz",
        enu=enu,
        valid=valid,
        phase=phase,
        raw_cov=r,
        external=np.array(published),
        hz=hz,
        utc=utc,
    )
    result["derived_sha256"] = sha(root / "eda.npz")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    out = prepare(args.root)
    (args.root / "recovery.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)
