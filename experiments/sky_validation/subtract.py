"""Exploratory single-source subtraction using only the ephemeris and long baselines."""

import argparse, json
from pathlib import Path
import numpy as np
from sky import HERE, exact_field, targets, C, save_csv, eda_input, aav_input
from eda import raw_covariance
from wide import transferred, CAP
from wide_study import search_station
from imaging import configure, padded
from acquire import sha


def solar_model(xyz, sun, cov):
    b = exact_field(xyz, sun[None])[0].conj()
    lengths = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    amp = []
    model = []
    for matrix in cov[:2]:
        active = matrix.diagonal().real > 0
        long = (lengths >= 5) & active[None, :] & active[:, None]
        if not long.any():
            raise ValueError("no usable long baselines")
        response = b * active
        unit = np.outer(response, response.conj())
        x = np.vdot(unit[long], matrix[long]).real / long.sum()
        amp.append(max(0.0, x))
        model.append(np.sqrt(amp[-1]) * response)
    return np.column_stack(model), np.array(amp)


def point(field, model):
    return abs(field @ model) ** 2 - abs(field) ** 2 @ abs(model) ** 2


def run(root, device):
    from bounded_cuda import CudaImager

    configure(device)
    rows = []
    amps = []

    def evaluate(name, ch, t, xyz, cov, image, lm, find, mode):
        model, alpha = solar_model(xyz, targets(t)[0], cov)
        if mode == "exact":
            psf = point(exact_field(xyz, lm), model)
        else:
            ap = padded(transferred(xyz, 55, budget=CAP), 256)
            job = CudaImager(ap, device)
            psf = job.image(model[None])[:, :2]
            if name != "AAVS2-tail":
                ref = point(ap.response(lm), model)
                np.testing.assert_allclose(psf, ref, rtol=1e-4, atol=1e-6 * ref.max())
        original = image[:, :2].astype(float)
        old = find(original, mode, ch)[-1]
        i = np.argmin(np.linalg.norm(lm - [old["l"], old["m"]], axis=1))
        amps.append(
            dict(
                station=name,
                ch=ch,
                method=mode,
                alpha_x=alpha[0],
                alpha_y=alpha[1],
                original_peak=old["fraction"],
                model_over_peak=psf[i].mean() / original[i].mean(),
            )
        )
        for scale in (0.0, 0.9, 1.0, 1.1):
            for r in find(original - scale * psf, mode, ch):
                rows.append(dict(r, scale=scale))
        return psf

    for name in ("EDA2", "AAVS2"):
        xyz, cov, t = (eda_input(root) if name == "EDA2" else aav_input(root))[:3]
        with np.load(root / (name + "-55-256.npz")) as ar:
            lm = ar["lm"]
            find = search_station(lm, t, name)
            maps = {
                mode: evaluate(
                    name,
                    191 if name == "EDA2" else 16,
                    t,
                    xyz,
                    cov,
                    ar[mode],
                    lm,
                    find,
                    mode,
                )
                for mode in ("bounded21", "exact")
            }
            np.savez(root / (name + "-solar-model.npz"), **maps)
    path = root.parent / "inputs/aavs2-tail.npz"
    if (
        sha(path)
        != json.loads((HERE.parent / "bounded_window/results/run.json").read_text())[
            "inputs"
        ]["AAVS2-tail"]["input_sha256"]
    ):
        raise ValueError("unexpected voltages")
    with np.load(path) as ar:
        enu, hz, v = ar["enu_m"], ar["freq_hz"], ar["voltage"]
    t = (
        json.loads((HERE.parent / "bounded_window/results/reference.json").read_text())[
            "start_unix"
        ]
        + (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    )
    find = search_station(lm, t, "AAVS2-tail")
    imgs = np.load(root / "tail-55.npy", mmap_mode="r")
    for ch, f in enumerate(hz):
        xyz = (enu - enu.mean(0)) * f / C
        cov = raw_covariance(v[:, ch])
        evaluate("AAVS2-tail", ch, t, xyz, cov, imgs[ch], lm, find, "bounded21")
    save_csv(root / "subtraction.csv", rows)
    save_csv(root / "solar_model.csv", amps)
    for station in ("EDA2", "AAVS2", "AAVS2-tail"):
        for scale in (0.0, 0.9, 1.0, 1.1):
            x = [
                r["offset"]
                for r in rows
                if r["station"] == station
                and r["method"] == "bounded21"
                and r["scale"] == scale
                and r["hand"] == "mean"
            ]
            print(
                station,
                scale,
                len(x),
                sum(j < 3 for j in x),
                np.percentile(x, [0, 50, 100]),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.device)
