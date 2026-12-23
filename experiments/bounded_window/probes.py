"""Independent rings, budget sweep and weight-precision controls at central RF."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from study import (
    C,
    FILES,
    METHODS,
    aperture,
    covariance,
    directions,
    errors,
    exact_field,
    project,
    save_csv,
)
from bounded_window import design_window, pair_metrics


def ring(deg):
    az = np.deg2rad(np.arange(360) + 0.5)
    return np.sin(np.deg2rad(deg)) * np.column_stack((np.sin(az), np.cos(az)))


def quantized(weights):
    return weights.real.astype("f2").astype(float) + 1j * weights.imag.astype(
        "f2"
    ).astype(float)


def plans(xyz):
    for key in METHODS:
        yield key, None, aperture(xyz, key)
    for cap in (
        3.0,
        4.0,
        np.exp(1.75),
        6.0,
        8.0,
        12.0,
        16.0,
        21.708085870542746,
        24.0,
        48.0,
    ):
        for edge in (False, True):
            yield ("edge" if edge else "square"), cap, design_window(
                xyz, budget=cap, edge=edge
            )


def run(folder, out):
    points = []
    quality = []
    lm, _ = directions(64, 0.5, 45.0)
    rings = {r: ring(r) for r in (10, 25, 35, 40, 42, 44, 45)}
    for station, tag in FILES.items():
        if station == "AAVS2-tail":
            continue
        with np.load(folder / (tag + ".npz")) as z:
            ch = len(z["freq_hz"]) // 2
            v, enu, f = z["voltage"][:, ch], z["enu_m"], z["freq_hz"][ch]
        masks = np.any(v != 0, axis=0).T
        xyz = (enu - enu.mean(0)) * (f / C)
        cov = covariance(v)
        ideal = project(exact_field(xyz, lm), cov)
        exact = {r: exact_field(xyz, p) for r, p in rings.items()}
        for method, cap, ap in plans(xyz):
            if cap is not None and station not in ("Ghana-Aug", "AAVS2"):
                continue
            model = project(ap.response(lm), cov)
            rounded = replace(ap, weights=quantized(ap.weights))
            low = project(rounded.response(lm), cov)
            key = dict(dataset=station, method=method, budget=cap)
            # Axis intercepts included for correction evaluation only.
            boundary = np.vstack((ring(45), np.sqrt(0.5) * np.eye(2)))
            quality.append(
                dict(
                    **key,
                    correction=max(ap.inverse(boundary) ** 2),
                    model=max(errors(model, ideal)),
                    rounded=max(errors(low, ideal)),
                    perturbation=max(errors(low, model))
                )
            )
            for deg, p in rings.items():
                z = ap.response(p) * exact[deg].conj()
                for hand, a, b in (("XX", 0, 0), ("YY", 1, 1), ("XY", 0, 1)):
                    if not masks[b].any():
                        continue
                    gain, err, noise = pair_metrics(z, masks[a], masks[b])
                    points.append(
                        dict(
                            **key,
                            deg=deg,
                            hand=hand,
                            point=max(abs(gain - 1)),
                            operator=max(err),
                            noise_min=min(noise),
                            noise_max=max(noise)
                        )
                    )
        print(station, flush=True)
    save_csv(out / "rings.csv", points)
    save_csv(out / "precision.csv", quality)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.inputs, a.out)
