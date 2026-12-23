"""CPU replay of LWA1 LH011/36 with exact phase and geometry-sized power sampling."""
# ruff: noqa: E402  -- legacy observation modules are loaded from the sibling tree.

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import astropy
import numpy as np
import scipy
from scipy import fft, sparse

from fetch import acquire
import lattice

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lwa_sky"))
import north as sky
from decode_lwa import index, read
from field_kernel import OFFSETS
from lag_power import self_terms, shifts
from power_resample import cardinal
from skyfits import sky as sky_fits
from tilt import tangent

SECOND = 1800
PLANES = ("xx", "yy", "real_xy", "imag_xy")


def four(x, y):
    """XX, YY, Re(XY*), Im(XY*) summed along time."""
    xy = (x * y.conj()).sum(0)
    return np.stack([(abs(z) ** 2).sum(0) for z in (x, y)] + [xy.real, xy.imag])


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def scores(image, ref):
    values = {k: relative(a, b) for k, a, b in zip(PLANES, image.T, ref.T)}
    values["mean"] = relative(image[:, :2].mean(1), ref[:, :2].mean(1))
    return values


def native(raw, xyz, lm):
    """Exact 3D steering from conjugated TBN voltages, no zenith phase shift."""
    v = raw.astype(np.complex128).conj()
    response = np.exp(2j * np.pi * (sky.vectors(lm) @ xyz.T))
    image = sky.project(response, sky.raw_covariance(v))
    # Re-evaluate a deterministic subset as time samples, bypassing covariance.
    ids = np.unique(
        np.r_[np.arange(0, len(lm), 433), sky.ranked(lm, image[:, :2].mean(1))]
    )
    x, y = v.transpose(2, 0, 1)
    u = response[ids].T
    sampled = (four(x @ u, y @ u) - four(x, y).sum(1, keepdims=True)).T / len(v)
    gap = max(scores(sampled, image[ids]).values())
    if not gap < 1e-10:
        raise ArithmeticError(f"Direct electric-field check failed: {gap}")
    return image, int(len(ids)), gap


def support(ap):
    """Per-axis max lag and smallest even 2,3,5-smooth grid covering ±lag."""
    lags = np.ptp(ap.origins, axis=0) + np.ptp(OFFSETS, axis=0)

    return lags.tolist(), tuple(
        next(lattice.smooth_even(2 * int(k) + 2, 2 * ap.size)) for k in lags
    )


def electric(v, ap, xy, width, height, plan=None):
    """Complex128 electric gridding, integration, 81-lag subtraction and readout."""
    if not isinstance(plan, lattice.Cyclic) and (
        width % 2 or height % 2 or min(width, height) < ap.size
    ):
        raise ValueError("Grid must hold the aperture and have even dimensions")
    n = v.shape[1]
    x, y = (ap.origins[:, None] + OFFSETS).reshape(-1, 2).T
    rows = plan.indices(x, y) if isinstance(plan, lattice.Cyclic) else y * width + x
    cols = np.repeat(np.arange(n), len(OFFSETS))
    kernel = sparse.csr_matrix(
        (ap.weights.ravel(), (rows, cols)), shape=(height * width, n)
    )
    power = np.zeros((4, height, width))
    for i in range(0, len(v), 64):
        block = v[i : i + 64]
        fields = (kernel @ block.transpose(1, 2, 0).reshape(n, -1)).T
        cells = np.ascontiguousarray(fields).reshape(2, len(block), height, width)
        field = fft.ifft2(cells, norm="forward") if plan is None else plan.fields(cells)
        power += four(*field)
    if plan is None:
        spectrum = fft.fft2(power, norm="forward")
    else:
        # The more expensive 128² sampling now occurs only once per integration.
        width = height = 2 * ap.size
        spectrum = plan.unfold(power, width)
    dx, dy = shifts().T
    diag = four(*v.transpose(2, 0, 1))
    spectrum[:, dy % height, dx % width] -= (self_terms(ap.weights) @ diag.T).T
    grids = fft.ifft2(spectrum, norm="forward").real / len(v)
    east, north = (xy * ap.spacing).T
    a, b = cardinal(east, width), cardinal(north, height)
    # Separable contraction, scaling only after leaving periodic coordinates.
    image = np.column_stack([np.einsum("pi,pi->p", b @ g, a) for g in grids])
    return image * ap.inverse(xy)[:, None] ** 2


def peaks(lm, image, catalog, method, channel):
    p = image[:, :2].mean(1)
    order = sky.ranked(lm, p, 2, radius=10)
    dist = sky.separation(lm[order, None, :], catalog[None, :, :])
    labels = sky.NAMES if dist.trace() <= dist[::-1].trace() else sky.NAMES[::-1]
    for rank, (name, i) in enumerate(zip(labels, order), 1):
        j = sky.NAMES.index(name)
        yield dict(
            channel=channel,
            method=method,
            rank=rank,
            name=name,
            l=lm[i, 0],
            m=lm[i, 1],
            power=p[i],
            expected_l=catalog[j, 0],
            expected_m=catalog[j, 1],
            separation_deg=dist[rank - 1, j],
        )


def compare(rows):
    """Compare scalar error scores to the original CUDA summaries."""
    reference = {}
    for name in ("errors.csv", "tilt.csv"):
        with (HERE.parent / "lwa_sky" / "results" / name).open() as stream:
            for record in csv.DictReader(stream):
                if int(record["second"]) == SECOND:
                    reference[int(record["channel"]), record["method"]] = record
    comparison = []
    for r in rows:
        if r["method"] not in ("horizontal", "flat", "tilt"):
            continue
        name = "bounded21" if r["method"] == "horizontal" else r["method"]
        previous = reference[r["channel"], name]
        for plane in (*PLANES, "mean"):
            cpu, cuda = r[plane], float(previous[plane])
            comparison.append(
                dict(
                    channel=r["channel"],
                    method=name,
                    plane=plane,
                    cpu_l2=cpu,
                    cuda_l2=cuda,
                    absolute_gap=abs(cpu - cuda),
                )
            )
    return comparison


def run(root, out, report):
    files = acquire(root)
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    path = root / "lwa_1800.tbn"
    ix = index(path)
    meta, blocks = read(path, second=SECOND, indexed=ix)
    raw = np.concatenate([b[list(sky.BANDS)] for b in blocks], axis=1)
    np.testing.assert_array_equal(meta["valid"].sum(0), [242, 241])
    if raw.shape != (2, 3125, 255, 2) or np.any(raw[:, :, ~meta["valid"]]):
        raise ValueError("Unexpected frame count or feed mask")
    lm, idx = sky.directions(256, sky.SPACING, sky.RADIUS)
    catalog = sky.targets(meta["utc"])
    info = dict(
        method="CPU complex128 after original complex64 TBN decoding",
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
        astropy=astropy.__version__,
        inputs=files,
        valid_pixels=len(lm),
        valid_feeds=meta["valid"].sum(0).tolist(),
        frames=meta["frames"],
        complete_packets=ix[1].size,
        edge_packets=len(ix[0]) - ix[1].size,
        tag=meta["tag"],
        utc_mid=datetime.fromtimestamp(meta["utc"], timezone.utc).isoformat(),
        channels={},
        cap=sky.CAP,
    )
    rows, positions, images = [], [], {}
    drift = dict(lm=lm, idx=idx)
    tilt = {}
    for ch, raw_v in zip(sky.BANDS, raw):
        hz = meta["hz"][ch]
        xyz = sky.coords(meta["enu"], hz)
        local, xy, radius = tangent(xyz, lm)
        ref, count, gap = native(raw_v, xyz, lm)
        print(
            f"Channel {ch} at {hz} Hz, direct versus covariance {gap:.3e}", flush=True
        )
        info["channels"][ch] = dict(
            hz=hz,
            direct_directions=count,
            direct_l2_max=gap,
            fit_radius_deg=radius,
            height_before_m=np.std(meta["enu"][:, 2]),
            height_after_m=np.std(local[:, 2]) * sky.C / hz,
        )
        images.setdefault("exact", []).append(ref)
        for method, layout, dirs, radius_deg in [
            ("horizontal", xyz, lm, sky.RADIUS),
            ("flat", local, xy, radius),
            ("tilt", local, xy, radius),
        ]:
            # The flat ablation changes only z(n-1) in the fit, not zenith phase.
            fitted = layout * [1, 1, 0] if method == "flat" else layout
            ap = sky.transferred(fitted, radius_deg, budget=sky.CAP)
            v = raw_v.astype(np.complex128).conj() * np.exp(
                2j * np.pi * layout[:, 2, None]
            )
            model = sky.project(ap.response(dirs), sky.raw_covariance(v))
            lags, adaptive = support(ap)
            options = [(method, (128, 128))]
            if method == "tilt":
                lattice_plan = lattice.design(ap)
                line = lattice.cyclic(lattice_plan.u, lattice_plan.v)
                options += [
                    ("adaptive", adaptive),
                    ("ordinary", (lattice_plan.side,) * 2),
                    ("shear", (lattice_plan.side,) * 2),
                    ("cyclic", (line.length, 1)),
                    ("alias64", (64, 64)),
                ]
                plan = lattice_plan
                p = plan.side
                plain = (plan.v % p) * p + plan.u % p
                info["channels"][ch].update(
                    occupied_lags=len(plan.u),
                    square_side=p,
                    ordinary_distinct=len(np.unique(plain)),
                    sheared_distinct=len(np.unique(plan.residues)),
                    cyclic_distinct=len(np.unique(line.residues)),
                )
            for key, (width, height) in options:
                plan = (
                    lattice_plan
                    if key == "shear"
                    else line
                    if key == "cyclic"
                    else None
                )
                img = electric(v, ap, dirs, width, height, plan)
                delta = max(scores(img, model).values())
                valid = plan is not None or (
                    width > 2 * lags[0] and height > 2 * lags[1]
                )
                if valid and not delta < 1e-10:
                    raise ArithmeticError(f"Lag-domain check failed: {key}, {delta}")
                row = dict(
                    channel=ch,
                    method=key,
                    lag_x=lags[0],
                    lag_y=lags[1],
                    width=width,
                    height=height,
                    shear=plan.shear if key == "shear" else 0,
                    multiplier=plan.multiplier if key == "cyclic" else 0,
                    alias_free=valid,
                    **scores(img, ref),
                    same_kernel_max=delta,
                )
                rows.append(row)
                images.setdefault(key, []).append(img)
                if key == "tilt":
                    tilt[f"{SECOND}_{ch}_tilt"] = img
                print(ch, key, row["mean"], delta, flush=True)
    maps = {k: np.stack(v) for k, v in images.items()}
    for key, pair in maps.items():
        for ch, img in zip((*sky.BANDS, "mean"), [*pair, pair.mean(0)]):
            positions.extend(peaks(lm, img, catalog, key, ch))
    drift["bounded21_1800"] = maps["horizontal"][:, :, :2].mean(2)
    drift["exact_1800"] = maps["exact"][:, :, :2].mean(2)
    info["fits"] = sky_fits(out, drift, tilt, SECOND)
    np.savez_compressed(
        out / "maps.npz",
        lm=lm,
        idx=idx,
        channels=sky.BANDS,
        catalog=catalog,
        lag_x=lattice_plan.u,
        lag_y=lattice_plan.v,
        residues=lattice_plan.residues,
        side=lattice_plan.side,
        **maps,
    )
    sky.save_csv(report / "errors.csv", rows)
    sky.save_csv(report / "comparison.csv", compare(rows))
    sky.save_csv(report / "peaks.csv", positions)
    (report / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    run(args.data, args.out, args.report)
