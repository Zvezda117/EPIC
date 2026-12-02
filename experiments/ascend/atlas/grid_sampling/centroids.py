"""Decompose the same TART XX dirty image into centroid, footprint and correction effects."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "src/ascend"))
from epic_aperture import C, epic_grid_response, epic_texture_dim

GRIDS = [(32, 1.0), (64, 0.5), (128, 0.25)]
STEPS = ("centroid", "footprint", "correction")


def image_xx(voltage, response):
    field = voltage @ response.T
    auto = np.abs(response) ** 2 @ np.mean(np.abs(voltage) ** 2, axis=0)
    return (np.mean(np.abs(field) ** 2, axis=0) - auto).reshape(32, 32)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(input_zip, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(input_zip) as z, np.load(BytesIO(z.read("input.npz"))) as data:
        voltage = data["voltage"].astype(np.complex128)
        enu, freq = data["enu_m"], data["freq_hz"].item()
    if (
        voltage.shape != (64, 1, 24, 2)
        or voltage[..., 1].any()
        or np.ptp(enu[:, 2]) != 0
    ):
        raise ValueError(
            "This diagnostic requires the archived single-hand planar TART observation"
        )
    voltage = voltage[:, 0, :, 0]
    xy = (enu[:, :2] - enu[:, :2].mean(axis=0)) * (freq / C)
    axis = np.fft.fftshift(np.fft.fftfreq(32, 1.0))
    east, north = np.meshgrid(axis, axis)
    directions = np.column_stack((east.ravel(), north.ravel()))
    radius = np.hypot(east, north)
    exact = image_xx(voltage, np.exp(2j * np.pi * (directions @ xy.T)))
    lower, upper = np.triu_indices(len(xy), 1)
    arrays = dict(axis=axis, ideal_xx=exact, xy_wavelength=xy)
    geometry, records = [], []
    panels = []
    for size, spacing in GRIDS:
        native = np.fft.fftshift(np.fft.fftfreq(size, spacing))
        ix = np.searchsorted(native, axis)
        if not np.array_equal(native[ix], axis):
            raise ValueError("Grid directions differ")
        indices, weights, response, correction = epic_grid_response(
            enu,
            freq,
            size,
            spacing,
            support=2,
            texture_dim=epic_texture_dim(freq),
            oversample=2,
        )
        cells, slots = np.nonzero(weights)
        ants, mass = indices[cells, slots], weights[cells, slots].astype(float)
        norm = np.bincount(ants, weights=mass, minlength=len(xy))
        cell_xy = np.column_stack((cells % size, cells // size))
        centroid = np.stack(
            [np.bincount(ants, weights=mass * coord) / norm for coord in cell_xy.T],
            axis=1,
        )
        centroid = (centroid - centroid.mean(axis=0)) * spacing
        delta = centroid - xy
        baseline_shift = np.linalg.norm(delta[lower] - delta[upper], axis=1)
        station_shift = np.linalg.norm(delta, axis=1)
        for i, ((dx, dy), shift) in enumerate(zip(delta, station_shift)):
            geometry.append(
                dict(
                    size=size,
                    spacing_lambda=spacing,
                    station_index=i,
                    east_shift_lambda=dx,
                    north_shift_lambda=dy,
                    norm_lambda=shift,
                )
            )
        centre_image = image_xx(voltage, np.exp(2j * np.pi * (directions @ centroid.T)))
        field = response.reshape(size, size, -1)[np.ix_(ix, ix)].reshape(32 * 32, -1)
        footprint = image_xx(voltage, field)
        gain = correction[np.ix_(ix, ix)]
        final = footprint * gain
        terms = (centre_image - exact, footprint - centre_image, final - footprint)
        total = final - exact
        for angle in (10, 25):
            circle = radius <= np.sin(np.deg2rad(angle))
            valid = circle & np.isfinite(gain) & (gain > 0)
            refnorm = np.linalg.norm(exact[valid])
            energy = np.sum(total[valid] ** 2)
            row = dict(
                size=size,
                spacing_lambda=spacing,
                radius_deg=angle,
                circle_pixels=int(circle.sum()),
                valid_pixels=int(valid.sum()),
                centered_station_rms_lambda=np.sqrt(np.mean(station_shift**2)),
                baseline_rms_lambda=np.sqrt(np.mean(baseline_shift**2)),
                baseline_max_lambda=baseline_shift.max(),
                total_rel_l2=np.linalg.norm(total[valid]) / refnorm,
            )
            for name, term in zip(STEPS, terms):
                row[name + "_rel_l2"] = np.linalg.norm(term[valid]) / refnorm
                row[name + "_projection_fraction"] = (
                    np.sum(term[valid] * total[valid]) / energy
                )
            records.append(row)
        arrays.update(
            {
                f"centroid_xy_{size}": centroid,
                f"centroid_xx_{size}": centre_image,
                f"footprint_xx_{size}": footprint,
                f"gain_{size}": gain,
                f"corrected_xx_{size}": final,
            }
        )
        panels.append((*terms, total))
    write_csv(output / "centroid_terms.csv", records)
    write_csv(output / "centroid_positions.csv", geometry)
    np.savez_compressed(output / "centroid_maps.npz", **arrays)
    fig, axes = plt.subplots(
        3, 4, figsize=(11.8, 8.0), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle("Which aperture terms change the TART XX image?", fontsize=18)
    half = (axis[1] - axis[0]) / 2
    extent = [axis.min() - half, axis.max() + half] * 2
    circle = radius <= np.sin(np.deg2rad(25))
    for row, (maps, (size, spacing)) in enumerate(zip(panels, GRIDS)):
        limit = max(float(np.max(np.abs(v[circle]))) for v in maps)
        for col, (v, ax) in enumerate(zip(maps, axes[row])):
            im = ax.imshow(
                np.where(circle, v, np.nan),
                origin="lower",
                extent=extent,
                interpolation="nearest",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            if row == 0:
                ax.set_title(
                    (
                        "Centroids − ideal",
                        "Footprints − centroids",
                        "Corrected − footprints",
                        "Corrected − ideal",
                    )[col],
                    fontsize=10,
                )
            if col == 0:
                ax.set_ylabel(f"{size}²  /  {spacing:g} λ\nNorth cosine")
            if row == 2:
                ax.set_xlabel("East cosine")
        fig.colorbar(im, ax=axes[row], shrink=0.74, label="Δ XX [digital power]")
    fig.savefig(output / "centroid_terms.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-zip", type=Path, default=HERE.parent / "restart/replay_arrays.zip"
    )
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    run(a.input_zip, a.out)
