"""Compare the two measured 128-square aperture placements on identical TART directions."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CASES = {"GCF": "device-n128-s025.npz", "Bilinear": "device-bilinear-n128-s025.npz"}
PLANES = ("XX", "YY", "ReXY", "ImXY")


def load(path, name):
    if path.is_dir():
        with np.load(path / name) as data:
            return dict(data)
    with ZipFile(path) as archive:
        matches = [k for k in archive.namelist() if Path(k).name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} in {path}")
        with np.load(BytesIO(archive.read(matches[0]))) as data:
            return dict(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "device_outputs.zip")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    products = {case: load(args.data, name) for case, name in CASES.items()}
    gcf, bilinear = products.values()
    axis = gcf["direction_cosine_axis"]
    np.testing.assert_array_equal(axis, bilinear["direction_cosine_axis"])
    np.testing.assert_array_equal(gcf["fx_3d"], bilinear["fx_3d"])
    east, north = np.meshgrid(axis, axis)
    radius = np.hypot(east, north)
    good = (
        gcf["valid_sky"]
        & bilinear["valid_sky"]
        & (gcf["power_correction"].squeeze() > 0)
    )
    rows = []
    for angle in (10, 25):
        keep = (radius <= np.sin(np.deg2rad(angle))) & good
        for case, product in products.items():
            for plane, name in enumerate(PLANES):
                image = product["moff"][0, :, :, plane][keep].astype(float)
                for key in ("fx_3d", "fx_matched"):
                    reference = product[key][0, :, :, plane][keep].astype(float)
                    norm = np.linalg.norm(reference)
                    diff = image - reference
                    rows.append(
                        dict(
                            radius_deg=angle,
                            pixels=int(keep.sum()),
                            aperture=case,
                            plane=name,
                            reference=key,
                            relative_l2=np.linalg.norm(diff) / norm if norm else None,
                            max_abs=np.abs(diff).max(),
                        )
                    )
    with (args.out / "moment_control.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    window = abs(axis) <= 0.44
    local = axis[window]
    mask = (good & (radius <= np.sin(np.deg2rad(25))))[np.ix_(window, window)]
    edges = [
        local[0] - (local[1] - local[0]) / 2,
        local[-1] + (local[1] - local[0]) / 2,
    ] * 2
    ideal = gcf["fx_3d"][0, :, :, 0].astype(float)
    imgs = [
        ideal,
        gcf["moff"][0, :, :, 0] - ideal,
        bilinear["moff"][0, :, :, 0] - ideal,
    ]
    imgs = [np.where(mask, im[np.ix_(window, window)], np.nan) for im in imgs]
    limits = [np.nanmax(abs(imgs[0])), max(np.nanmax(abs(im)) for im in imgs[1:])]
    fig, axs = plt.subplots(
        1, 3, figsize=(12, 4.2), layout="constrained", sharex=True, sharey=True
    )
    labels = ("Exact 3D FX", "GCF MOFF − exact FX", "Bilinear MOFF − exact FX")
    for i, (ax, im, title) in enumerate(zip(axs, imgs, labels)):
        limit = limits[int(i > 0)]
        img = ax.imshow(
            im,
            origin="lower",
            extent=edges,
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_title(title)
        ax.set_xlabel("East direction cosine")
        if i in (0, 2):
            fig.colorbar(img, ax=ax, shrink=0.7, label="XX [digital power]")
    axs[0].set_ylabel("North direction cosine")
    fig.suptitle(
        "TART 25° field on the same 128² grid (0.25 λ): residual panels share one scale"
    )
    fig.savefig(args.out / "moment_control.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
