"""Compare the actual frozen-grid Ascend outputs to independent archived UVFITS projections."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = {
    "fx_3d": ("fx_3d", "exact_3d"),
    "fx_matched": ("fx_matched", "bilinear"),
    "moff_matched": ("moff", "bilinear"),
    "moff_science": ("moff", "exact_3d"),
}


def read_device(path):
    if path.suffix == ".zip":
        with ZipFile(path) as z:
            matching = [
                k for k in z.namelist() if k.endswith("device-aavs2-bilinear128.npz")
            ]
            if len(matching) != 1:
                raise ValueError("Expected one device NPZ in ZIP")
            data = z.read(matching[0])
            resource = io.BytesIO(data)
    else:
        data = path.read_bytes()
        resource = io.BytesIO(data)
    return np.load(resource, allow_pickle=False), hashlib.sha256(data).hexdigest()


def draw(out, m, delta, rows):
    labels = [
        "Public 3D",
        "NPU FX − 3D",
        "Public bilinear",
        "NPU MOFF − bilinear",
        "NPU matched FX − bilinear",
        "NPU MOFF − 3D",
    ]
    fields = [
        m["exact_3d"],
        delta["fx_3d"],
        m["bilinear"],
        delta["moff_matched"],
        delta["fx_matched"],
        delta["moff_science"],
    ]
    fig, axs = plt.subplots(4, 6, figsize=(15.1, 9.1), layout="constrained")
    valid = m["zenith25"]
    axis = m["axis"]
    ix = np.flatnonzero(abs(axis) <= 0.46)
    s = slice(ix[0], ix[-1] + 1)
    half = (axis[1] - axis[0]) / 2
    extent = [axis[ix[0]] - half, axis[ix[-1]] + half] * 2
    theta = np.linspace(0, 2 * np.pi, 181)
    for k, plane in enumerate(m["plane_names"]):
        ranges = [
            max(np.max(abs(fields[j][..., k][valid])) for j in ids)
            for ids in ((0, 2), (1, 3, 4), (5,))
        ]
        for j, field in enumerate(fields):
            lim = ranges[0 if j in (0, 2) else 2 if j == 5 else 1]
            a = axs[k, j]
            image = np.where(valid, field[..., k], np.nan)[s, s]
            a.imshow(
                image,
                origin="lower",
                extent=extent,
                vmin=-lim,
                vmax=lim,
                cmap="RdBu_r",
                interpolation="nearest",
            )
            a.plot(
                np.sin(np.deg2rad(10)) * np.cos(theta),
                np.sin(np.deg2rad(10)) * np.sin(theta),
                lw=0.55,
                ls=":",
                color="#777777",
            )
            a.set(xticks=[], yticks=[], xlabel=f"± {lim:.3g}")
            if j == 0:
                a.set_ylabel(plane, weight="bold")
            if k == 0:
                a.set_title(labels[j], fontsize=10, weight="bold")
    sci = next(
        r
        for r in rows
        if r["method"] == "moff_science"
        and r["plane"] == "XX"
        and r["zenith_deg"] == 25
    )
    fig.suptitle(
        f"AAVS2   |   Actual Ascend replay against archived UVFITS   •   XX, 25° MOFF vs 3D: {sci['relative_l2']:.3%}\n64-frame blocks · 4,100 spectra · 159.375 MHz · positive is red · matched numerical residuals share a scale per row",
        fontsize=14,
        weight="bold",
    )
    fig.savefig(out / "device_public.png", dpi=145)
    fig.savefig(
        out / "device_public.pdf",
        metadata={
            "Title": "AAVS2 actual NPU against independent public correlator",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "device", type=Path, help="returned device NPZ, or device_outputs.zip"
    )
    p.add_argument("h5", type=Path, help="aavs2/full_comparison.h5")
    p.add_argument("--maps", type=Path, default=HERE / "maps.npz")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dev, digest = read_device(args.device)
    rows = []
    delta = {}
    with dev as z, np.load(args.maps, allow_pickle=False) as m, h5py.File(args.h5) as h:
        if (
            z["aperture"] != "bilinear"
            or z["spacing_lambda"] != 0.25
            or not bool(z["remove_auto"])
            or not bool(z["compact_grid"])
        ):
            raise ValueError("Wrong device geometry")
        for key, v in [
            ("direction_cosine_axis", m["axis"]),
            ("valid_sky", m["valid_sky"]),
            ("products", m["plane_names"]),
            ("freq_hz", [m["rf_hz"]]),
        ]:
            np.testing.assert_array_equal(z[key], v)
        np.testing.assert_array_equal(m["enu_m"], h["axes/enu_m"][:])
        np.testing.assert_array_equal(
            m["active_feeds"], h["axes/feed_mask"][:] & h["axes/gain_valid"][:]
        )
        np.testing.assert_array_equal(m["rf_hz"], h["axes/physical_hz"][16])
        valid = m["valid_sky"]
        for method, (devkey, refkey) in PAIRS.items():
            src = z[devkey][0].astype(float)
            pub = m[refkey]
            err = src - pub
            delta[method] = np.where(valid[..., None], err, np.nan)
            for deg, mask in [(10, m["zenith10"]), (25, m["zenith25"]), (90, valid)]:
                for k, plane in enumerate(m["plane_names"]):
                    d = err[..., k][mask]
                    r = pub[..., k][mask]
                    rows.append(
                        dict(
                            method=method,
                            npu=devkey,
                            public_reference=refkey,
                            zenith_deg=deg,
                            plane=plane,
                            pixels=len(r),
                            relative_l2=np.linalg.norm(d) / np.linalg.norm(r),
                            max_abs_native=np.max(abs(d)),
                            reference_norm_native=np.linalg.norm(r),
                        )
                    )
        rc = h["reference/solar_R"][16]
        R = z["R_pre_mask_XX_YY_XY"][0].astype(np.complex128)
        dr = R - rc
        covariance = {
            name: float(np.linalg.norm(a) / np.linalg.norm(b))
            for name, a, b in zip(("XX", "YY", "XY"), dr, rc)
        }
        covariance["joint"] = float(np.linalg.norm(dr) / np.linalg.norm(rc))
        np.savez_compressed(
            out / "device_residuals.npz",
            axis=m["axis"],
            valid_sky=valid,
            zenith10=m["zenith10"],
            zenith25=m["zenith25"],
            plane_names=m["plane_names"],
            **delta,
        )
        draw(out, m, delta, rows)
    with (out / "device_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with args.maps.open("rb") as f:
        maps_sha = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "device_public.json").write_text(
        json.dumps(
            dict(
                device_npz_sha256=digest,
                public_maps_npz_sha256=maps_sha,
                pre_self_removal_complex_covariance_relative_l2=covariance,
                public_covariance="reference/solar_R[16]",
                science_XX25_pass=bool(
                    next(
                        r["relative_l2"]
                        for r in rows
                        if r["method"] == "moff_science"
                        and r["zenith_deg"] == 25
                        and r["plane"] == "XX"
                    )
                    <= 0.05
                ),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
