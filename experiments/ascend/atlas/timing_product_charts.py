"""Picture and check every saved array in the numerical replays of the timing fixtures."""

import argparse
import csv
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from map_pages import page, peak, add

POLS = ("XX", "YY", "ReXY", "ImXY")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rows = []
    index = []
    npage = 0
    with PdfPages(a.arrays / "timing-images.pdf") as pdf:
        for path in sorted(a.arrays.glob("*.npz")):
            with np.load(path, allow_pickle=False) as z:

                def sheet(label, cols, grid):
                    nonlocal npage
                    img = page(
                        path.stem + "  |  " + label,
                        cols,
                        grid,
                        "64² full grid in direction cosine space. Residual panels use a separately labelled linear colour scale.",
                        tile=112,
                    )
                    add(pdf, img)
                    npage += 1
                    index.append([npage, path.stem, label])
                    if (
                        path.stem == "aavs2-full_permuted-epic-t64"
                        and label == "Images and models"
                    ):
                        img.save(a.out / "timing-images-example.png", optimize=True)

                methods = [
                    k.removesuffix("_minus_reference")
                    for k in z.files
                    if k.endswith("_minus_reference") and not k.startswith("R_")
                ]

                def pixel_rows(arrays, shared):
                    out = []
                    for p, name in enumerate(POLS):
                        vals = [z[k][..., p] for k in arrays]
                        scales = {
                            g: max(peak(v) for v, k in zip(vals, shared) if k == g)
                            for g in set(shared)
                        }
                        out.append(
                            (name, [(v, scales[g]) for v, g in zip(vals, shared)])
                        )
                    return out

                sh = ["sky", "sky", "dfx", "sky", "sky", "dmoff", "model"]
                main_moff = (
                    "asdsip_compact"
                    if "asdsip_compact" in methods
                    else "butterfly_cached"
                )
                keys = [
                    "ref_ideal",
                    "fx_3d",
                    "fx_3d_minus_reference",
                    "ref_matched",
                    main_moff,
                    main_moff + "_minus_reference",
                    "cpu_model_difference",
                ]
                sheet(
                    "Images and models",
                    [
                        "Ideal reference",
                        "3D FX",
                        "FX − ref",
                        "Matched reference",
                        "MOFF",
                        "MOFF − ref",
                        "Matched − ideal",
                    ],
                    pixel_rows(keys, sh),
                )
                sheet(
                    "All available device methods",
                    methods,
                    pixel_rows(methods, ["power"] * len(methods)),
                )
                sheet(
                    "All arithmetic residuals",
                    methods,
                    pixel_rows(
                        [k + "_minus_reference" for k in methods],
                        ["res"] * len(methods),
                    ),
                )
                covrows = []
                for hand, k in enumerate(("XX", "YY", "XY")):
                    d, r, e = [
                        z[n][hand] for n in ("R", "R_reference", "R_minus_reference")
                    ]
                    cp = []
                    for f in (np.real, np.imag):
                        bound = max(peak(f(d)), peak(f(r)))
                        cp.extend([(f(d), bound), (f(r), bound), (f(e), None)])
                    covrows.append((k, cp))
                sheet(
                    "Complex covariance",
                    [
                        "Measured real",
                        "Reference real",
                        "Real residual",
                        "Measured imag",
                        "Reference imag",
                        "Imag residual",
                    ],
                    covrows,
                )
                for k in methods:
                    for domain, mask in [
                        ("grid", np.ones((64, 64), bool)),
                        ("horizon", z["valid_sky"]),
                    ]:
                        ref = z["ref_ideal" if k == "fx_3d" else "ref_matched"][mask]
                        err = z[k + "_minus_reference"][mask]
                        np.testing.assert_array_equal(err, z[k][mask] - ref)
                        for ip, name in enumerate(POLS):
                            v = err[:, ip]
                            truth = ref[:, ip]
                            norm = np.linalg.norm(truth)
                            rows.append(
                                [
                                    path.stem,
                                    k,
                                    name,
                                    domain,
                                    len(v),
                                    peak(v),
                                    np.linalg.norm(v) / np.sqrt(len(v)),
                                    np.linalg.norm(v) / norm if norm else None,
                                ]
                            )
    for name, header, data in [
        (
            "timing_image_metrics",
            [
                "fixture",
                "method",
                "product",
                "domain",
                "values",
                "max_abs",
                "rms",
                "rel_l2",
            ],
            rows,
        ),
        ("timing_image_pages", ["page", "fixture", "figure"], index),
    ]:
        with (a.out / (name + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)
    print(npage, "pages,", len(rows), "metrics")


if __name__ == "__main__":
    main()
