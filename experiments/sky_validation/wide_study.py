"""55 degree observation test. The mask makes no reference to the target position."""

import argparse
import json
from pathlib import Path
import numpy as np
from acquire import sha
from eda import raw_covariance
from sky import HERE, C, targets, save_csv, project, separation, exact_field, directions
from wide import cen, off_plane, transferred, choices, CAP
from survey import positions, templates
from imaging import configure, data, distances, padded


def search_station(lm, t, name):
    sun, _ = targets(t)
    b = positions(lm, t).galactic.b.deg
    use = off_plane(lm, b, sun)
    central = cen(t)

    def search(image, method, ch):
        rows = []
        if image.ndim == 1:
            planes = [("map", image)]
        else:
            x, y = image[:, :2].astype(float).T
            planes = [("XX", x), ("YY", y), ("mean", (x + y) / 2)]
        for hand, v in planes:
            i = np.argmax(np.where(use, v, -np.inf))
            delta = separation(lm[i], central)
            rows.append(
                dict(
                    station=name,
                    method=method,
                    ch=ch,
                    hand=hand,
                    eligible=int(use.sum()),
                    l=lm[i, 0],
                    m=lm[i, 1],
                    b=b[i],
                    fraction=v[i] / v.max(),
                    zenith=separation(central, [0, 0]),
                    offset=delta,
                    within3=int(delta < 3),
                )
            )
        return rows

    return search


def run(root, device):
    from bounded_cuda import CudaImager

    info = configure(device)
    info.update(
        sources={
            p.name: sha(p)
            for p in HERE.glob("*.py")
            if p.stem in ("wide_study", "wide", "survey", "imaging", "eda", "sky")
        },
        outputs={},
        budget=CAP,
    )
    rows = []
    peaks = []
    for name in ("AAVS2", "EDA2"):
        xyz, r, t, v, hz = data(root, name)
        cov = raw_covariance(v)
        aps = choices(xyz)
        spacing = aps["bounded21"].spacing
        info["spacing"] = spacing
        for size in [64, 256]:
            common, idx = directions(size, spacing, 55.0)
            ideal = project(exact_field(xyz, common), r)
            image = dict(lm=common, idx=idx, exact=ideal)
            for method, base in aps.items():
                ap = padded(base, size)
                lm, own = directions(size, ap.spacing, 55.0)
                got = CudaImager(ap, device).image(v)
                same = ap.spacing == spacing
                model = project(ap.response(lm), cov)
                matched = distances(got, model)
                total = distances(
                    got, ideal if same else project(exact_field(xyz, lm), r)
                )
                fair = distances(project(ap.response(common), r), ideal)
                if max(matched) >= 1.0e-4:
                    raise ValueError((name, method, matched))
                if same:
                    np.testing.assert_array_equal(idx, own)
                    image[method] = got
                    if size == 256:
                        native_idx = native["idx"]
                        sample = (native_idx // 64 * 4) * 256 + (native_idx % 64) * 4
                        pick = np.searchsorted(idx, sample)
                        np.testing.assert_allclose(
                            lm[pick], native["lm"], atol=0, rtol=0
                        )
                        if max(distances(got[pick], native[method])) >= 1.0e-4:
                            raise ValueError("overlap")
                for k, plane in enumerate(["XX", "YY", "ReXY", "ImXY", "mean"]):
                    rows.append(
                        dict(
                            station=name,
                            size=size,
                            method=method,
                            spacing=ap.spacing,
                            n=len(lm),
                            plane=plane,
                            matched=matched[k],
                            total=total[k],
                            common_model=fair[k],
                        )
                    )
                print(name, size, method, max(matched), total[-1], fair[-1], flush=True)
            if size == 64:
                native = image
            else:
                sk = templates(root, positions(common, t))
                search = search_station(common, t, name)
                for key in (
                    "exact",
                    "bounded21",
                    "bounded6",
                    "gaussian",
                    "kb_ls",
                    "paraxial",
                ):
                    peaks += search(image[key], key, 16 if name == "AAVS2" else 191)
                for key in ("EDA159", "LW150"):
                    peaks += search(sk[key], key, -1)
                image.update(
                    sk,
                    cen=cen(t),
                    sun=targets(t)[0],
                    gc=targets(t)[1],
                    gal_b=positions(common, t).galactic.b.deg,
                )
                print(
                    name,
                    [
                        r
                        for r in peaks
                        if r["station"] == name
                        and r["hand"] == "mean"
                        and r["method"] == "bounded21"
                    ],
                    flush=True,
                )
            dst = root / f"{name}-55-{size}.npz"
            np.savez(dst, **image)
            info["outputs"][dst.name] = sha(dst)
        del v
    save_csv(root / "wide_metrics.csv", rows)
    path = root.parent / "inputs/aavs2-tail.npz"
    if (
        sha(path)
        != json.loads((HERE.parent / "bounded_window/results/run.json").read_text())[
            "inputs"
        ]["AAVS2-tail"]["input_sha256"]
    ):
        raise ValueError("tail input")
    with np.load(path) as a:
        enu, hz, v = a["enu_m"], a["freq_hz"], a["voltage"]
    t = (
        json.loads((HERE.parent / "bounded_window/results/reference.json").read_text())[
            "start_unix"
        ]
        + (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    )
    search = search_station(common, t, "AAVS2-tail")
    tail = []
    for ch, f in enumerate(hz):
        ap = transferred((enu - enu.mean(0)) * f / C, 55, budget=CAP)
        got = CudaImager(padded(ap, 256), device).image(v[:, ch])
        peaks += search(got, "bounded21", ch)
        tail.append(got)
    np.save(root / "tail-55.npy", tail)
    info["outputs"]["tail-55.npy"] = sha(root / "tail-55.npy")
    save_csv(root / "cen.csv", peaks)
    (root / "wide.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.device)
