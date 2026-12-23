"""Post-hoc Galactic centre exclusion and transfer to the adjacent AAVS2 window."""

import argparse, json
from pathlib import Path
import numpy as np
from acquire import sha
from sky import HERE, targets, separation, save_csv, directions
from survey import templates, positions, rotations, agreement
from imaging import kernels, configure, C


def controls(root, name, t):
    lm, _ = directions(64, 0.5, 45.0)
    sun, gc = targets(t)
    maps = templates(root, positions(np.vstack(rotations(lm)), t))
    coords = positions(lm, t)
    b = np.abs(coords.galactic.b.deg)
    clean = separation(lm, sun) >= 10
    distance = separation(lm, gc)
    tests = []
    for radius in [0, 10, 15, 20]:
        use = clean & (distance >= radius)
        for k in ("EDA159", "LW150"):
            tests.append((radius, k, use, maps[k].reshape(38, len(lm)).T[use]))

    def measure(image, ch, method):
        out = []
        for hand, x in zip(
            ("XX", "YY", "mean"), [image[:, 0], image[:, 1], image[:, :2].mean(1)]
        ):
            for radius, k, use, y in tests:
                c = agreement(lm[use], x[use].astype(float), y)
                on = use & (b < 5)
                off = use & (b >= 10) & (b < 20)
                out.append(
                    dict(
                        station=name,
                        ch=ch,
                        method=method,
                        plane=hand,
                        survey=k,
                        gc_mask=radius,
                        n=int(use.sum()),
                        true=c[0],
                        rank=1 + int((c[1:36] > c[0]).sum()),
                        best_other=c[1:36].max(),
                        east_west=c[36],
                        north_south=c[37],
                        on=int(on.sum()),
                        off=int(off.sum()),
                        contrast=(x[on].mean() - x[off].mean()) / x.max(),
                    )
                )
        return out

    return measure


def run(root, device):
    from bounded_cuda import CudaImager

    configure(device)
    rows = []
    peaks = []
    for name, meta in json.loads((root / "imaging.json").read_text())["inputs"].items():
        measure = controls(root, name, meta["mid_unix"])
        with np.load(root / f"{name}-64.npz") as ar:
            for m in ("bounded21", "bounded6", "gaussian", "kb_ls", "exact"):
                rows.extend(measure(ar[m], 16 if name == "AAVS2" else 191, m))
        with np.load(root / f"{name}-256.npz") as ar, np.load(
            root / f"{name}-templates.npz"
        ) as sky:
            lm = ar["lm"]
            cut = separation(lm, sky["sun"]) >= 10
            for m in (
                "bounded21",
                "bounded6",
                "gaussian",
                "kb_ls",
                "exact",
                "EDA159",
                "LW150",
            ):
                x = sky[m] if m in ("EDA159", "LW150") else ar[m][:, :2].mean(1)
                i = np.argmax(np.where(cut, x, -np.inf))
                peaks.append(
                    dict(
                        station=name,
                        method=m,
                        l=lm[i, 0],
                        m=lm[i, 1],
                        gal_l=(sky["gal_l"][i] + 180) % 360 - 180,
                        gal_b=sky["gal_b"][i],
                        offset_gc=separation(lm[i], sky["gc"]),
                        fraction=x[i] / x.max(),
                        offset_159=separation(lm[i], lm[sky["EDA159"].argmax()]),
                    )
                )
    save_csv(root / "peaks.csv", peaks)
    path = root.parent / "inputs/aavs2-tail.npz"
    manifest = json.loads((HERE.parent / "bounded_window/results/run.json").read_text())
    if sha(path) != manifest["inputs"]["AAVS2-tail"]["input_sha256"]:
        raise ValueError("tail input mismatch")
    with np.load(path) as ar:
        enu, v, hz = ar["enu_m"], ar["voltage"], ar["freq_hz"]
    t = json.loads((HERE.parent / "bounded_window/results/reference.json").read_text())[
        "start_unix"
    ]
    t += (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    measure = controls(root, "AAVS2-tail", t)
    images = []
    for ch, f in enumerate(hz):
        xyz = (enu - enu.mean(0)) * f / C
        x = CudaImager(kernels(xyz)["bounded21"], device).image(v[:, ch])
        rows.extend(measure(x, ch, "bounded21"))
        images.append(x)
    np.save(root / "tail-images.npy", images)
    save_csv(root / "exclusion.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.device)
