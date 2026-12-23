"""Native and zero-padded GPU imaging from real voltages on two arrays."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from acquire import sha
from eda import raw_covariance, recorded, C
from sky import (
    aav_input,
    eda_input,
    solar_checks,
    directions,
    exact_field,
    project,
    save_csv,
    HERE,
    ROOT,
)
from field_imager import configure
from field_kernel import design
from bounded_window import design_window


def kernels(xyz):
    kb = design_window(xyz, "kb_ls")
    limit = kb.inverse(np.array([[np.sqrt(0.5), 0]]))[0] ** 2
    return {
        "gaussian": design(xyz),
        "bounded6": design_window(xyz),
        "bounded21": design_window(xyz, budget=limit),
        "kb_ls": kb,
    }


def padded(ap, size):
    if size < ap.size or (size - ap.size) % 2:
        raise ValueError("expected symmetric zero padding")
    return replace(ap, size=size, origins=ap.origins + (size - ap.size) // 2)


def data(root, name):
    if name == "EDA2":
        xyz, r, t, g = eda_input(root)
        raw, utc = recorded(root)
        assert utc == t
        v = np.empty_like(raw)
        np.multiply(raw, g, out=v)
        return xyz, r, t, v, float(np.load(root / "eda.npz")["hz"])
    if name == "AAVS2":
        return aav_input(root)
    raise ValueError(name)


def distances(got, ref):
    a = np.column_stack((got, got[:, :2].mean(1)))
    b = np.column_stack((ref, ref[:, :2].mean(1)))
    result = np.linalg.norm(a - b, axis=0) / np.linalg.norm(b, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("non-finite error")
    return result


def run(root, device):
    from bounded_cuda import CudaImager
    import torch, triton

    meta = configure(device)
    meta.update(
        torch=torch.__version__,
        triton=triton.__version__,
        sources={},
        inputs={},
        outputs={},
    )
    for p in (
        [HERE / (k + ".py") for k in ("imaging", "sky", "eda", "acquire")]
        + [
            ROOT / "src/python" / p
            for p in (
                "bounded_cuda.py",
                "bounded_window.py",
                "field_imager.py",
                "field_kernel.py",
            )
        ]
        + [HERE / "sources.json", HERE.parent / "ascend/field_study/models.py"]
    ):
        meta["sources"][str(p.relative_to(ROOT))] = sha(p)
    solar_checks(root)
    rows = []
    for name in ["EDA2", "AAVS2"]:
        xyz, r, t, v, hz = data(root, name)
        cov = raw_covariance(v)
        meta["inputs"][name] = dict(
            mid_unix=t,
            hz=hz,
            shape=v.shape,
            raw_to_reference=np.linalg.norm(cov - r, axis=(1, 2)).tolist(),
            relative_covariance=(
                np.linalg.norm(cov - r, axis=(1, 2)) / np.linalg.norm(r, axis=(1, 2))
            ).tolist(),
        )
        if max(meta["inputs"][name]["relative_covariance"]) > 1e-6:
            raise ValueError("raw to reference")
        aps = kernels(xyz)
        for size in (64, 256):
            lm, idx = directions(size, 0.5, 45.0)
            exact = project(exact_field(xyz, lm), r)
            images = dict(exact=exact, lm=lm, idx=idx)
            if size == 256:
                select = np.searchsorted(
                    idx, ((native["idx"] // 64) * 4) * 256 + (native["idx"] % 64) * 4
                )
                np.testing.assert_allclose(lm[select], native["lm"], rtol=0, atol=0)
            for method, a in aps.items():
                ap = padded(a, size)
                gpu = CudaImager(ap, device).image(v)
                matched = distances(gpu, project(ap.response(lm), cov))
                total = distances(gpu, exact)
                overlap = (
                    distances(gpu[select], native[method]) if size > 64 else [None] * 5
                )
                if max(matched) >= 1e-4 or (size > 64 and max(overlap) >= 1e-4):
                    raise ValueError((method, matched, overlap))
                for k, plane in enumerate(("XX", "YY", "ReXY", "ImXY", "mean")):
                    rows.append(
                        dict(
                            station=name,
                            size=size,
                            method=method,
                            plane=plane,
                            matched=matched[k],
                            total=total[k],
                            overlap=overlap[k],
                        )
                    )
                print(
                    name,
                    size,
                    method,
                    "max matched",
                    max(matched),
                    "mean image",
                    total[-1],
                    flush=True,
                )
                images[method] = gpu
            if size == 64:
                native = images
            dst = root / f"{name}-{size}.npz"
            np.savez(dst, **images)
            meta["outputs"][dst.name] = sha(dst)
        del v
    save_csv(root / "metrics.csv", rows)
    (root / "imaging.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.root, args.device)
