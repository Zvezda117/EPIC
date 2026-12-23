"""CuFFT mixed-precision accuracy on calibrated AAVS2. No timing claims."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from study import (
    C,
    FILES,
    PLANES,
    ROOT,
    aperture,
    configure,
    covariance,
    directions,
    errors,
    exact_field,
    project,
    save_csv,
    sha,
    summarize,
)
from bounded_cuda import CudaImager
from bounded_window import design_window


class MixedImager(CudaImager):
    """Only the FFT boundary changes. Integration and self removal stay FP32."""

    def __init__(self, ap, device, kind):
        if kind not in ("grid16", "fft16"):
            raise ValueError("unknown precision")
        self.kind = kind
        super().__init__(ap, device)

    def _transform(self, grid):
        rounded = grid.to(torch.complex32)
        data = rounded.to(torch.complex64) if self.kind == "grid16" else rounded
        field = torch.fft.ifft2(data, norm="forward")
        if field.dtype != data.dtype:
            raise RuntimeError("unexpected complex FFT result dtype")
        return field.to(torch.complex64)


def candidates(xyz):
    kb = design_window(xyz, "kb_ls")
    cap = kb.inverse(np.array([[np.sqrt(0.5), 0.0]]))[0] ** 2
    return {
        "gaussian": aperture(xyz, "gaussian"),
        "kb6_ls": design_window(xyz, "kb6_ls"),
        "kb_ls": kb,
        "square6": design_window(xyz),
        "square10": design_window(xyz, budget=10),
        "square14": design_window(xyz, budget=14),
        "squareKB": design_window(xyz, budget=cap),
    }


def run(inputs, out, device):
    out.mkdir(parents=True, exist_ok=True)
    info = configure(device)
    info.update(torch=torch.__version__, sources={}, inputs={})
    here = Path(__file__).resolve()
    for path in (
        here,
        here.with_name("study.py"),
        ROOT / "src/python/bounded_cuda.py",
        ROOT / "src/python/bounded_window.py",
        ROOT / "src/python/field_kernel.py",
        ROOT / "experiments/ascend/field_study/models.py",
    ):
        info["sources"][str(path.relative_to(ROOT))] = sha(path)
    lm = directions(64, 0.5, 45.0)[0]
    rows = []
    for station in ("AAVS2", "AAVS2-tail"):
        path = inputs / (FILES[station] + ".npz")
        info["inputs"][station] = sha(path)
        with np.load(path) as z:
            enu, hz, v = z["enu_m"], z["freq_hz"], z["voltage"]
        pub = None
        if station == "AAVS2":
            info["inputs"]["published"] = sha(inputs / "published.npy")
            pub = np.load(inputs / "published.npy", mmap_mode="r")
        for ch, f in enumerate(hz):
            xyz = (enu - enu.mean(0)) * (f / C)
            x = np.ascontiguousarray(v[:, ch])
            cov = covariance(x)
            ideal = project(exact_field(xyz, lm), pub[ch] if pub is not None else cov)
            for name, ap in candidates(xyz).items():
                ref = project(ap.response(lm), cov)
                for kind in ("fp32", "grid16", "fft16"):
                    job = (
                        CudaImager(ap, device)
                        if kind == "fp32"
                        else MixedImager(ap, device, kind)
                    )
                    got = job.image(x)
                    gap, total = errors(got, ref), errors(got, ideal)
                    if kind == "fp32" and max(gap) >= 1e-4:
                        raise ValueError("FP32 control mismatch")
                    for k, plane in enumerate(PLANES):
                        rows.append(
                            dict(
                                dataset=station,
                                ch=ch,
                                method=name + "_" + kind,
                                plane=plane,
                                matched=gap[k],
                                total=total[k],
                            )
                        )
            if ch % 8 == 0:
                print(station, ch, flush=True)
    save_csv(out / "mixed.csv", rows)
    save_csv(out / "mixed_summary.csv", summarize(rows))
    (out / "mixed.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.inputs, a.out, a.device)
