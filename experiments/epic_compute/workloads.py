"""Common inputs, response construction and workloads for independent scoring."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/python"))
sys.path.insert(0, str(ROOT / "experiments/epic_widefield"))
from field_kernel import C, design, directions, exact_field


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cases():
    for name, t in [("tart", 1024), ("aavs2", 4100)]:
        for length in (64, t):
            yield name, length, 1
    for w in (1, 2, 4, 8, 16, 32, 64, 128):
        yield "aavs2", 512, w
    for n in (256, 512, 1024, 2048):
        yield f"sim{n}", 64, 1


def inputs(folder, name):
    if name.startswith("sim"):
        n = int(name[3:])
        rng = np.random.default_rng(901256)
        cells = rng.choice(58**2, 2048, replace=False)
        xyz = (
            np.column_stack((cells % 58 - 28.5, cells // 58 - 28.5, np.zeros(2048)))
            * 0.5
        )
        xyz += rng.uniform([-0.05, -0.05, -0.1], [0.05, 0.05, 0.1], (2048, 3))
        v = rng.standard_normal((64, 2048, 2, 2), dtype=np.float32).view(np.complex64)[
            ..., 0
        ]
        # One metre per wavelength. Keep the fixed grid origin across nested subsets.
        return np.ascontiguousarray(v[:, :n]), xyz[:n], C
    with np.load(folder / (name + ".npz")) as z:
        v, enu, hz = z["v"], z["enu"], z["hz"].item()
    meta = json.loads((folder / (name + ".json")).read_text())
    if (
        digest(v) != meta["voltage_sha256"]
        or not v.flags.c_contiguous
        or v.dtype != np.complex64
    ):
        raise ValueError("calibrated input mismatch")
    return v, enu, hz


def responses(enu, hz, sim):
    xyz = (enu if sim else enu - enu.mean(0)) * (hz / C)
    ap = design(xyz)
    lm, _ = directions(ap.size, ap.spacing, ap.radius_deg)
    return ap, lm, ap.response(lm), exact_field(xyz, lm)


def key(name, length, w):
    return f"{name}-{length}-{w}"
