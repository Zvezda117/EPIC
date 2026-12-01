"""Exercise the CLI on a descending, irregular RF axis, an mmap input, and a tail block."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="npu:0")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
imager = Path(__file__).resolve().parents[2] / "src" / "ascend" / "dual_imager.py"
rng = np.random.default_rng(53)
freq = np.array(
    [8417525000.0, 2232990000.0, 2147500000.0, 2147475000.0, 1575420000.0, 159375000.0]
)
v = (rng.normal(size=(19, 6, 5, 2)) + 1j * rng.normal(size=(19, 6, 5, 2))).astype(
    np.complex64
)
enu = rng.uniform(-0.03, 0.03, (5, 3))
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    np.save(d / "v.npy", v)
    np.savez(d / "geo.npz", freq_hz=freq, enu_m=enu)
    np.savez(d / "reversed.npz", freq_hz=freq[::-1], enu_m=enu, voltage=v[:, ::-1])
    extra = ["--device", args.device, "--size", "16", "--remove-auto"]
    subprocess.run(
        [
            sys.executable,
            str(imager),
            *extra,
            "--input",
            str(d / "v.npy"),
            "--geometry",
            str(d / "geo.npz"),
            "--time-block",
            "7",
            "--metrics",
            str(d / "metrics.json"),
            "--output",
            str(d / "a.npz"),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(imager),
            *extra,
            "--input",
            str(d / "reversed.npz"),
            "--time-block",
            "19",
            "--skip-oracle",
            "--output",
            str(d / "b.npz"),
        ],
        check=True,
    )
    with np.load(d / "a.npz") as a, np.load(d / "b.npz") as b:
        np.testing.assert_array_equal(a["freq_hz"], freq)
        np.testing.assert_array_equal(b["freq_hz"][::-1], freq)
        diffs = {}
        for name in ("moff", "fx_matched", "fx_3d"):
            left, right = a[name], b[name][::-1]
            np.testing.assert_allclose(left, right, atol=4e-5, rtol=4e-5)
            diffs[name] = float(np.max(abs(left - right)))
    record = json.loads((d / "metrics.json").read_text())
    record["reverse_order_and_single_block_max_abs"] = diffs
    with args.output.open("x") as out:
        json.dump(record, out, indent=2)
