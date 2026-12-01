"""Cold process wall timing from local channelized NPZ file to closed image file."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--observation-seconds", type=float, required=True)
    args = parser.parse_args()
    imager = Path(__file__).resolve().parents[2] / "src" / "ascend" / "dual_imager.py"
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for backend in ("moff", "fx"):
            out = Path(work) / (backend + ".npz")
            command = [
                sys.executable,
                str(imager),
                "--input",
                str(args.input),
                "--output",
                str(out),
                "--size",
                "64",
                "--spacing",
                "0.5",
                "--device",
                args.device,
                "--backend",
                backend,
                "--remove-auto",
                "--aperture",
                "epic",
                "--fft",
                "asdsip",
                "--skip-oracle",
            ]
            start = perf_counter()
            subprocess.run(command, check=True)
            wall = perf_counter() - start
            rows.append(
                dict(
                    backend=backend,
                    wall_s=wall,
                    output_bytes=out.stat().st_size,
                    obs_s_per_wall_s=args.observation_seconds / wall,
                )
            )
    with args.output.open("x") as f:
        json.dump(
            dict(
                records=rows,
                input_bytes=args.input.stat().st_size,
                observation_seconds=args.observation_seconds,
                timing="single fresh process per path, shared node, filesystem cache uncontrolled; includes imports, setup, NPZ read and write",
            ),
            f,
            indent=2,
        )
