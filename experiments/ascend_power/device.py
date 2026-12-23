"""Replay prepared snapshots. Only NumPy, PyTorch and the selected backend are needed."""

import argparse
import json
import hashlib

# ruff: noqa: E402
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/python"))
from field_imager import configure
from field_kernel import Aperture
from ascend_power import MomentImager, SeparableReader


def load(root, name, size=256):
    p = root / (name + ".npz")
    with p.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != json.loads((root / "inputs.json").read_text())[name]["hash"]
        ):
            raise ValueError("input checksum " + name)
    with np.load(p) as d:
        ap = Aperture(64, d["spacing"].item(), 55.0, 0.0, d["origins"], d["weights"])
        inv = d[f"inv{size}"]

        def inverse(lm):
            if len(lm) != len(inv):
                raise ValueError("wrong grid")
            return inv

        ap.inverse = inverse
        return ap, d["xyz"], d["v"], d["model"]


def replay(data, out, device, backend, names=None):
    info = configure(device)
    out.mkdir(parents=True, exist_ok=True)
    info.update(
        device=device, torch=torch.__version__, numpy=np.__version__, backend=backend
    )
    info["files"] = {}
    print(info, flush=True)
    for name in names or json.loads((data / "inputs.json").read_text()):
        ap, x, v, model = load(data, name)
        bank = SeparableReader(ap, 256, [2.5, 5], device)
        with MomentImager(ap, x[:, 2], device, backend) as im:
            unfiltered = im.accumulate(v, 2)
            m = unfiltered - im.accumulate(model[None], 2)
            # The BLINK XX/YY matrices have no mutual cross hand. Do not
            # persist XY from the separate fitted solar amplitudes either.
            arrays = dict(moments=m[:, :2].cpu().numpy(), uniform=bank.image(m)[:, :2])
            if name in ("first", "tail12", "eda23"):
                arrays["before"] = bank.image(unfiltered)[:, :2]
                if name != "eda23":
                    diff = im.accumulate(v, "difference")
                    arrays.update(
                        all4=unfiltered.cpu().numpy(), difference=diff.cpu().numpy()
                    )
            for s in (2.5, 5):
                for method, depth in (
                    ("plain", 1),
                    ("window", 1),
                    ("first", 2),
                    ("second", 3),
                ):
                    arrays[f"{method}_{s}"] = bank.image(
                        m[:depth], s, method == "plain"
                    )[:, :2]
            path = out / (name + ".npz")
            np.savez(path, **arrays)
            info["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(
                name,
                arrays["uniform"].shape,
                arrays["uniform"].mean(1).max(),
                flush=True,
            )
    (out / "device.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--backend", choices=["fft", "matrix"], default="matrix")
    p.add_argument("--names", nargs="+")
    replay(**vars(p.parse_args()))
