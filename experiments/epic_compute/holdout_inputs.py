"""Freeze three channels from the next AAVS2 window and their CPU oracles."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

from oracle import project
from workloads import responses, digest


def prepare(path, out):
    (out / "tail").mkdir(exist_ok=True, parents=True)
    (out / "tail_oracle").mkdir(exist_ok=True, parents=True)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with np.load(path) as z:
        enu, hz = z["enu_m"], z["freq_hz"]
        assert len(hz) == 32
        subset = z["voltage"][:512, [0, 16, 31]]
    for j, ch in enumerate((0, 16, 31)):
        v = np.ascontiguousarray(subset[:, j])
        np.savez(out / "tail" / f"{ch}.npz", v=v, enu=enu, hz=hz[ch])
        meta = dict(
            source=sha, hz=hz[ch], channel=ch, voltage=digest(v), enu=digest(enu)
        )
        (out / "tail" / f"{ch}.json").write_text(json.dumps(meta, indent=2) + "\n")
    for j, ch in enumerate((0, 16, 31)):
        v = np.ascontiguousarray(subset[:, j])
        _, _, joint, exact = responses(enu, hz[ch], False)
        base = np.stack([project(q, (joint, exact)) for q in np.split(v, 128)], 1)
        np.savez(
            out / "tail_oracle" / f"{ch}.npz",
            base=base,
            voltage=digest(v),
            enu=digest(enu),
        )
        print(ch, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.input, a.out)
