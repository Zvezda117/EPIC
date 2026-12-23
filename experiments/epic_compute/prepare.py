"""Select the two full-duration channels used by the previous API benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main(inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    for array, name in [("tart", "tart-all-513"), ("aavs2", "aavs2-all-32")]:
        path = inputs / (name + ".npz")
        with np.load(path) as z:
            ch = len(z["freq_hz"]) // 2
            v = np.ascontiguousarray(z["voltage"][:, ch])
            np.savez(out / (array + ".npz"), v=v, hz=z["freq_hz"][ch], enu=z["enu_m"])
        with path.open("rb") as f:
            original = hashlib.file_digest(f, "sha256").hexdigest()
        meta = dict(
            name=name,
            ch=ch,
            sha256=original,
            shape=v.shape,
            voltage_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
        )
        (out / (array + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
        print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.inputs, a.out)
