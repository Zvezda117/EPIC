"""Build a portable two-study atlas with real time-tagged voltage image frames."""

import argparse, base64, json
from pathlib import Path
import numpy as np
from plates import sky, AsinhNorm

HERE = Path(__file__).resolve().parent


def encode(x):
    return base64.b64encode(x).decode("ascii")


def make(root, out, north, south):
    with np.load(root / "follow.npz") as z:
        # Display subset, with a fixed stretch over time. No interpolation of frames.
        time = z["time"]
        pick = (time >= 11.47) & (time < 12.97)
        x = z["movie"][pick]
        power = z["power"][1]
        norm = AsinhNorm(0.003, vmin=-0.006, vmax=1)
        q = np.rint(255 * np.clip(norm(x / x.max()).filled(0), 0, 1)).astype(np.uint8)
        data = dict(
            images=encode(q.tobytes()),
            lut=sky(np.linspace(0, 1, 256), bytes=True).tolist(),
            mask=z["nidx"].tolist(),
            times=time[pick].round(6).tolist(),
            candidate=z["candidate"].tolist(),
            peak=int(x.max(1).argmax()),
            db=(10 * np.log10(power[pick] / np.median(power[time < 11])))
            .round(3)
            .tolist(),
        )
    page = (
        (HERE / "atlas.html")
        .read_text()
        .replace("@MOVIE@", json.dumps(data, separators=(",", ":")))
    )
    for folder, keys in [
        (north, ["pulse", "lines", "north", "tilt", "paths"]),
        (south, ["centrala", "recovery"]),
    ]:
        for name in keys:
            p = folder / (name + ".png")
            page = page.replace(
                "@" + name + "@", "data:image/png;base64," + encode(p.read_bytes())
            )
    out.write_text(page, encoding="utf-8")
    print(out, out.stat().st_size, len(data["times"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--north", type=Path, default=HERE / "results")
    ap.add_argument("--south", type=Path, default=HERE.parent / "sunbeam/results")
    args = ap.parse_args()
    make(args.root, args.out, args.north, args.south)
