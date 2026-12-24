"""Post-hoc operating curves at equal counts of held-out unmodified blocks."""

import argparse
from pathlib import Path
import numpy as np
from measure import read, write, HERE
from search import calibrate, STRIDES


def run(root):
    d = root / "cuda-cadence"
    a = np.load(d / "trials.npz")
    blank = a["blank"]
    _, threshold, quiet = calibrate(blank)
    candidates = read(d / "pulses.csv")
    rows = []
    widths = []
    for h, name in enumerate(("raw", "scaled")):
        for s, stride in enumerate(STRIDES):
            c = [r for r in candidates if r["method"] == name and r["stride"] == stride]
            assert len(c) == 3360
            neg = np.sort(quiet[:, :, h, s].ravel())[::-1]
            x = np.array([float(r["score"]) for r in c])
            top = np.array([int(r["top"]) for r in c], bool)
            length = np.array([int(r["length"]) for r in c])
            for k in (0, 2, 5, 11, 22, 44):
                # Includes no unmodified blocks tied with the cutoff.
                cut = neg[k] if not k else (neg[k - 1] + neg[k]) * 0.5
                assert (neg > cut).sum() == k
                passed = (x > cut) & top
                rows.append(
                    dict(
                        method=name,
                        stride=stride,
                        quiet=k,
                        cut=cut,
                        detected=passed.sum(),
                        **{
                            f"L{u}": passed[length == u].sum()
                            for u in np.unique(length)
                        },
                    )
                )
            fixed = (x > threshold[h, s]) & top
            np.testing.assert_array_equal(fixed, [int(r["detected"]) for r in c])
            # Enumerate how often each width wins the unmodified test blocks.
            weights = calibrate(blank)[0][h, s]
            choice = (blank[:, 6:, s, :, 0] * weights).argmax(-1)
            widths.append(
                dict(
                    method=name,
                    stride=stride,
                    **{f"L{4<<i}": (choice == i).sum() for i in range(5)},
                )
            )
    write(HERE / "results/equal_counts.csv", rows)
    write(HERE / "results/background_widths.csv", widths)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
