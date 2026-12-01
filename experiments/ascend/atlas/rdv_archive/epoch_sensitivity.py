"""Apply the earlier frozen +4 us common model-epoch diagnostic to all baselines."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_full import CROSS, rel
from swin_inventory import PAIRS, NAMES
from prepare_windows import field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("reference", "comparison", "charts"):
        parser.add_argument(item, type=Path)
    a = parser.parse_args()
    z = np.load(a.comparison)
    t = z["centers_sod"]
    im = (a.reference / "reference_1.im").read_text().split("SCAN 0 POLY 1 MJD:")[1]
    inp = (a.reference / "reference_1.input").read_text()
    rates = []
    for i in range(6):
        coeff = np.fromstring(field(im, f"SRC 0 ANT {i} DELAY (us)"), sep=" ")

        # Symmetric finite difference on the polynomial and the linear clock, as in the earlier diagnostic.
        def sample(sec):
            return np.polynomial.polynomial.polyval(sec - 75000, coeff)

        rates.append(
            (sample(t + 0.05) - sample(t - 0.05)) / 0.1
            + float(field(inp, f"CLOCK COEFF {i}/1"))
        )
    rate = np.array([rates[i] - rates[j] for i, j in PAIRS]).T
    rot = np.exp(-2j * np.pi * rate[:, :, None] * (z["rf_hz"][:, 0] * 1e-6) * 4e-6)
    x = z["cpu_rho"]
    y = z["difx_rho"]
    test = x * rot[..., None]
    mark4 = {0, 4, 5}
    groups = {"all": CROSS, "Mark4_Mark4": [], "VLBA_VLBA": [], "mixed": []}
    for p in CROSS:
        pair = set(PAIRS[p])
        key = (
            "Mark4_Mark4"
            if pair <= mark4
            else "VLBA_VLBA"
            if not pair & mark4
            else "mixed"
        )
        groups[key].append(p)
    summary = {}
    for group, pairs in groups.items():
        summary[group] = {}
        for band, cols in [
            ("all", slice(None)),
            ("X", slice(0, 4)),
            ("S", slice(4, 8)),
        ]:
            index = (slice(1, None), pairs, cols)
            summary[group][band] = {
                "baseline_count": len(pairs),
                "original_relative_l2": rel(x[index], y[index]),
                "epoch_plus_4us_relative_l2": rel(test[index], y[index]),
            }
    (a.charts / "epoch_sensitivity.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (a.charts / "epoch_sensitivity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mjd",
                "center_sod",
                "left",
                "right",
                "if",
                "model_rate_us_per_s",
                "primary_relative_l2",
                "epoch_plus_4us_relative_l2",
                "primary_inner_phase_deg",
                "epoch_plus_4us_inner_phase_deg",
            ]
        )
        for ti, center in enumerate(t):
            for p in CROSS:
                i, j = PAIRS[p]
                for b in range(8):
                    key = ti, p, b
                    ref = y[key]
                    prior = x[key]
                    diag = test[key]
                    w.writerow(
                        [
                            54656,
                            center,
                            NAMES[i],
                            NAMES[j],
                            b,
                            rate[ti, p],
                            rel(prior, ref),
                            rel(diag, ref),
                            np.angle(np.vdot(ref, prior), deg=True),
                            np.angle(np.vdot(ref, diag), deg=True),
                        ]
                    )


if __name__ == "__main__":
    main()
