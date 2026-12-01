"""Compare a saved earlier device run with a new replay on byte-identical input."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior-input", "input", "prior-image", "image", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if digest(args.prior_input) != digest(args.input):
        raise ValueError("The two input files differ")
    report = {
        "input_sha256": digest(args.input),
        "prior_sha256": digest(args.prior_image),
        "replay_sha256": digest(args.image),
        "arrays": {},
    }
    with np.load(args.prior_image) as old, np.load(args.image) as new:
        for name in (
            "direction_cosine_axis",
            "valid_sky",
            "freq_hz",
            "spacing_lambda",
            "remove_auto",
            "products",
        ):
            np.testing.assert_array_equal(old[name], new[name])
        for name in ("moff", "fx_3d", "fx_matched", "R_pre_mask_XX_YY_XY"):
            left, right = old[name], new[name]
            if left.shape != right.shape:
                raise ValueError(f"Shape mismatch in {name}")
            peak = np.max(np.abs(left))
            error = float(np.max(np.abs(left - right)))
            np.testing.assert_allclose(left, right, atol=4e-5 * peak, rtol=4e-5)
            report["arrays"][name] = {
                "max_abs": error,
                "peak_scaled": float(error / peak),
            }
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
