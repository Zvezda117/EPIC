"""Compare saved device covariance matrices with observation-derived CPU references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encode(z):
    return {"real": z.real.tolist(), "imag": z.imag.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("rdv_replay", "rdv_device", "ata_replay", "ata_device", "report"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.ata_device) as d, np.load(args.ata_replay) as a:
        np.testing.assert_array_equal(d["freq_hz"], a["freq_hz"])
        r = d["R_pre_mask_XX_YY_XY"][0]
        z = np.array([[r[0, 0, 1], r[2, 0, 1]], [r[2, 1, 0].conj(), r[1, 0, 1]]])
        ref = a["cpu_cross_1a_conj5c"]
        error = abs(z - ref)
        ata = dict(
            hands=["XX", "XY", "YX", "YY"],
            cross=encode(z),
            cpu_cross=encode(ref),
            abs_error=error.tolist(),
            max_relative=float(np.max(error / abs(ref))),
        )
        np.testing.assert_allclose(z, ref, rtol=4e-5, atol=4e-5)
    with np.load(args.rdv_device) as d, np.load(args.rdv_replay) as a:
        np.testing.assert_array_equal(d["freq_hz"], a["freq_hz"])
        assert int(d["samples"]) == len(a["voltage"]) == 500000
        r = d["R_pre_mask_XX_YY_XY"][:, 0]
        z = r[:, 0, 1].astype(np.complex128)
        rho = z / np.sqrt(r[:, 0, 0].real.astype(float) * r[:, 1, 1].real)
        sw = a["difx_rr_coherence"]
        rdv = dict(
            rf_hz=a["freq_hz"].tolist(),
            hands="RR",
            samples=500000,
            cross=encode(z),
            cpu_cross=encode(a["cpu_cross"]),
            relative_to_cpu=(abs(z - a["cpu_cross"]) / abs(a["cpu_cross"])).tolist(),
            coherence=encode(rho),
            reference_DiFX=encode(sw),
            ratio_to_DiFX=(abs(rho) / abs(sw)).tolist(),
            phase_difference_deg=np.angle(rho * sw.conj(), deg=True).tolist(),
        )
        np.testing.assert_allclose(z, a["cpu_cross"], rtol=4e-5, atol=4e-5)
    summary = dict(
        ata=ata,
        rdv70=rdv,
        sha256={
            k: digest(getattr(args, k))
            for k in ("rdv_replay", "rdv_device", "ata_replay", "ata_device")
        },
        limits="RDV70 device vs DiFX covers one interior bin per band on KK-NY; ATA has a same-input direct DFT CPU implementation reference.",
    )
    args.report.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "ATA max relative",
        ata["max_relative"],
        "RDV70 relative",
        rdv["relative_to_cpu"],
        "phase vs DiFX",
        rdv["phase_difference_deg"],
    )


if __name__ == "__main__":
    main()
