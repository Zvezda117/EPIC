"""Export the AAVS2 worked example and the offline figure browser."""

import argparse, base64, csv, json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.time import Time
import physical_study  # Set up the existing southern-sky modules.
from products import celestial, plane
from survey import positions

HERE = Path(__file__).resolve().parent
FIGS = ["eda23", "window", "height", "recovery", "catalog", "compute", "density"]


def export_tail(root, out):
    from weight_study import input_sets

    name, ch, t, x, v, _ = next(
        item for item in input_sets(root) if item[0] == "AAVS2-tail" and item[1] == 12
    )
    with np.load(root / "inputs/aavs2-tail.npz") as a:
        hz = float(a["freq_hz"][12])
    d = np.load(out / "tail-12.npz")
    lm, idx = d["lm"], d["idx"]
    w = celestial(t, np.sqrt(0.125) / np.sin(np.deg2rad(55)), 256)
    coord = positions(lm, t)
    y, c = np.divmod(idx, 256)
    err = coord.separation(w.pixel_to_world(256 - c, y)).deg.max()
    if err > 0.01:
        raise ValueError(err)
    pieces = []

    def put(k, value, unit="1"):
        hd = w.to_header()
        hd["EXTNAME"] = k
        hd["DATE-AVG"] = Time(t, format="unix").isot
        hd["TELESCOP"] = "AAVS2"
        hd["FREQ"] = (hz, "channel centre in Hz")
        hd["NFRAMES"] = len(v)
        hd["CHANNEL"] = ch
        hd["BUNIT"] = unit
        hd["WCSERR"] = (err, "max absolute WCS residual in degrees")
        hd["HISTORY"] = "After full-array solar subtraction. Cross terms only."
        hd["HISTORY"] = "Power planes scaled to unweighted mean solar response."
        hd["HISTORY"] = (
            "EXACT = 3-D, PHYS = 5x5 field, PLAIN = lag, COMP = deapodized lag."
        )
        hd["HISTORY"] = (
            "All but UNIFORM use sigma = 5 wavelengths. Not flux calibrated."
        )
        cls = fits.PrimaryHDU if not pieces else fits.ImageHDU
        pieces.append(cls(plane(value, idx, 256), header=hd))

    for tag, k in [
        ("COMP", "comp"),
        ("UNIFORM", "uniform"),
        ("EXACT", "exact"),
        ("PHYS", "physical"),
        ("PLAIN", "plain"),
    ]:
        a = d[k]
        put(tag, a.mean(1))
        put(tag + "_XX", a[:, 0])
        put(tag + "_YY", a[:, 1])
    put("SEARCH", d["eligible"])
    put("RA_ICRS", coord.ra.deg, "deg")
    put("DEC_ICRS", coord.dec.deg, "deg")
    path = out / "aavs2-ch12.fits"
    fits.HDUList(pieces).writeto(path, checksum=True, overwrite=True)
    with fits.open(path, checksum=True) as hd:
        for h in hd:
            assert h.verify_checksum() == h.verify_datasum() == 1
        for k in ["COMP", "UNIFORM", "EXACT", "PHYS", "PLAIN"]:
            v = hd[k + "_XX"].data
            np.testing.assert_allclose(
                hd[k].data, (v + hd[k + "_YY"].data) / 2, atol=1.0e-8
            )
            peak = np.nanargmax(np.where(hd["SEARCH"].data == 1, v, np.nan))
            j = np.unravel_index(peak, v.shape)
            print(k, hd["RA_ICRS"].data[j], hd["DEC_ICRS"].data[j])
    print(hz, Time(t, format="unix").isot, len(hd), err)


def make(out):
    def table(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    def encode(path):
        return base64.b64encode(path.read_bytes()).decode("ascii")

    html = (HERE / "report.html").read_text()
    for name in FIGS:
        html = html.replace("@" + name + "@", encode(out / (name + ".png")))
    data = [
        {k: r[k] for k in ("station", "size", "n", "job", "fx_ms", "lag_ms", "dft_ms")}
        for r in table(out / "fx_trial.csv")
    ]
    html = html.replace("@timings@", json.dumps(data))
    html = html.replace("@curves@", json.dumps(table(out / "fine/transfer.csv")))
    (out.parent / "epic-power.html").write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    export_tail(a.root, a.out)
    make(a.out)
