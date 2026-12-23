"""Export north-up, east-left relative dirty maps, per-pixel coordinate planes, and controls."""

import argparse, json
from pathlib import Path
from astropy.wcs import WCS
from astropy.io import fits
from astropy.time import Time
import numpy as np
from survey import positions
from sky import LOCATION, save_csv
from acquire import sha


def celestial(t, spacing, size):
    # Rotate the ICRS tangent plane by the local position angle of ENU north.
    ref, north = positions(np.array([[0.0, 0.0], [0.0, 1e-5]]), t)
    theta = ref.position_angle(north).rad
    c, s = np.cos(theta), np.sin(theta)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w.wcs.crpix = [size // 2 + 1] * 2
    w.wcs.crval = [ref.ra.deg, ref.dec.deg]
    w.wcs.radesys = "ICRS"
    w.wcs.cd = np.array([[-c, s], [s, c]]) * np.rad2deg(1 / (spacing * size))
    return w


def plane(x, idx, size):
    y, z = np.divmod(idx, size)
    if (z == 0).any():
        raise ValueError("asymmetric edge column")
    a = np.full((size, size), np.nan, "f4")
    a[y, size - z] = x
    return a


def create(root, out, name, radius):
    h = json.loads((root / "imaging.json").read_text())["inputs"][name]
    t = h["mid_unix"]
    size = 256
    wide = radius == 55
    spacing = json.loads((root / "wide.json").read_text())["spacing"] if wide else 0.5
    path = root / (name + ("-55" if wide else "") + "-256.npz")
    with np.load(path) as ar:
        lm, idx = ar["lm"], ar["idx"]

        def mean(k):
            return ar[k][:, :2].astype(float).mean(1)

        norm = mean("exact").max()
        main = mean("bounded21")
        images = {
            "EPIC": main,
            "XX": ar["bounded21"][:, 0],
            "YY": ar["bounded21"][:, 1],
            "EXACT": mean("exact"),
            "GAUSS": mean("gaussian"),
            "BOUND6": mean("bounded6"),
            "KB_LS": mean("kb_ls"),
            "RESID": main - mean("exact"),
        }
    if wide:
        with np.load(root / f"{name}-solar-model.npz") as a:
            images["SUNMODEL"] = a["bounded21"].astype(float).mean(1)
            images["SUBTRACT"] = main - images["SUNMODEL"]
    coords = positions(lm, t)
    w = celestial(t, spacing, size)
    y, x = np.divmod(idx, size)
    sky_error = float(w.pixel_to_world(size - x, y).separation(coords).deg.max())
    if sky_error >= 0.02:
        raise ValueError(sky_error)
    hdus = fits.HDUList()
    for key, value in {
        **images,
        "RA_ICRS": coords.ra.deg,
        "DEC_ICRS": coords.dec.deg,
    }.items():
        unit = "1" if key in images else "deg"
        dat = plane(value / norm if key in images else value, idx, size)
        hdr = w.to_header()
        hdr["TELESCOP"] = name
        hdr["DATE-AVG"] = Time(t, format="unix", precision=6).isot
        hdr["TIMESYS"] = "UTC"
        hdr["EXPTIME"] = (h["shape"][0] * (1 if name == "EDA2" else 32) * 1.08e-6, "s")
        hdr["FREQ"] = (h["hz"], "Hz")
        hdr["BUNIT"] = unit
        hdr["NORMREF"] = (norm, "Sampled peak of exact (XX+YY)/2")
        hdr["ZAMAX"] = (radius, "Maximum zenith angle, deg")
        hdr["APSPACE"] = (spacing, "Aperture pitch, wavelengths")
        hdr["WCSERR"] = (sky_error, "Max ICRS approximation error, deg")
        hdr["SITELONG"] = (LOCATION.lon.deg, "Assumed longitude, deg east")
        hdr["SITELAT"] = (LOCATION.lat.deg, "Assumed latitude, deg north")
        hdr["EXTNAME"] = key
        hdr.add_history(
            "Zenith SIN projection. Exact per-pixel sky coordinates in RA_ICRS, DEC_ICRS."
        )
        hdr.add_history(
            "Relative dirty powers, no primary beam or absolute flux correction."
        )
        hdr.add_history(
            "EPIC 5x5, G=21.708. Physical auto pairs excluded. Gaussian at same pitch."
        )
        hdr.add_history(
            "Source DOI "
            + (
                "10.25917/5f35032844ed8"
                if name == "EDA2"
                else "10.5281/zenodo.10039078"
            )
        )
        if wide:
            hdr.add_history(
                "SUNMODEL: solar ephemeris, non-negative fit to baselines >=5 wavelengths."
            )
        hdu = (fits.PrimaryHDU if not len(hdus) else fits.ImageHDU)(dat, header=hdr)
        hdus.append(hdu)
    dest = out / f"{name}-{radius}.fits"
    hdus.writeto(dest, overwrite=True, checksum=True)
    with fits.open(dest, checksum=True) as test:
        test.verify("exception")
        assert all(h.verify_checksum() == 1 and h.verify_datasum() == 1 for h in test)
        np.testing.assert_allclose(test[0].data[y, size - x], main / norm, rtol=1e-7)
        if wide:
            np.testing.assert_allclose(
                test["SUBTRACT"].data, (test[0].data - test["SUNMODEL"].data), atol=2e-7
            )
    return dict(
        file=dest.name,
        sha256=sha(dest),
        n=len(lm),
        layers=len(hdus),
        max_wcs_deg=sky_error,
        frequency=h["hz"],
        norm=norm,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [create(a.root, a.out, n, r) for n in ("EDA2", "AAVS2") for r in (45, 55)]
    save_csv(a.out / "products.csv", rows)
    print(rows)
