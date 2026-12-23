"""Package LWA1 LH011/36 sky and local-event maps. No network or GPU needed."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import astropy
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import WCS
import numpy as np

EPOCH = Time("2014-04-14T11:00:00", scale="utc", precision=6)
SITE = EarthLocation.from_geodetic(-107.628 * u.deg, 34.070 * u.deg, 2133.6 * u.m)
TUNE = 1210698752 * 196_000_000 / 2**32
SIZE, RADIUS = 256, 70.0
STEP = np.sin(np.deg2rad(RADIUS)) / (SIZE * np.sqrt(0.125))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def grid(drift):
    """Mirror east about the zenith column. Keep north in increasing row order."""
    lm = drift["lm"]
    y, col = np.divmod(drift["idx"], SIZE)
    x = SIZE - col
    want = np.column_stack((SIZE // 2 - x, y - SIZE // 2)) * STEP
    np.testing.assert_allclose(want, lm, rtol=0, atol=1e-14)
    if len(np.unique(drift["idx"])) != len(lm) or x.max() >= SIZE:
        raise ValueError("Invalid or repeated positions")
    return lm, x, y


def sky_grid(lm, time):
    frame = AltAz(location=SITE, obstime=time, pressure=0 * u.hPa)

    def positions(dirs):
        az = np.arctan2(dirs[:, 0], dirs[:, 1]) * u.rad
        alt = np.arccos(np.linalg.norm(dirs, axis=1)) * u.rad
        return SkyCoord(az=az, alt=alt, frame=frame).icrs

    ref, north = positions(np.array([[0.0, 0.0], [0.0, 1e-5]]))
    theta = ref.position_angle(north).rad
    c, s = np.cos(theta), np.sin(theta)
    w = WCS(naxis=2)
    w.wcs.crpix = [SIZE // 2 + 1] * 2
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w.wcs.crval = [ref.ra.deg, ref.dec.deg]
    w.wcs.radesys = "ICRS"
    w.wcs.cd = np.array([[-c, s], [s, c]]) * np.rad2deg(STEP)
    return w, positions(lm)


def local_grid():
    w = WCS(naxis=2)
    w.wcs.crpix = [SIZE // 2 + 1] * 2
    w.wcs.ctype = ["LINEAR", "LINEAR"]
    w.wcs.cname = ["East direction cosine l", "North direction cosine m"]
    w.wcs.cdelt = [-STEP, STEP]
    return w


def header(w, start, duration, freq, mid=None):
    h = w.to_header()
    mid = mid if mid is not None else start + duration / 2
    for key, seconds in [("OBS", start), ("AVG", mid), ("END", start + duration)]:
        t = EPOCH + seconds * u.s
        h[f"DATE-{key}"] = t.isot
        h[f"MJD-{key}"] = t.mjd
    h["TIMESYS"] = "UTC"
    h["EXPTIME"] = (duration, "Integration span (s)")
    h["TELESCOP"] = "LWA1"
    h["INSTRUME"] = "TBN"
    h["PROJID"] = "LH011"
    h["SESSION"] = 36
    h["RAWFILE"] = "056761_000099453"
    h["SITELONG"] = (-107.628, "East longitude (deg)")
    h["SITELAT"] = (34.070, "Latitude (deg)")
    h["SITEELEV"] = (2133.6, "Station table elevation (m)")
    h["ZAMAX"] = (RADIUS, "Maximum zenith angle (deg)")
    h["TUNEHZ"] = (TUNE, "TBN recorded tuning word in Hz")
    h["FREQ"] = (freq, "Topocentric effective frequency (Hz)")
    h["MCSPCOR"] = (False, "No station pointing correction applied")
    h.add_history("North up, east left. NaN outside the observed cap.")
    return h


def image(planes, name, values, h, x, y, unit="adu**2"):
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite sample in {name}")
    out = np.full((SIZE, SIZE), np.nan, dtype=values.dtype)
    out[y, x] = values
    hdr = h.copy()
    hdr["EXTNAME"] = name
    hdr["BUNIT"] = unit
    if unit != "deg":
        hdr.add_history("Parallel-hand mean dirty power, same-stand terms removed.")
        hdr.add_history("Digital units. No absolute flux or primary beam correction.")
    hdutype = fits.ImageHDU if planes else fits.PrimaryHDU
    planes.append(hdutype(out, header=hdr))


def write(path, hdus, x, y, coords=None, lm=None):
    """Validate data, direction conventions and checksums after reopening."""
    product = fits.HDUList(hdus)
    for hdu in product:
        hdu.add_datasum(when="Data unit checksum")
        hdu.add_checksum(when="Header and data checksum", override_datasum=True)
    product.writeto(path, overwrite=True)
    report = dict(
        file=path.name,
        sha256=digest(path),
        valid_pixels=len(x),
        layers=[h.name for h in hdus],
    )
    with fits.open(path, checksum=True) as test:
        test.verify("exception")
        if any(h.verify_checksum() != 1 or h.verify_datasum() != 1 for h in test):
            raise ValueError(f"FITS checksum mismatch for {path}")
        for orig, hdu in zip(hdus, test, strict=True):
            if isinstance(hdu, fits.BinTableHDU):
                for field in hdu.columns.names:
                    np.testing.assert_array_equal(hdu.data[field], orig.data[field])
                continue
            np.testing.assert_array_equal(hdu.data, orig.data)
            if np.isfinite(hdu.data).sum() != len(x):
                raise ValueError("Invalid image mask")
        w = WCS(test[0].header)
        lon, lat = w.pixel_to_world_values(x, y)
        px, py = w.world_to_pixel_values(lon, lat)
        err = float(np.max(np.hypot(px - x, py - y)))
        if not err < 1e-8:
            raise ValueError(f"Pixel round-trip error {err}")
        report["max_roundtrip_pix"] = err
        if coords is not None:
            icrs = SkyCoord(lon * u.deg, lat * u.deg, frame="icrs")
            delta = float(icrs.separation(coords).deg.max())
            if not delta < 0.02:
                raise ValueError(f"ICRS WCS error {delta}")
            report["max_wcs_deg"] = delta
            np.testing.assert_array_equal(test["RA_ICRS"].data[y, x], coords.ra.deg)
            np.testing.assert_array_equal(test["DEC_ICRS"].data[y, x], coords.dec.deg)
        else:
            residual = np.max(np.abs(np.column_stack((lon, lat)) - lm))
            if not residual < 1e-13:
                raise ValueError("Direction cosine WCS error")
            report["max_lm_error"] = float(residual)
    return report


def sky(out, drift, tilt, second):
    lm, x, y = grid(drift)
    # UTC average of the 100,000 recorded samples at 10 microsecond intervals.
    mid = second + 0.499995
    w, coords = sky_grid(lm, EPOCH + mid * u.s)
    h = header(w, second, 1.0, TUNE, mid)
    h["WCSERR"] = (
        float(w.pixel_to_world(x, y).separation(coords).deg.max()),
        "Maximum SIN error (deg)",
    )
    h["FREQ8"] = (TUNE - 25000, "FFT32 bin 8 (Hz)")
    h["FREQ24"] = (TUNE + 25000, "FFT32 bin 24 (Hz)")
    h["CHANWID"] = (3125.0, "Individual FFT32 channel width (Hz)")
    h.add_history("Equal weights on channels 8 and 24. FREQ is their midpoint.")
    h.add_history("ICRS planes use the full vacuum AltAz transform at DATE-AVG.")
    h.add_history("BOUNDED21 uses a 5x5 kernel with a power correction cap of 21.708.")
    h.add_history("TILT fits the array plane and retains residual heights.")
    h.add_history("EXACT uses the three-dimensional covariance projection.")
    bounded = drift[f"bounded21_{second}"].mean(0)
    exact = drift[f"exact_{second}"].mean(0)
    rotated = np.stack([tilt[f"{second}_{ch}_tilt"][:, :2] for ch in (8, 24)]).mean(
        (0, 2), dtype="f8"
    )
    planes = []
    for key, values in [("BOUNDED21", bounded), ("TILT", rotated), ("EXACT", exact)]:
        image(planes, key, values, h, x, y)
    image(planes, "RA_ICRS", coords.ra.deg, h, x, y, "deg")
    image(planes, "DEC_ICRS", coords.dec.deg, h, x, y, "deg")
    result = write(out / f"LWA1-{second}.fits", planes, x, y, coords=coords)
    result["date_avg"] = h["DATE-AVG"]
    result["frequencies_hz"] = [h["FREQ8"], h["FREQ24"]]
    return result


def directions_table(lm, x, y):
    l, m = lm.T
    n = np.sqrt(1 - l * l - m * m)
    az = np.rad2deg(np.arctan2(l, m)) % 360
    az[(l == 0) & (m == 0)] = np.nan
    cols = [
        fits.Column(name="X", format="J", array=x + 1),
        fits.Column(name="Y", format="J", array=y + 1),
    ]
    cols.extend(
        fits.Column(name=k, format="D", array=v)
        for k, v in [("L", l), ("M", m), ("N", n)]
    )
    cols.extend(
        fits.Column(name=k, format="D", array=v, unit="deg")
        for k, v in [("AZ", az), ("ZA", np.rad2deg(np.arccos(n)))]
    )
    table = fits.BinTableHDU.from_columns(cols, name="DIRECTIONS")
    table.header.add_history("FITS X,Y are 1-based. L,M,N point east, north, up.")
    table.header.add_history(
        "AZ east of north, undefined at zenith. ZA measured from zenith."
    )
    return table


def lines_table(rows):
    cols = [fits.Column(name="LINE_ID", format="J", array=np.arange(len(rows)))]
    for key in rows[0]:
        unit = (
            "Hz"
            if key in ("baseband_hz", "relative_hz", "expected", "departure")
            else (
                "deg"
                if key in ("az", "za", "separation")
                else ("adu**2" if key == "peak" else "dB")
            )
        )
        values = np.array([r[key] for r in rows], dtype="f8")
        cols.append(fits.Column(name=key.upper(), array=values, format="D", unit=unit))
    table = fits.BinTableHDU.from_columns(cols, name="LINES")
    table.header.add_history(
        "LINE_ID indexes LINE0 to LINE8 in the order of lines.csv."
    )
    table.header.add_history("EXPECTED and RELATIVE_HZ are relative to LINE0.")
    table.header.add_history(
        "BASEBAND_HZ is relative to TUNEHZ. DEPARTURE = RELATIVE_HZ - EXPECTED."
    )
    return table


def event(out, drift, follow, signature, rows):
    lm, x, y = grid(drift)
    np.testing.assert_array_equal(follow["lm"], lm)
    np.testing.assert_array_equal(signature["lm"], lm)
    np.testing.assert_array_equal(signature["idx"], drift["idx"])
    frequency = signature["freq"]
    np.testing.assert_array_equal(frequency, [float(r["baseband_hz"]) for r in rows])
    if len(rows) != 9:
        raise ValueError("Expected nine spectral images")
    w = local_grid()
    peak = float(follow["time"][int(follow["k"])])
    h = header(w, 120 + peak - 0.00256, 0.00512, TUNE)
    h["CHANWID"] = (3125.0, "FFT32 channel 16 width (Hz)")
    h["NFRAME"] = (16, "Power samples in one exposure")
    h.add_history("PEAK_ARRAY uses all core stands. ODD and EVEN use stand ID parity.")
    h.add_history("X,Y map to east,north direction cosines. See DIRECTIONS.")
    planes = []
    for group in ("array", "odd", "even"):
        key = f"peak_{group}"
        image(planes, key.upper(), follow[key], h, x, y)
    # Use the original baseband interval of signature.py, not the 5.12 ms peak.
    for i, (offset, values, row) in enumerate(
        zip(frequency, signature["maps"], rows, strict=True)
    ):
        np.testing.assert_allclose(values.max(), float(row["peak"]), rtol=1e-7)
        j = int(values.argmax())
        az = np.rad2deg(np.arctan2(lm[j, 0], lm[j, 1])) % 360
        za = np.rad2deg(np.arcsin(np.linalg.norm(lm[j])))
        np.testing.assert_allclose(
            [az, za], [float(row["az"]), float(row["za"])], atol=1e-10, rtol=0
        )
        hdr = header(w, 131.86, 0.5, TUNE + float(offset))
        hdr["BASEBAND"] = (float(offset), "Offset from TUNEHZ (Hz)")
        hdr["RELHZ"] = (float(row["relative_hz"]), "Offset from LINE0 (Hz)")
        hdr["WINDOW"] = "HANN"
        hdr["FGRID"] = (0.05, "Peak search grid interval (Hz)")
        hdr["NSAMPLE"] = (50_000, "Complex samples at 100 kS/s")
        hdr.add_history("Single coherent tapered Fourier projection per feed.")
        hdr.add_history("Offsets and directions are tabulated in LINES and DIRECTIONS.")
        image(planes, f"LINE{i}", values, hdr, x, y)
    planes += [directions_table(lm, x, y), lines_table(rows)]
    result = write(out / "LWA1-event.fits", planes, x, y, lm=lm)
    result.update(
        peak_utc=h["DATE-AVG"],
        line_begin=hdr["DATE-OBS"],
        line_end=hdr["DATE-END"],
        baseband_hz=frequency.tolist(),
    )
    return result


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    names = ["drift.npz", "tilt.npz", "follow.npz", "signature.npz", "lines.csv"]
    report = dict(
        inputs={k: digest(root / k) for k in names},
        numpy=np.__version__,
        astropy=astropy.__version__,
        script_sha256=digest(Path(__file__)),
    )
    with (root / "lines.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (
        iers.conf.set_temp("auto_download", False),
        np.load(root / "drift.npz") as drift,
        np.load(root / "tilt.npz") as tilt,
        np.load(root / "follow.npz") as follow,
        np.load(root / "signature.npz") as signature,
    ):
        products = [sky(out, drift, tilt, s) for s in (120, 1800, 3540)]
        products.append(event(out, drift, follow, signature, rows))
    report["products"] = products
    (out / "skyfits.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.root, args.out), indent=2, allow_nan=False))
