"""Build the local sky report, including a measured-data solar subtraction control."""

import argparse, base64, io, json, re, zipfile
from pathlib import Path
import numpy as np
from markdown_it import MarkdownIt
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from sky import HERE, targets, separation
from wide import cen, off_plane
from sky_audit import audit, RESULTS
from matplotlib import colormaps


def b64(x):
    return base64.b64encode(x).decode("ascii")


def arrays():
    data = {}
    meta = json.loads((RESULTS / "imaging.json").read_text())
    for name in ("AAVS2", "EDA2"):
        with fits.open(RESULTS / f"{name}-55.fits") as hd:
            t = meta["inputs"][name]["mid_unix"]
            y, x = np.where(np.isfinite(hd[0].data))
            step = 1 / (256 * hd[0].header["APSPACE"])
            lm = np.column_stack((128 - x, y - 128)) * step
            coords = SkyCoord(
                hd["RA_ICRS"].data[y, x] * u.deg, hd["DEC_ICRS"].data[y, x] * u.deg
            )
            valid = off_plane(lm, coords.galactic.b.deg, targets(t)[0])
            data[name] = dict(
                mag=hd[0].data[y, x].max().item(),
                target=(90 - cen(t) / step).tolist(),
                pixels=b64(
                    np.column_stack(
                        (
                            x - 38,
                            218 - y,
                            hd[0].data[y, x],
                            hd["SUNMODEL"].data[y, x],
                            separation(lm, cen(t)),
                            valid,
                        )
                    )
                    .astype("<f4")
                    .tobytes()
                ),
            )
    return data


def render(out):
    audit(RESULTS)
    text = MarkdownIt().enable("table")

    def page(file):
        s = text.render((HERE / file).read_text())

        def src(m):
            return 'src="data:image/png;base64,' + b64((HERE / m[1]).read_bytes()) + '"'

        def href(m):
            ref = m[1]
            if ref.startswith("https://"):
                return m[0]
            if ref.endswith(".md"):
                return 'href="#' + ref[:-3] + '"'
            f = HERE / ref
            if not f.resolve().is_relative_to(HERE) or not f.is_file():
                raise ValueError(ref)
            return (
                'download="'
                + f.name
                + '" href="data:application/octet-stream;base64,'
                + b64(f.read_bytes())
                + '"'
            )

        s = re.sub('src="(results/[^"]+.png)"', src, s)
        s = re.sub('href="([^"]+)"', href, s)
        return s.replace("<table>", '<div class="scroll"><table>').replace(
            "</table>", "</table></div>"
        )

    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(RESULTS.iterdir()):
            if f.suffix in (".fits", ".csv", ".json", ".png", ".pdf"):
                archive.write(f, "results/" + f.name)
    lut = (
        (colormaps["inferno"](np.arange(256))[:, :3] * 255).round().astype(int).tolist()
    )
    ui = (
        (HERE / "viewer.html")
        .read_text()
        .replace("@@DATA@@", json.dumps(arrays()))
        .replace("@@LUT@@", json.dumps(lut))
    )
    head, body = ui.split("<!-- ARTICLE -->")
    s = page("README.md").replace("<h2>1　", body + "<h2>1　")
    assert s.count('id="dose"') == 1
    doc = (
        head
        + s
        + '<p><a class="zip" download="EPIC-sky.zip" href="data:application/zip;base64,'
        + b64(z.getvalue())
        + '">下载四份 FITS、数表与论文图件</a></p>'
    )
    for name in ("PROTOCOL", "EXTENSION", "REPRODUCE"):
        doc += '<article id="' + name + '">' + page(name + ".md") + "</article>"
    out.write_text(doc + "</main></body></html>")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    render(p.parse_args().out)
