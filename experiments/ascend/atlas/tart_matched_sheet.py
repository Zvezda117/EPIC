"""Contact sheets showing every matched-FX device XX map at its native 64×64 grid."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.backends.backend_pdf import PdfPages

from map_pages import PALETTE, FONT, BOLD, add


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("pdf", type=Path)
    args = p.parse_args()
    small = ImageFont.truetype(FONT, 11)
    title = ImageFont.truetype(BOLD, 18)
    with h5py.File(args.data) as f, PdfPages(args.pdf) as book:
        cube = f["all_513/device/fx_matched"]
        freq = f["all_513/device/freq_hz"][:]
        for start in range(0, len(freq), 48):
            image = Image.new("RGB", (820, 670), "white")
            pen = ImageDraw.Draw(image)
            pen.text(
                (15, 8),
                "TART Ghana  |  Matched FX device images, XX",
                font=title,
                fill="#162d37",
            )
            pen.text(
                (15, 40),
                "All 64² pixels. East increases right, north up. Blue = −a, white = zero, red = +a; each tile prints a.",
                font=small,
                fill="#304753",
            )
            for i in range(start, min(start + 48, len(freq))):
                tile = cube[i, :, :, 0]
                limit = float(abs(tile).max())
                index = (
                    np.rint((1 + tile / limit) * 127).astype("u1")
                    if limit
                    else np.full(tile.shape, 127, dtype="u1")
                )
                x = 15 + 100 * ((i - start) % 8)
                y = 67 + 97 * ((i - start) // 8)
                image.paste(Image.fromarray(PALETTE[np.flipud(index)]), (x, y))
                pen.text((x, y + 66), f"{i}: ±{limit:.3g}", font=small, fill="#20353c")
                pen.text(
                    (x, y + 79), f"{freq[i] / 1e6:.4f} MHz", font=small, fill="#475862"
                )
            add(book, image)


if __name__ == "__main__":
    main()
