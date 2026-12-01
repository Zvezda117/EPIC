"""Check all ATA channel tiles in the PDF against the independently stored PNG sprites."""

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image
from pypdf import PdfReader

from rf_print import FIRST_CHANNEL_PAGE, PANELS, PLANES


def verify(pdf, atlas):
    doc = PdfReader(pdf)
    if len(doc.pages) != 144:
        raise ValueError("Expected 144 pages")
    count = 0
    for h, _ in enumerate(PLANES):
        tiles = []
        for kind, which, _ in PANELS:
            with Image.open(atlas / f"ata_{kind}_{h}_{which}.png") as src:
                tiles.append(np.array(src.convert("RGB")))
        for group in range(32):
            page = doc.pages[FIRST_CHANNEL_PAGE - 1 + h * 32 + group]
            content = page.get_contents().get_data()
            quads = re.findall(
                rb"([\d.]+) 0 0 (-[\d.]+) 0 ([\d.]+) cm /(I\d+) Do", content
            )
            if len(quads) != 2:
                raise ValueError("Expected two vertically transformed quilts")
            for half, (_, negative_height, height, ident) in enumerate(quads):
                if float(negative_height) != -float(height):
                    raise ValueError("Unexpected placement transform for the PDF image")
                image = page["/Resources"]["/XObject"]["/" + ident.decode()]
                if (
                    image["/Filter"] != "/FlateDecode"
                    or image["/ColorSpace"] != "/DeviceRGB"
                ):
                    raise ValueError("Expected lossless PDF RGB raster")
                # Reverse storage row order to account for the PDF's negative y scale.
                rgb = np.frombuffer(image.get_data(), np.uint8).reshape(368, 238, 3)[
                    ::-1
                ]
                for row in range(16):
                    idx = 32 * group + 16 * half + row
                    tx, ty = 16 * (idx % 32), 16 * (idx // 32)
                    for col, sprite in enumerate(tiles):
                        sx, sy = 34 * col + 9, 23 * row
                        if not np.array_equal(
                            rgb[sy : sy + 16, sx : sx + 16],
                            sprite[ty : ty + 16, tx : tx + 16],
                        ):
                            raise ValueError(
                                f"Pixel mismatch: plane {h}, channel {idx}, panel {col}"
                            )
                        count += 1
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--atlas", type=Path, required=True)
    args = ap.parse_args()
    n = verify(args.pdf, args.atlas)
    print(
        f"144 pages; {n} lossless 16 x 16 tiles; {n * 256 * 3} RGB channel values match"
    )
