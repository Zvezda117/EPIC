"""Native-pixel array contact sheets with per-tile signed linear scales and lossless PDF embedding."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import colormaps, font_manager
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import numpy as np

FONT = font_manager.findfont("DejaVu Sans")
BOLD = font_manager.findfont(
    font_manager.FontProperties(family="DejaVu Sans", weight="bold")
)
PALETTE = np.asarray(colormaps["RdBu_r"](np.linspace(0, 1, 255), bytes=True)[:, :3])


def peak(a):
    return float(np.max(np.abs(a)))


def page(title, columns, rows, note, tile=124):
    label = 107
    col = max(141, tile + 15)
    head = 88
    row_h = tile + 38
    im = Image.new(
        "RGB", (label + col * len(columns) + 16, head + row_h * len(rows) + 47), "white"
    )
    pen = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 12)
    small = ImageFont.truetype(FONT, 11)
    pen.text((14, 8), title, font=ImageFont.truetype(BOLD, 19), fill="#17242c")
    pen.text((14, 38), note, font=font, fill="#384b55")
    for j, s in enumerate(columns):
        pen.text(
            (label + j * col, 62), s, font=ImageFont.truetype(BOLD, 11), fill="#273841"
        )
    for i, (name, cells) in enumerate(rows):
        y = head + i * row_h
        pen.multiline_text(
            (9, y + tile // 3), name, font=font, spacing=2, fill="#142c37"
        )
        for j, (values, limit) in enumerate(cells):
            values = np.asarray(values)
            if values.ndim != 2 or not np.isfinite(values).all():
                raise ValueError("A tile must be a finite 2-D array")
            if limit is None:
                limit = peak(values)
            norm = np.clip(values / limit, -1, 1) if limit else np.zeros_like(values)
            rgb = PALETTE[np.rint((1 + norm) * 127).astype("u1")]
            field = Image.fromarray(np.flipud(rgb).copy()).resize(
                (tile, tile), Image.Resampling.NEAREST
            )
            x = label + j * col
            im.paste(field, (x, y))
            pen.rectangle((x - 1, y - 1, x + tile, y + tile), outline="#b8c2c7")
            pen.text(
                (x, y + tile + 3),
                "zero" if limit == 0 else f"±{limit:.4g}",
                font=small,
                fill="#314752",
            )
    y = im.height - 30
    for k, colour in enumerate(PALETTE):
        pen.line((label + k, y, label + k, y + 7), fill=tuple(colour))
    pen.text((label, y + 8), "− limit", font=small, fill="#29404a")
    pen.text((label + 123, y + 8), "0", font=small, fill="#29404a")
    pen.text((label + 220, y + 8), "+ limit", font=small, fill="#29404a")
    pen.text(
        (label + 287, y),
        "Symmetric linear colour. Tile labels give the limit in that array's units.",
        font=font,
        fill="#384b55",
    )
    return im


def add(pdf, image):
    w, h = image.size
    fig = plt.figure(figsize=(w / 108, h / 108))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image, interpolation="none", aspect="auto")
    ax.axis("off")
    pdf.savefig(fig, dpi=108)
    plt.close(fig)
