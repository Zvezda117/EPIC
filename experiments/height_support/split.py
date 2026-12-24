"""Move the remaining height phase from the aperture to second-order readout."""

from support import run

if __name__ == "__main__":
    run(
        "split.csv",
        [(7, p) for p in ("true", 0.5, 0.6, "taylor", "quartic")],
        split=True,
    )
