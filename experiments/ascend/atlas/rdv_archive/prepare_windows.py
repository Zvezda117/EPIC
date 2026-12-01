"""Validate recorder frame times and serialize the released DiFX delay and clock model."""

import argparse
import json
from pathlib import Path
import re
import numpy as np

from fetch_stations import STATIONS


def field(contents, name):
    return re.search(r"^" + re.escape(name) + r": *([^\n]+)", contents, re.M)[1].strip()


def inspect_header(path, kind):
    words = np.memmap(path, "<u4", mode="r")
    width = 20160 if kind else 20000
    sync = int(
        np.flatnonzero(
            np.convolve(
                (words[:512] == 0xFFFFFFFF).astype(int), np.ones(32, int), "valid"
            )
            == 32
        )[0]
    )
    # The VLBA auxiliary header precedes the sync word; Mark4 sync is word 64 of the logical frame.
    offset = sync if kind else sync - 64
    if offset < 0:
        raise ValueError(f"Bad sync {path}")
    nheaders = (len(words) - sync - 96) // width + 1
    hdr = words[np.arange(nheaders)[:, None] * width + sync + np.arange(96)]
    if not kind:
        # MKIV second 32-bit header word, USB validation bit 20 and status bits 15..12, 9, 8, across all tracks.
        flags = words[
            offset
            + np.arange(nheaders)[:, None] * width
            + 63
            - np.array([20, 15, 14, 13, 12, 9, 8])
        ]
        if np.any(flags):
            raise ValueError(f"Mark4 timing, communication or sequence error: {path}")
    if np.any(hdr[:, :32] != 0xFFFFFFFF):
        raise ValueError(f"Sync break: {path}")
    n = 48 if kind else 52
    bits = hdr[:, 32 : 32 + n]
    if np.any((bits != 0) & (bits != 0xFFFFFFFF)):
        raise ValueError(f"Timestamp tracks disagree: {path}")
    digits = (bits != 0).reshape(nheaders, -1, 4) @ np.array([8, 4, 2, 1])
    if np.any(digits > 9):
        raise ValueError(f"Bad BCD {path}")

    def dec(lo, hi):
        return digits[:, lo:hi] @ 10 ** np.arange(hi - lo - 1, -1, -1)

    if kind:
        if np.any(dec(0, 3) != 656):
            raise ValueError("VLBA MJD rollover")
        ticks = dec(3, 8) * 10000 + dec(8, 12)
    else:
        if np.any(dec(0, 4) != 8191):
            raise ValueError("Mark4 year/day mismatch")
        ticks = (3600 * dec(4, 6) + 60 * dec(6, 8) + dec(8, 10)) * 10000 + 10 * dec(
            10, 13
        )
    if np.any(np.diff(ticks) != 50) or ticks[0] != 750150000:
        raise ValueError(f"Noncontiguous time tags: {path}")
    return (
        offset,
        ticks[0] / 10000,
        dict(
            frame_headers=nheaders,
            word_offset=offset,
            first_header_sod=ticks[0] / 10000,
            last_header_sod=ticks[-1] / 10000,
            recorded_RF_duration_s=(len(words) / width) * 0.005,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["reference", "cache", "metadata"]:
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--prefix",
        action="store_true",
        help="check local prefixes for overlap regression",
    )
    parser.add_argument("--headers", type=Path)
    a = parser.parse_args()
    inp = (a.reference / "reference_1.input").read_text()
    im = (a.reference / "reference_1.im").read_text().split("SCAN 0 POLY 1 MJD:")[1]
    if int(field(im, "SCAN 0 POLY 1 SEC")) != 75000:
        raise ValueError("unexpected delay epoch")
    vex = (a.reference / "rdv70.vex").read_text()
    for b in range(8):
        expected = [2 + 8 * (b % 4) + (b // 4) + 2 * i for i in range(4)]
        record = re.search(
            r"fanout_def\s*=\s*A\s*:\s*&CH%02d\s*:\s*sign\s*:\s*1\s*:\s*([^;]+)"
            % (b + 1),
            vex,
        )
        if not record or [int(x) for x in record[1].split(":")] != expected:
            raise ValueError(f"Unexpected VEX track assignment IF {b}")
    lines = [" ".join(field(inp, f"FREQ (MHZ) {b}") for b in range(8))]
    headers = {}
    for i, (name, (_, length, fmt)) in enumerate(STATIONS.items()):
        path = a.cache / (
            f"prefix_{name}" if a.prefix else f"RDV70-{name}-00205015.{fmt}"
        )
        if not a.prefix and path.stat().st_size != length:
            raise ValueError(f"Truncated: {path}")
        if field(inp, f"TELESCOPE NAME {i}") != name:
            raise ValueError("Wrong telescope order")
        kind = int(fmt == "vlba")
        offset, epoch, headers[name] = inspect_header(path, kind)
        lines.append(
            " ".join(
                [
                    str(path.resolve()),
                    str(kind),
                    str(offset),
                    str(epoch),
                    field(im, f"SRC 0 ANT {i} DELAY (us)"),
                    field(inp, f"CLOCK COEFF {i}/0"),
                    field(inp, f"CLOCK COEFF {i}/1"),
                    str((54656 - float(field(inp, f"CLOCK REF MJD {i}"))) * 86400),
                ]
            )
        )
    a.metadata.write_text("\n".join(lines) + "\n")
    if a.headers:
        a.headers.write_text(json.dumps(headers, indent=2) + "\n")


if __name__ == "__main__":
    main()
