"""Read the single-channel MIRIAD visibility template published with BLINK."""

from pathlib import Path
import struct

import numpy as np

NAME = "chan_204_20230205T034618"
NANTS = 256


def decode(folder):
    # MIRIAD visdata uses 8-byte alignment. Variable declarations set byte
    # lengths, value records update fields, and EOR emits the current state.
    names = [line.split() for line in (folder / "vartable").read_text().splitlines()]
    raw = (folder / "visdata").read_bytes()
    offset = 0
    lengths = {}
    state = {}
    records = []
    while offset < len(raw):
        number, op = raw[offset], raw[offset + 2]
        if op == 0:
            lengths[number] = struct.unpack_from(">I", raw, offset + 4)[0]
            offset += 8
        elif op == 1:
            kind, name = names[number]
            n = lengths[number]
            first = offset + (8 if kind == "d" else 4)
            if kind == "a":
                val = raw[first : first + n].decode("ascii")
            elif name == "corr":
                val = complex(*struct.unpack_from(">ff", raw, first))
            elif n > 8 or (kind == "r" and n > 4):
                val = np.frombuffer(
                    raw,
                    ">f8" if kind == "d" else ">f4",
                    n // (8 if kind == "d" else 4),
                    first,
                ).astype(float)
            else:
                val = struct.unpack_from(
                    ">" + {"r": "f", "d": "d", "i": "i"}[kind], raw, first
                )[0]
            state[name] = val
            offset = (first + n + 7) // 8 * 8
        elif op == 2:
            records.append(
                (
                    int(state["baseline"]),
                    state["pol"],
                    state["corr"],
                    state["time"],
                    state["coord"],
                )
            )
            offset += 8
        else:
            raise ValueError((number, op, offset))
    expected = NANTS * (NANTS + 1) // 2 * state["npol"]
    if len(records) != expected or state["nchan"] != 1 or state["nants"] != NANTS:
        raise ValueError((folder, len(records), expected))
    dtype = [
        ("base", "i4"),
        ("pol", "i4"),
        ("vis", "c16"),
        ("jd", "f8"),
        ("uvw", "f8", (len(state["coord"]),)),
    ]
    r = np.array(records, dtype=dtype)
    if not np.all(r["jd"] == state["time"]):
        raise ValueError("Inconsistent time")
    flags = np.fromfile(folder / "flags", dtype=">u4")
    if flags[0] != 2:
        raise ValueError("Bad flag header")
    k = np.arange(expected)
    good = ((flags[1 + k // 31] >> (k % 31)) & 1).astype(bool)
    extended = r["base"] >= 65536
    i, j = np.divmod(r["base"] - extended * 65536, np.where(extended, 2048, 256))
    return state, r, good, i - 1, j - 1
