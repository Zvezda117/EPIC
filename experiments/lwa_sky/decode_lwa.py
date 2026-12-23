"""Stream LWA1 LH011/36 TBN frames into 32-channel voltages in physical order."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CLOCK = 196_000_000
RATE = 100_000
TICKS = CLOCK // RATE
FFT = 32
C = 299_792_458.0
FEEDS = 520
EPOCH = 1_397_473_200  # 2014-04-14 11:00:00 UTC
PACKET = np.dtype(
    [
        ("sync", ">u4"),
        ("count", ">u4"),
        ("word", ">u4"),
        ("id", ">u2"),
        ("gain", ">u2"),
        ("tag", ">u8"),
        ("iq", "i1", (512, 2)),
    ]
)


def station(path, hz):
    """Parse SSMIF_131031, using LSL v3.0.7 defaults for omitted fields."""
    params = {}
    for row in path.read_text().splitlines():
        line = row.split("#")[0].strip()
        if line:
            key, value, *_ = line.split()
            params[key] = value
    if any(
        k.startswith(("RPD_ANT[", "ANT_STD[", "ANT_ORIE[", "FEE_ANT1[", "FEE_ANT2["))
        for k in params
    ):
        raise ValueError(
            "This loader requires the default cable, antenna and FEE order"
        )

    def column(name, default=None, n=FEEDS):
        return np.array(
            [float(params.get(f"{name}[{i}]", default)) for i in range(1, n + 1)]
        )

    enu = np.column_stack([column("STD_L" + k, n=260) for k in "XYZ"])
    keep = np.linalg.norm(enu[:, :2], axis=1) < 100
    mapping = np.array(
        [int(params[f"DP1_ANT[{b}][{k}]"]) for b in range(1, 27) for k in range(1, 21)]
    )
    np.testing.assert_array_equal(np.sort(mapping), np.arange(1, FEEDS + 1))
    digitizer = (mapping.argsort() + 1).reshape(-1, 2)
    good = (column("ANT_STAT", 3).reshape(-1, 2) == 3) & (
        column("FEE_STAT", 3, 260)[:, None] == 3
    )
    length = column("RPD_LENG") * column("RPD_STR")
    bulk = length / (C * column("RPD_VF", 83.0) / 100)
    disp = length * 0.01 * column("RPD_DD", 2.4) * 1e-9
    delay = bulk + disp / np.sqrt(hz[:, None] / column("RPD_FREF", 1e7))
    return dict(
        enu=enu[keep],
        valid=good[keep],
        stand=np.flatnonzero(keep) + 1,
        digitizer=digitizer[keep],
        delay=delay.reshape(len(hz), -1, 2)[:, keep],
        location=np.array([float(params[k]) for k in ("GEO_N", "GEO_E", "GEO_EL")]),
    )


def index(path):
    """Identify contiguous complete frames, dropping fragmentary edges."""
    path = Path(path)
    with path.open("rb") as f:
        off = f.read(PACKET.itemsize + 3).find(bytes.fromhex("dec0de5c"))
    if off < 0:
        raise ValueError("No TBN packet")
    n = (path.stat().st_size - off) // PACKET.itemsize
    p = np.memmap(path, dtype=PACKET, mode="r", shape=(n,), offset=off)
    if not (
        np.all(p["sync"] == 0xDEC0DE5C)
        and np.all(p["word"] == 1210698752)
        and np.all(p["gain"] == 20)
        and np.all((p["id"] >= 1) & (p["id"] <= FEEDS))
    ):
        raise ValueError("Unexpected format, tuning or gain")
    tags, idx, count = np.unique(p["tag"], return_inverse=True, return_counts=True)
    rows = np.full((len(tags), FEEDS), -1, dtype="i4")
    rows[idx, p["id"] - 1] = np.arange(len(p))
    if np.count_nonzero(rows >= 0) != len(p):
        raise ValueError("Duplicate packet")
    complete = np.flatnonzero(count == FEEDS)
    rows, tags = rows[complete], tags[complete]
    if len(tags) == 0 or np.any(np.diff(tags) != 512 * TICKS) or np.any(rows < 0):
        raise ValueError("Incomplete packet span")
    return p, rows, int(tags[0])


def read(path, second=None, duration=1, *, ssmif=None, indexed=None):
    """Return metadata and a generator of [frequency, time, stand, pol] blocks.

    Set second to an integer offset from session start to cut an exact UTC window.
    With second=None the entire contiguous portion of the file is used.
    """
    p, rows, first = index(path) if indexed is None else indexed
    hz = int(p["word"][0]) * CLOCK / 2**32 + np.fft.fftshift(
        np.fft.fftfreq(FFT, 1 / RATE)
    )
    stat = station(ssmif or Path(path).with_name("SSMIF_131031.txt"), hz)
    start = first if second is None else (EPOCH + int(second)) * CLOCK
    count = len(rows) * 512 if second is None else int(duration) * RATE
    a, rem = divmod(start - first, TICKS)
    if rem or a < 0 or a + count > len(rows) * 512 or count % FFT or count <= 0:
        raise ValueError(f"Time window outside stream: {first}, {a}, {count}, {rem}")
    stat.update(
        hz=hz,
        tag=start,
        frames=count // FFT,
        utc=(start + (count - 1) * TICKS // 2) / CLOCK,
    )
    ids = stat["digitizer"] - 1
    factor = np.exp(2j * np.pi * hz[:, None, None] * stat["delay"]) * stat["valid"]

    def blocks():
        for i in range(a, a + count, 4096):
            b = min(i + 4096, a + count)
            iq = p["iq"][rows[i // 512 : (b + 511) // 512][:, ids]]
            data = iq[..., 0].astype("c8")
            data.imag = iq[..., 1]
            x = data.transpose(0, 3, 1, 2).reshape(-1, *ids.shape)[
                i % 512 : i % 512 + b - i
            ]
            fft = np.fft.fft(x.reshape(-1, FFT, *ids.shape), axis=1, norm="ortho")
            fft = np.fft.fftshift(fft, axes=1).swapaxes(0, 1)
            yield np.multiply(fft, factor[:, None], dtype="c8")

    return stat, blocks()


def check(path, second):
    meta, blocks = read(path, second)
    power = np.zeros(FFT)
    v = np.empty((1, meta["frames"], 255, 2), dtype="c8")
    pos = 0
    for block in blocks:
        n = block.shape[1]
        v[0, pos : pos + n] = block[24]
        pos += n
        power += np.sum(abs(block) ** 2, axis=(1, 2, 3), dtype="f8")
    power /= v.size
    np.savez(path.with_suffix(".npz"), v=v, channel=24, **meta)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(
        file=path.name,
        sha256=sha,
        utc=datetime.fromtimestamp(meta["utc"], timezone.utc).isoformat(),
        tag=meta["tag"],
        frames=pos,
        good=meta["valid"].sum(0).tolist(),
        power=power.round(3).tolist(),
    )
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tbn", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.tbn:
        label = path.stem.split("_")[-1]
        check(path, 120 if label == "continuous" else int(label))
