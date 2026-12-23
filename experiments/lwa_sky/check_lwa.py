"""Offline cross-checks on the released LWA1 TBN byte ranges."""

import argparse
import json
import struct
import tarfile
from pathlib import Path

import numpy as np
from decode_lwa import CLOCK, EPOCH, FFT, TICKS, index, read


def check(root):
    with tarfile.open(root / "LH011_0036.tgz") as archive:
        assert (
            b"[056761_000099453]"
            in archive.extractfile("LH011_0036_metadata.txt").read()
        )
        sdm = np.frombuffer(archive.extractfile("dynamic/sdm.dat").read(), dtype="<i4")
    # Session DP-format SDM. LSL v3.0.7 common/mcs.py defines nine aligned
    # 280-byte status structs, then FEE, RPD, SEP, ARB, DP1, DP2, DR and antenna.
    fee = 9 * 280 // 4
    ant = fee + 260 + 520 + 520 + 33 * 16 + 26 * 20 + 2 + 5
    static = {}
    for line in (root / "SSMIF_131031.txt").read_text().splitlines():
        tokens = line.partition("#")[0].split()
        if tokens:
            static[tokens[0]] = tokens[1]
    for name, offset, n in [("ANT_STAT", ant, 520), ("FEE_STAT", fee, 260)]:
        expected = [int(static.get(f"{name}[{i+1}]", 3)) for i in range(n)]
        np.testing.assert_array_equal(sdm[offset : offset + n], expected)
    path = root / "lwa_continuous.tbn"
    ix = index(path)
    p, rows, start = ix
    ss = root / "lwa_120.tbn"
    first_meta, first = read(ss, 120)
    meta, blocks = read(path, 120, indexed=ix)
    for key in meta:
        np.testing.assert_array_equal(meta[key], first_meta[key])
    for x, y in zip(first, blocks, strict=True):
        np.testing.assert_array_equal(x, y)
    m = {}
    for second in range(120, 132):
        info, _ = read(path, second, indexed=ix)
        assert info["frames"] == 3125
        assert info["tag"] == CLOCK * (EPOCH + second)
        m[second] = info["tag"]
    # Independent direct Fourier evaluation for physical stand 173, NS.
    # DP1_ANT[1][1] = 345. Parse the raw packet header and 32 I/Q pairs.
    which = int(np.flatnonzero(meta["stand"] == 173)[0])
    assert meta["digitizer"][which, 0] == 1 and meta["valid"][which, 0]
    sample = (meta["tag"] - start) // TICKS
    packet_number = int(rows[sample // 512, 0])
    with path.open("rb") as stream:
        stream.seek(p.offset + packet_number * 1048)
        record = stream.read(1048)
    sync, frame, word, digitizer, gain, tag = struct.unpack(">IIIHHQ", record[:24])
    assert (sync, word, digitizer, gain) == (0xDEC0DE5C, 1210698752, 1, 20)
    assert tag + sample % 512 * TICKS == meta["tag"]
    q = struct.unpack_from("64b", record, 24 + 2 * (sample % 512))
    x = np.array([complex(i, j) for i, j in zip(q[::2], q[1::2])])
    e = np.exp(
        -2j * np.pi / FFT * np.outer(np.arange(-16, 16), np.arange(FFT))
    ) / np.sqrt(FFT)
    v = (e @ x) * np.exp(2j * np.pi * meta["hz"] * meta["delay"][:, which, 0])
    obs = next(read(path, 120, indexed=ix)[1])[:, 0, which, 0]
    err = np.linalg.norm(v - obs) / np.linalg.norm(v)
    assert err < 1e-6
    return dict(
        complete_packets=rows.size,
        discarded_packets=len(p) - rows.size,
        start_tag=start,
        stop_tag=start + len(rows) * 512 * TICKS,
        first_second_matches_small_file=True,
        session_matches_static_antenna_and_fee_status=True,
        single_feed_dft_relative_l2=err,
        tags=m,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root), indent=2))
