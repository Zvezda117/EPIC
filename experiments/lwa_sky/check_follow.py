"""Verify the extended LWA1 TBN interval against the continuous first cut."""

import json
from pathlib import Path
import numpy as np
from decode_lwa import index, read, CLOCK, EPOCH, TICKS


def check(root):
    manifest = json.loads(Path(__file__).with_name("lwa_sources.json").read_text())
    prev, new = "lwa_continuous.tbn", "lwa_follow.tbn"
    p0, p1 = root / prev, root / new
    overlap = (
        manifest[prev]["offset"] + manifest[prev]["size"] - manifest[new]["offset"]
    )
    assert overlap > 0
    with p0.open("rb") as source, p1.open("rb") as target:
        source.seek(-overlap, 2)
        remaining = overlap
        while remaining:
            n = min(2**20, remaining)
            assert source.read(n) == target.read(n)
            remaining -= n
    ix0, ix1 = index(p0), index(p1)
    t0, t1 = ix1[2], ix1[2] + len(ix1[1]) * 512 * TICKS
    assert t0 <= (EPOCH + 131) * CLOCK and t1 >= (EPOCH + 140) * CLOCK
    first, blocks = read(p0, 131, indexed=ix0)
    same, other = read(p1, 131, indexed=ix1)
    for key in first:
        np.testing.assert_array_equal(first[key], same[key])
    frames = 0
    for u, v in zip(blocks, other, strict=True):
        np.testing.assert_array_equal(u, v)
        frames += u.shape[1]
    assert frames == 3125
    tags = []
    for i in range(132, 140):
        meta, _ = read(p1, i, indexed=ix1)
        assert meta["tag"] == (EPOCH + i) * CLOCK and meta["frames"] == 3125
        tags.append(meta["tag"])
    return dict(
        overlap_bytes=overlap,
        same_frames_131=frames,
        start_tag=t0,
        stop_tag=t1,
        window_tags=tags,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root), indent=2))
