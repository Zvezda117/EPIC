"""Blind cross-window candidate extraction with partial-duty voltage injections.

Run directly from experiments/transient_search or <data>/cuda-transients.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EX = (
    HERE.parent
    if (HERE.parent / "catalog_search").is_dir()
    else HERE.parents[1] / "EPIC/experiments"
)
sys.path[:0] = [str(EX / d) for d in ("catalog_search", "power_domain", "lwa_sky")]
from peak_search import Field, draw
from sky import C, targets, exact_field
from physical_weights import eigenfields, highpass, power_weight

SEED, COUNT = 9150731, 64
METHODS = ("uniform", "fit8", "exact", "fit16")
NAMES = ("A16", "A12", "A31", "LWA1")
# First case is the original test. Later entries vary one window at a time.
GATES = ((1, 4), (1, 1), (1, 2), (1, 3), (0, 1), (0, 2), (0, 3), (0, 4))
REF = "experiments/ascend_candidates/results"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(root):
    start = json.loads((root / "inputs/reference.json").read_text())["start_unix"]
    sun = [targets(start + (t * 32 - 1) * 0.54e-6)[0] for t in (4100, 2 * 4100 + 4092)]
    with np.load(root / "inputs/aavs2-all-32.npz") as h, np.load(
        root / "inputs/aavs2-tail.npz"
    ) as t:
        for key in ("enu_m", "freq_hz"):
            np.testing.assert_array_equal(h[key], t[key])
        enu = h["enu_m"]
        channels = (16, 12, 31)
        counts = [4100, 4092]
        front = h["voltage"][:, channels].copy()
        back = t["voltage"][:, channels].copy()
        assert [len(front), len(back)] == counts
        for j, ch in enumerate(channels):
            xyz = (enu - enu.mean(0)) * h["freq_hz"][ch] / C
            yield f"A{ch}", sun[1][None], [(xyz, (front[:, j], back[:, j]), sun)]
    del front, back
    import north

    info, v = north.channels(root / "archive-search/lwa_1800.tbn", 1800)
    bands = []
    for band, x in zip(north.BANDS, v):
        xyz = north.coords(info["enu"], info["hz"][band])
        y = north.zenith(x, xyz)
        assert len(y) == 3125
        bands.append((xyz, (y[:1562], y[1562:]), (None, None)))
    yield "LWA1", north.targets(info["utc"]), bands


def weights(xyz):
    from fit import fit

    w = highpass(xyz, 5)
    eig, _ = eigenfields(w, 16)
    eight, sixteen = [power_weight(*fit(w, eig[1:k])[:2]) for k in (8, 16)]
    return np.stack([1 - np.eye(len(w)), eight, w, sixteen])


def residual(c, xyz, sun, active):
    """Remove auto terms and fit a separate physical solar power per scene."""
    c = c.copy()
    ids = np.arange(len(xyz))
    c[..., ids, ids] = 0
    if sun is not None:
        a = exact_field(xyz, sun[None])[0] * active
        n = int(active.sum())
        amp = np.maximum(0.0, ((c @ a.conj()) * a).real.sum(-1) / (n * (n - 1)))
        c -= amp[..., None, None] * np.outer(a.conj(), a)
        c[..., ids, ids] = 0
    return c


def base_map(channel, grid):
    xyz, windows, sun = channel
    a = exact_field(xyz, grid.lm)
    norm = 0
    total = np.zeros((len(xyz), len(xyz)), complex)
    for hand in range(2):
        x = np.ascontiguousarray(windows[1][:, :, hand], complex)
        c = x.T @ x.conj() / len(x)
        active = np.diag(c).real > 0
        n = int(active.sum())
        total += residual(c, xyz, sun[1], active)
        norm += n * (n - 1)
    return ((a @ total) * a.conj()).real.sum(1) / norm


def duration(n, quarters):
    return (n * quarters + 2) // 4


def injected(x, c, wave, b, quarters):
    """Gate the voltage itself, preserving all finite-sample mixed terms."""
    n = duration(len(x), quarters)
    s = wave[-n:]
    cross = (s.reshape(n, -1).conj().T @ x[-n:]).reshape(b.shape) / len(x)
    auto = np.einsum("tji,tjk->jik", s, s.conj()) / len(x)
    d = cross + 0.5 * auto.swapaxes(1, 2) @ b
    t = b.swapaxes(1, 2) @ d.conj()
    updated = c + t + t.conj().swapaxes(1, 2)
    # Independent sample-by-sample synthesis for first scene in each case.
    y = x.copy()
    y[-n:] += s[:, 0] @ b[0]
    direct = y.T @ y.conj() / len(y)
    np.testing.assert_allclose(updated[0], direct, rtol=1e-10, atol=1e-10)
    return updated, direct


def maps(channel, grid, src, power, rng, band):
    xyz, windows, sun = channel
    w = weights(xyz)
    i, j = np.triu_indices(len(xyz), 1)
    tri = w[:, i, j]
    # Two empty windows plus the original experiment use all four weights.
    # For the other seven duty settings only uniform and fit8 are needed.
    nrows = 2 * len(w) + len(src) * (len(w) + 2 * (len(GATES) - 1))
    upper = np.zeros((nrows, len(i)), complex)
    steer = exact_field(xyz, src.reshape(-1, 2)).conj().reshape(*power.shape, -1)
    field = exact_field(xyz, grid.lm)
    test = field[::97]
    checks = {}
    norm = 0
    for hand in range(2):
        mask = None
        for side, v in enumerate(windows):
            x = np.ascontiguousarray(v[:, :, hand], complex)
            c = x.T @ x.conj() / len(x)
            active = np.diag(c).real > 0
            if side == 0:
                mask = active
                n = int(mask.sum())
                pairs = n * (n - 1)
                norm += pairs
                factor = pairs / (2 * tri[:, active[i] & active[j]].sum(1))
                ww = tri * factor[:, None]
            np.testing.assert_array_equal(active, mask)
            off = side * len(w)
            upper[off : off + len(w)] += ww * residual(c, xyz, sun[side], active)[i, j]
            b = steer * active * np.sqrt(power)[..., None]
            stream = 3 + 2 * band + hand + 10 * (1 - side)
            z = rng(stream).standard_normal((len(x), *power.shape, 2))
            wave = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2)
            off = 2 * len(w)
            for gate, (which, q) in enumerate(GATES):
                count = len(w) if not gate else 2
                if side == which:
                    obs, direct = injected(x, c, wave, b, q)
                    r = residual(obs, xyz, sun[side], active)[:, i, j]
                    exact = residual(direct, xyz, sun[side], active)
                    for m in range(count):
                        u = off + m * len(src)
                        upper[u : u + len(src)] += r * ww[m]
                        direct_map = ((test @ (exact * w[m])) * test.conj()).real.sum(
                            1
                        ) * factor[m]
                        checks[u] = checks.get(u, 0.0) + direct_map
                off += count * len(src)
            assert off == nrows
    # Two conjugate baselines per stored pair. Pack into a real BLAS product.
    upper *= 2 / norm
    np.conjugate(upper, out=upper)
    packed = upper.view(float)
    images = np.empty((nrows, len(field)))
    for start in range(0, len(field), 192):
        a = field[start : start + 192].T.copy()
        kernel = (a[i] * a[j].conj()).T.copy().view(float)
        images[:, start : start + len(kernel)] = packed @ kernel.T
    err = max(
        np.linalg.norm(images[u, ::97] - expected / norm)
        / np.linalg.norm(expected / norm)
        for u, expected in checks.items()
    )
    if not err < 1e-10 or not np.isfinite(images).all():
        raise ArithmeticError("direct projection", err)
    return images, err


def catalog(grid, images, scale, rng):
    """Return only blind candidate locations and scores, without truth access."""
    empty = images[:8].reshape(2, 4, -1)
    steps = [images[8 : 8 + COUNT * 4].reshape(4, COUNT, -1)]
    steps.extend(images[8 + COUNT * 4 :].reshape(len(GATES) - 1, 2, COUNT, -1))
    result = {}

    def record(key, cube):
        peaks = [grid.rank(x)["local"] for x in cube]
        result[key] = np.array([p["ix"] for p in peaks], np.int32)
        result[key + "_score"] = np.array([p["score"] for p in peaks])
        if result[key].shape != (len(cube), 10):
            raise ValueError("candidate count", key)

    for i, method in enumerate(METHODS):
        for mode, bg in [("static", empty[1, i]), ("diff", empty[1, i] - empty[0, i])]:
            key = mode + "_" + method
            record(key + "_null", bg[None])
            result[key + "_mad"] = grid.scale(bg, rng(1)) / scale
            if i < 2:
                use = range(len(GATES)) if mode == "diff" else range(4)
            else:
                use = range(1)
            for k in use:
                if mode == "static":
                    test = steps[k][i]
                elif k < 4:
                    test = steps[k][i] - empty[0, i]
                else:
                    test = steps[0][i] - steps[k][i]
                record(key + f"_{k}", test)
    return result


def run(root, ascend, out):
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ascend / "experiments/ascend_rank"))
    reference = json.loads((ascend / REF / "checks.json").read_text())
    if (reference["seed"], reference["scenes"]) != (SEED, COUNT):
        raise ValueError("unexpected reference")
    local = {
        "inputs/aavs2-all-32.npz": "60c4a744fa88edfe26b9fd1395b466384d29ce2fe6e87f614f7c6a096c63c24e",
        "inputs/aavs2-tail.npz": "bddeddd7b1fcb1a4e0897cfa4908e667c3b7827a4b6e585ae42328301be91f4d",
    }
    for f, expected in reference["files"].items():
        if f.startswith("eda"):
            continue
        if digest(root / f.replace("lwa/", "archive-search/")) not in (
            expected,
            local.get(f),
        ):
            raise ValueError("input mismatch", f)
    for number, (name, avoid, channels) in enumerate(inputs(root)):

        def rng(stream):
            return np.random.default_rng([SEED, number, stream])

        assert NAMES[number] == name
        grid = Field(avoid)
        src, levels = draw(avoid, COUNT, rng(0))
        base = np.mean([base_map(c, grid) for c in channels], axis=0)
        scale = grid.scale(base, rng(1))
        print(name, "S", scale, flush=True)
        np.testing.assert_allclose(
            scale, reference["backgrounds"][name]["scale"], rtol=1e-5, atol=0
        )
        total = 0.0
        errors = []
        for band, c in enumerate(channels):
            cube, err = maps(c, grid, src, levels * scale, rng, band)
            print(name, "band", band, "direct", err, flush=True)
            errors.append(err)
            total += cube
            del cube
        total /= len(channels)
        np.testing.assert_allclose(total[4], base, rtol=1e-10, atol=scale * 1e-10)
        results = catalog(grid, total, scale, rng)
        lens = [len(x) for x in channels[0][1]]
        np.savez_compressed(
            out / (name + ".npz"),
            src=src,
            levels=levels,
            scale=scale,
            avoid=avoid,
            lm=grid.lm,
            lengths=lens,
            errors=errors,
            protocol=digest(HERE / "PROTOCOL.md"),
            **results,
        )
        del total
        print(name, "saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ascend", type=Path)
    args = p.parse_args()
    run(args.root, args.ascend or args.root / "ascend24", args.out)
