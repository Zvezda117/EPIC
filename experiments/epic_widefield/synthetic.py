"""Synthetic wide-field trials on pinned LWA-SV and surveyed 9178 geometries."""

import argparse
import ast
import hashlib
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "src/python"),
    str(ROOT / "experiments/ascend"),
    str(ROOT / "experiments/ascend/field_study"),
]
from field_kernel import C, OFFSETS, Aperture, design, directions, exact_field
from weak_source_9178 import prepare
from models import PLANES, project, save_csv

HEADER = "69ec842d81e313abf00c394335d7f473bf6783d8066c0aa32994d042ff16801f"
GEOMETRY = "5557d8bedccaa8147cae4b13e24fb6f47bbc08d98ad7f7bbb5039c3f75dfbd6b"
LWA_HZ = 2000 * 196e6 / 8192


def pinned(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"need upstream 670d6da: {path}")
    return raw.decode()


def official(root, mode):
    h = pinned(root / "tests/gpu/include/lwasv_fixture.h", HEADER)

    def field(key):
        raw = re.search(rf"\b{key}\[\d+\] = \{{(.*?)\}};", h, re.S)[1].replace("f", "")
        return np.fromstring(raw, dtype=np.float32, sep=",")

    spacing = float(re.search(r"kDelta = (.*?);", h)[1])
    loc = field("kLoc" + mode).reshape(-1, 3)
    w = field("kW" + mode)
    enu = np.column_stack((loc[:, :2].astype(float) * spacing, w))
    used = field("kUsed").astype(bool)
    texture = field("kGcfTex").reshape(22, 22)
    return enu, used, spacing, loc, texture


def upstream(root, mode, lm):
    """Run just the two hashed upstream functions, supplying fixture w instead of LSL."""
    enu, used, s, loc, tex = official(root, mode)
    path = root / "src/python/epic_geometry.py"
    tree = ast.parse(pinned(path, GEOMETRY))
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"gridding_correction", "wproj_kernel_weights"}
    ]
    env = dict(
        np=np,
        SOL=C,
        CHAN_BW=196e6 / 8192,
        array_frame=lambda mode: (None, None, enu[:, 2]),
    )
    exec(compile(tree, str(path), "exec"), env)
    pos = (64 + loc.astype(float) * (LWA_HZ / C)).astype("f")
    cells = np.trunc(pos[:, None, :2] + OFFSETS.astype("f")).astype(int)
    np.testing.assert_array_equal(cells, np.floor(pos[:, None, :2]) + OFFSETS)
    if cells.min() < 0 or cells.max() >= 128:
        raise ValueError("clipped upstream cells")
    # CUDA GcfPixelIntegral: unsigned scale, clamped, linear unnormalized
    # texture read, 5 by 5 midpoint quadrature. Accumulation here is FP64.
    scale = int(np.float32(C) / np.float32(LWA_HZ) * np.float32(s) * 10)
    d = cells.astype("f") - pos[:, None, :2]

    def texel(delta):
        u = np.clip(np.abs(delta) * scale - 0.5, 0, 21)
        lo = np.floor(u).astype(int)
        return lo, np.minimum(21, lo + 1), np.rint((u - lo) * 256) / 256

    w = np.zeros((256, 25))
    for x in np.arange(5, dtype="f") * 0.2 + 0.1:
        a, b, t = texel(d[..., 0] + x)
        for y in np.arange(5, dtype="f") * 0.2 + 0.1:
            c, e, q = texel(d[..., 1] + y)
            w += (1 - q) * ((1 - t) * tex[c, a] + t * tex[c, b]) + q * (
                (1 - t) * tex[e, a] + t * tex[e, b]
            )
    w = (w / w.sum(1, keepdims=True)).astype("f")
    args = (w, pos, 2000, 1, 5, 128)
    corr = (
        env["gridding_correction"](*args, oversample=4)[0].astype(float)
        / (128 * 4) ** 4
    )
    wproj = env["wproj_kernel_weights"](*args, 1.056, mode.lower())[0]
    # The upstream simulated wave has positive phase. Map to FX's negative
    # voltage phase by conjugating complex weights and reflecting pixel axes.
    k = np.rint(lm * s * 128).astype(int)
    inv = np.sqrt(corr[-k[:, 0], -k[:, 1]])[:, None]
    origin = cells[:, 12]

    def response(weights):
        ap = Aperture(128, s, 45.0, 0.0, origin, weights)
        return ap.response(lm) * inv

    return {"upstream_real": response(w), "upstream_w": response(wproj.conj())}


def geometry(root):
    for mode in ("Plane", "Zenith"):
        enu, used, s, *_ = official(root, mode)
        yield (
            "LWA" + mode,
            enu,
            LWA_HZ,
            np.repeat(used[:, None], 2, axis=1),
            (128, s, 45.0),
            np.zeros(3),
        )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "survey.npz"
        prepare(path)
        with np.load(path) as z:
            pos = z["pos"]
            yield (
                "9178",
                pos,
                1.355e9,
                z["present"],
                (64, 32.0, 0.32),
                (pos.min(0) + pos.max(0)) / 2,
            )


def voltage(xyz, feeds, radius, seed):
    rng = np.random.default_rng(seed)

    def noise(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    # Four off-pixel sources spanning the disk, different polarization ratios.
    phi = np.deg2rad([11, 107, 198, 323])
    lm = (
        np.array([0.07, 0.42, 0.78, 0.98])[:, None]
        * np.sin(np.deg2rad(radius))
        * np.column_stack((np.cos(phi), np.sin(phi)))
    )
    ph = exact_field(xyz, lm).conj()
    x = noise((127, 4)) * np.array([1, 0.8, 0.55, 0.4])
    y = x * np.array([0.5 + 0.2j, -0.2 + 0.85j, 1.1 - 0.4j, 0.7 + 0.9j]) + 0.1 * noise(
        x.shape
    )
    v = np.stack((x @ ph, y @ ph), axis=-1)
    return ((v + 0.35 * noise(v.shape)) * feeds).astype("complex64")


def covariance(v):
    x, y = v.astype(complex).transpose(2, 0, 1)
    return np.stack([a.T @ b.conj() / len(v) for a, b in [(x, x), (y, y), (x, y)]])


def simulate(root, out, inputs):
    results = []
    inputs.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    for station, enu, hz, feeds, grid, origin in geometry(root):
        lm, _ = directions(*grid)
        xyz = (enu - origin) * (hz / C)
        response = exact_field(xyz, lm)
        active = feeds[:, 0]
        methods = upstream(root, station[3:], lm) if station.startswith("LWA") else {}
        for key, kw in [
            ("planar", dict(use_w=False)),
            ("flat", dict(taper=0)),
            ("joint", {}),
        ]:
            methods[key] = design(xyz, *grid, **kw).response(lm)
        data = []
        for seed in range(20261223, 20261231):
            v = voltage(xyz, feeds, grid[-1], seed)
            if not data:
                np.savez(
                    inputs / f"{station}.npz",
                    voltage=v[:, None],
                    enu_m=enu,
                    freq_hz=[hz],
                    origin=origin,
                    grid=grid,
                )
            cov = covariance(v)
            ref = project(response, cov)
            # Common translation may only change the phase of the electric field.
            np.testing.assert_allclose(
                project(exact_field(enu * (hz / C), lm), cov),
                ref,
                rtol=2e-10,
                atol=1e-8,
            )
            data.append((cov, ref))
        for key, a in methods.items():
            # Point-source power at its true pixel for all in-disk directions.
            gain = a[:, active] * response[:, active].conj()
            n = int(active.sum())
            bias = (abs(gain.sum(1)) ** 2 - (abs(gain) ** 2).sum(1)) / (n * (n - 1)) - 1
            for idx, (cov, ref) in enumerate(data):
                l2 = np.linalg.norm(project(a, cov) - ref, axis=0) / np.linalg.norm(
                    ref, axis=0
                )
                results.append(
                    dict(
                        station=station,
                        method=key,
                        seed=20261223 + idx,
                        x=n,
                        y=int(feeds[:, 1].sum()),
                        pixels=len(lm),
                        max_abs_point_bias=np.max(abs(bias)),
                        p95_abs_point_bias=np.percentile(abs(bias), 95),
                        **dict(zip(PLANES, l2)),
                        worst=max(l2),
                    )
                )
            print(
                station,
                key,
                n,
                len(lm),
                np.max(abs(bias)),
                max(r["worst"] for r in results[-8:]),
                flush=True,
            )
    save_csv(out / "synthetic.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path)
    args = p.parse_args()
    simulate(args.upstream, args.out, args.inputs)
