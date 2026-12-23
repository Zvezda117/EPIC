"""New five-source scenes. Save large intermediate maps outside version control."""
# ruff: noqa: E402

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
sys.path[:0] = [
    str(EX / d) for d in ("catalog_search", "power_domain", "ascend_rank", "lwa_sky")
]
from peak_search import Field, draw, moments
from sky import targets, exact_field, C
from physical_weights import highpass, eigenfields, power_weight
from fit import fit

NAMES = ("A16", "A12", "A31", "LWA1", "EDA23")
WEIGHTS = ("uniform", "exact", "fit8", "fit16")
SEED = 9150731
COUNT = 64
FILES = {
    "inputs/aavs2-all-32.npz": "d96258dc4dd22edd7c01d8677cd01fcf145083c402a08557cccd6e2103f5169c",
    "inputs/aavs2-tail.npz": "7829253e2d8c8b6206f83cd45fd04ab580f93ac88f44deedee0cfc769de98f98",
    "lwa/lwa_1800.tbn": "49bef2cae5bca5daf8b4074567e9819af800f677b1b77a9d5bbe8f3c4dd353cc",
    "lwa/SSMIF_131031.txt": "f00c56ba6a835c61eb34285252f3e685531865706b9855f8ede56c4cac6c8b2a",
    "eda23.npz": "3fc90326770cd24e755d3cf38f05b86614c80d2e506a84bce7e0529bd36e78f3",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def backgrounds(root):
    for key, value in FILES.items():
        if digest(root / key) != value:
            raise ValueError("unexpected input", key)
    t0 = json.loads((root / "inputs/reference.json").read_text())["start_unix"]
    sun0 = targets(t0 + (4100 * 32 - 1) * 0.54e-6)[0]
    sun1 = targets(t0 + (2 * 4100 * 32 + 4092 * 32 - 1) * 0.54e-6)[0]
    with (
        np.load(root / "inputs/aavs2-all-32.npz") as p,
        np.load(root / "inputs/aavs2-tail.npz") as q,
    ):
        np.testing.assert_array_equal(p["enu_m"], q["enu_m"])
        np.testing.assert_array_equal(p["freq_hz"], q["freq_hz"])
        ref, test = p["voltage"], q["voltage"]
        for ch in (16, 12, 31):
            enu = p["enu_m"]
            xyz = (enu - enu.mean(0)) * p["freq_hz"][ch] / C
            yield (
                f"A{ch}",
                sun1[None],
                [(xyz, test[:, ch], ref[:, ch], None, sun1, sun0)],
            )
        del ref, test
    import north

    info, voltage = north.channels(root / "lwa/lwa_1800.tbn", 1800)
    channels = []
    for ch, x in zip(north.BANDS, voltage):
        xyz = north.coords(info["enu"], info["hz"][ch])
        v = north.zenith(x, xyz)
        channels.append((xyz, v[1562:], v[:1562], None, None, None))
    yield "LWA1", north.targets(info["utc"]), channels
    with np.load(root / "eda23.npz") as z:
        yield (
            "EDA23",
            z["sun"][None],
            [(z["xyz"], None, None, z["cov"], z["sun"], None)],
        )


def covariance(x):
    x = np.ascontiguousarray(x, dtype=complex)
    return x.T @ x.conj() / len(x)


def residual(mats, xyz, sun, active):
    """Re-estimate each solar coefficient on the full set of valid cross pairs."""
    out = mats.copy()
    idx = np.arange(len(xyz))
    out[:, idx, idx] = 0
    if sun is not None:
        beam = exact_field(xyz, sun[None])[0] * active
        n = active.sum()
        alpha = np.maximum(
            0, (np.einsum("si,i->s", out @ beam.conj(), beam)).real / (n * (n - 1))
        )
        out -= alpha[:, None, None] * np.outer(beam.conj(), beam)
        out[:, idx, idx] = 0
    return out


def basis(xyz):
    w = highpass(xyz, 5)
    eig, _ = eigenfields(w, 16)
    return np.stack(
        [1 - np.eye(len(w)), w, *[power_weight(*fit(w, eig[1:k])[:2]) for k in (8, 16)]]
    )


def scene_pairs(channel, src, power, rng, band):
    """Return complex upper triangles and an independently synthesized first scene."""
    xyz, v, ref, cov, sun, sun_ref = channel
    i, j = np.triu_indices(len(xyz), 1)
    weights = basis(xyz)
    tri = weights[:, i, j]
    upper = np.zeros((len(weights), len(src) + 2, len(i)), complex)
    verify = np.zeros_like(weights, dtype=complex)
    gain = 0
    beam = exact_field(xyz, src.reshape(-1, 2)).conj().reshape(*power.shape, -1)
    for h in range(2):
        stream = 3 + 2 * band + h
        if v is not None:
            x = np.asarray(v[:, :, h], complex)
            c, u, q = moments(x, power.shape, rng(stream))
        else:
            c = cov[h]
        active = c.diagonal().real > 0
        n = active.sum()
        npairs = n * (n - 1)
        gain += npairs
        b = beam * active * np.sqrt(power)[..., None]
        if v is not None:
            d = u + 0.5 * q.swapaxes(1, 2) @ b
            term = b.swapaxes(1, 2) @ d.conj()
            scene = c + term + term.conj().swapaxes(1, 2)
            # Direct time samples for independent verification. All test windows
            # fit into the first 4096-row block used by moments().
            z = rng(stream).standard_normal((len(x), *power.shape, 2))
            wave = (z[:, 0, :, 0] + 1j * z[:, 0, :, 1]) / np.sqrt(2)
            direct = covariance(x + wave @ b[0])
            early = covariance(ref[:, :, h])
            np.testing.assert_array_equal(early.diagonal().real > 0, active)
        else:
            scene = c + b.swapaxes(1, 2) @ b.conj()
            direct = c + sum(np.outer(y, y.conj()) for y in b[0])
            early = np.zeros_like(c)
        np.testing.assert_allclose(scene[0], direct, atol=1e-10, rtol=1e-11)
        maps = np.concatenate([c[None], early[None], scene])
        maps = residual(maps, xyz, sun, active)
        maps[1] = residual(early[None], xyz, sun_ref, active)[0]
        scales = npairs / (2 * tri[:, active[i] & active[j]].sum(1))
        upper += 2 * (tri * scales[:, None])[:, None] * maps[:, i, j]
        verify += (
            weights
            * scales[:, None, None]
            * residual(direct[None], xyz, sun, active)[0]
        )
    return upper / gain, verify / gain


def scale_image(channel, lm):
    xyz, v, _, cov, sun, _ = channel
    a = exact_field(xyz, lm)
    total = 0
    cross = np.zeros((len(xyz), len(xyz)), complex)
    for h in range(2):
        c = cov[h] if v is None else covariance(v[:, :, h])
        active = c.diagonal().real > 0
        n = active.sum()
        total += n * (n - 1)
        cross += residual(c[None], xyz, sun, active)[0]
    return np.einsum("pi,pi->p", a @ cross, a.conj()).real / total


def project(upper, xyz, lm):
    """FP64, many trials sharing one block of pair steering vectors."""
    i, j = np.triu_indices(len(xyz), 1)
    packed = np.ascontiguousarray(upper.conj()).view(float).reshape(-1, 2 * len(i))
    a = exact_field(xyz, lm)
    out = np.empty((*upper.shape[:2], len(a)))
    for first in range(0, len(a), 192):
        block = a[first : first + 192].T.copy()
        steer = (block[i] * block[j].conj()).T.copy().view(float)
        out[:, :, first : first + len(steer)] = (packed @ steer.T).reshape(
            *upper.shape[:2], -1
        )
    return out, a


def generate(root):
    out = root / "candidates"
    out.mkdir(exist_ok=True)
    for number, (name, avoid, channels) in enumerate(backgrounds(root)):
        assert name == NAMES[number]

        def rng(stream):
            return np.random.default_rng([SEED, number, stream])

        grid = Field(avoid)
        source, levels = draw(avoid, COUNT, rng(0))
        base = np.mean([scale_image(row, grid.lm) for row in channels], axis=0)
        scale = grid.scale(base, rng(1))
        assembled = []
        blocks = []
        start = time.perf_counter()
        print("start", name, len(grid.lm), scale, flush=True)
        check = []
        for band, row in enumerate(channels):
            upper, verify = scene_pairs(row, source, levels * scale, rng, band)
            blocks.append(upper[1].copy())
            cube, a = project(upper, row[0], grid.lm)
            sample = np.arange(0, len(a), 97)
            ref = np.array(
                [
                    np.einsum("pi,pi->p", a[sample] @ m, a[sample].conj()).real
                    for m in verify
                ]
            )
            diff = np.linalg.norm(ref - cube[:, 2, sample], axis=1) / np.linalg.norm(
                ref, axis=1
            )
            if not diff.max() < 1e-10:
                raise ValueError("projection mismatch", diff)
            check.extend(diff.tolist())
            assembled.append(cube)
            del upper, a
        images = np.mean(assembled, axis=0)
        np.testing.assert_allclose(images[0, 0], base, atol=scale * 1e-10, rtol=1e-10)
        np.savez(
            out / (name + ".npz"),
            lm=grid.lm,
            images=images,
            src=source,
            levels=levels,
            scale=scale,
            avoid=avoid,
            pairs=blocks,
            xyz=[r[0] for r in channels],
            protocol=digest(HERE / "PROTOCOL.md"),
            check=check,
        )
        print("done", name, time.perf_counter() - start, max(check), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    generate(p.parse_args().root)
