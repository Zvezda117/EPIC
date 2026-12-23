"""Host-side phoenix table round-trip and continuous-direction power probes."""

import argparse
from pathlib import Path
import numpy as np

from synthetic import LWA_HZ, official, covariance
from field_phoenix import phoenix_tables
from field_kernel import C, design, directions, exact_field
from models import project, save_csv


def check(root, base, out):
    bridge = []
    for mode in ("Plane", "Zenith"):
        enu, _, s, loc, _ = official(root, mode)
        pos = (64 + loc.astype(float) * LWA_HZ / C).astype("f")
        weights, corr = phoenix_tables(pos[None], enu[:, 2], 2000, 128, 1.056)
        lm, _ = directions(128, s, 45.0)
        k = np.rint(lm * s * 128).astype(int)
        assert np.count_nonzero(corr) == len(lm)
        np.savez_compressed(
            base / f"phoenix-{mode}.npz",
            antpos_freq=pos[None],
            weights=weights,
            correction=corr,
        )
        with np.load(base / "inputs" / f"LWA{mode}.npz") as z:
            cov = covariance(z["voltage"][:, 0])
        xyz = enu * (LWA_HZ / C)
        target = project(exact_field(xyz, lm), cov)
        common = project(design(xyz, 128, s).response(lm), cov)
        for fmt in ("FP32", "FP16"):
            w = weights[0].astype(complex)
            if fmt == "FP16":
                w = w.real.astype("f2").astype(float) + 1j * w.imag.astype("f2").astype(
                    float
                )
            # Fill in upstream storage order and inverse-transform before
            # remapping sign, orientation, scale, and physical self pairs.
            buf = np.zeros((256, 128, 128), complex)
            for j in range(25):
                x = np.trunc(pos[:, 0] + np.float32(j % 5 - 2)).astype(int)
                y = np.trunc(pos[:, 1] + np.float32(2 - j // 5)).astype(int)
                buf[np.arange(256), y, x] = w[:, j]
            f = np.fft.ifft2(buf, norm="forward")[:, -k[:, 1], -k[:, 0]].T.conj()
            inv = np.sqrt(corr[0, -k[:, 0], -k[:, 1]].astype(float)) / 512**2
            got = project(f * inv[:, None], cov)

            def error(ref):
                return max(
                    np.linalg.norm(got - ref, axis=0) / np.linalg.norm(ref, axis=0)
                )

            bridge.append(
                dict(
                    mode=mode,
                    weights=fmt,
                    max_vs_portable=error(common),
                    max_vs_ideal=error(target),
                )
            )
            if fmt == "FP32" and not error(common) < 1e-4:
                raise ValueError("incorrect phoenix adapter")
    save_csv(out / "bridge.csv", bridge)
    print(bridge)


def angles(data, out):
    result = []
    for name, ch in (("tart-all-513", 256), ("aavs2-all-32", 16)):
        with np.load(data / (name + ".npz")) as z:
            enu = z["enu_m"]
            xyz = (enu - enu.mean(0)) * z["freq_hz"][ch] / C
            active = np.any(z["voltage"][:, ch, :, 0] != 0, axis=0)
        ap = design(xyz)
        n = int(active.sum())
        for radius in range(1, 46):
            phi = np.deg2rad(np.arange(360))
            lm = np.sin(np.deg2rad(radius)) * np.column_stack(
                (np.sin(phi), np.cos(phi))
            )
            z = (ap.response(lm) * exact_field(xyz, lm).conj())[:, active]
            bias = (abs(z.sum(1)) ** 2 - (abs(z) ** 2).sum(1)) / (n * (n - 1)) - 1
            worst = np.argmax(abs(bias))
            result.append(
                dict(
                    name=name,
                    ch=ch,
                    radius=radius,
                    power_correction=ap.inverse(lm)[0] ** 2,
                    worst_azimuth=worst,
                    worst_bias=bias[worst],
                    p95_abs=np.percentile(abs(bias), 95),
                )
            )
        print(name, max(abs(r["worst_bias"]) for r in result if r["name"] == name))
    save_csv(out / "point.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old_inputs", "base", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    check(a.base / "upstream", a.base, a.out)
    angles(a.old_inputs, a.out)
