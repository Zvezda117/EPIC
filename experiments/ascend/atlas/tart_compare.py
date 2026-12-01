"""Full-array TART comparisons. Save device, reference and signed residual, including off-disk values."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/ascend"))
from dual_imager import grid_response, oracle
from epic_aperture import epic_grid_response, epic_texture_dim

PLANES = ("XX", "YY", "ReXY", "ImXY")
BACKENDS = ("fx_3d", "moff", "fx_matched")
C = 299792458.0


def metrics(ref, obs):
    d = (obs - ref).ravel()
    nr = np.linalg.norm(ref.ravel())
    nd = np.linalg.norm(d)
    return (
        len(d),
        float(np.abs(d).max()),
        float(nd / np.sqrt(len(d))),
        float(nd / nr) if nr else None,
    )


def compare_record(f, label, path, v, enu, frequencies, rows, metadata):
    with np.load(path) as raw:
        measured = {k: raw[k] for k in raw.files}
    nch = v.shape[1]
    assert v.shape[-2:] == (24, 2) and not np.any(v[..., 1])
    axis = np.fft.fftshift(np.fft.fftfreq(64, 0.5))
    l, m = np.meshgrid(axis, axis)
    visible = l * l + m * m <= 1
    np.testing.assert_array_equal(measured["direction_cosine_axis"], axis)
    np.testing.assert_array_equal(measured["valid_sky"], visible)
    np.testing.assert_array_equal(measured["freq_hz"], frequencies)
    np.testing.assert_array_equal(measured["products"], PLANES)
    assert measured["spacing_lambda"] == 0.5 and measured["remove_auto"]
    group = f.create_group(label)
    group.attrs.update(
        frames=v.shape[0], aperture=str(measured.get("aperture", "bilinear"))
    )
    # This preserves every output key, including flags, settings and coordinate arrays.
    for k, a in measured.items():
        sub = group.require_group("device")
        if a.dtype.kind == "U":
            sub.create_dataset(k, data=a.astype(h5py.string_dtype("utf-8")))
        elif a.ndim:
            sub.create_dataset(k, data=a, compression="gzip", shuffle=True)
        else:
            sub[k] = a
        metadata.append(
            dict(case=label, output=k, shape=str(a.shape), dtype=str(a.dtype))
        )
    for prefix in ["reference", "residual"]:
        sg = group.create_group(prefix)
        for name in BACKENDS:
            sg.create_dataset(
                name,
                (nch, 64, 64, 4),
                dtype="f8",
                chunks=(1, 64, 64, 4),
                compression="gzip",
                shuffle=True,
            )
        sg.create_dataset(
            "R_pre_mask_XX_YY_XY",
            (nch, 3, 24, 24),
            dtype="c16",
            compression="gzip",
            shuffle=True,
        )
        if "power_correction" in measured:
            sg.create_dataset(
                "power_correction",
                (nch, 64, 64),
                dtype="f8",
                compression="gzip",
                shuffle=True,
            )
    group["enu_m"] = enu
    group["model_difference"] = group.create_dataset(
        "moff_minus_ideal",
        data=measured["moff"].astype("f8") - measured["fx_3d"],
        compression="gzip",
        shuffle=True,
    )
    for ch, hz in enumerate(frequencies):
        x = v[:, ch, :, 0].astype(np.complex128)
        r = x.T @ x.conj() / len(x)
        r3 = np.zeros((3, 24, 24), dtype="c16")
        r3[0] = r
        nr = measured["R_pre_mask_XX_YY_XY"][ch]
        group["reference/R_pre_mask_XX_YY_XY"][ch] = r3
        group["residual/R_pre_mask_XX_YY_XY"][ch] = nr - r3
        for p, hand in enumerate(("XX", "YY", "XY")):
            rows.append(
                (label, ch, hz, "R", hand, "all antenna pairs", *metrics(r3[p], nr[p]))
            )
        r[np.diag_indices(24)] = 0
        # Independent metre baseline -> FP64 sky phase referenced to the zenith.
        dirs = np.column_stack(
            (
                l.ravel(),
                m.ravel(),
                np.sqrt(np.maximum(0, 1 - l.ravel() ** 2 - m.ravel() ** 2)) - 1,
            )
        )
        ideal = np.exp(2j * np.pi * hz / C * (dirs @ enu.T))
        if group.attrs["aperture"] == "epic":
            _, _, a, corr = epic_grid_response(
                enu, hz, 64, 0.5, texture_dim=epic_texture_dim(frequencies[0])
            )
            actual_correction = measured["power_correction"][ch]
            group["reference/power_correction"][ch] = corr
            group["residual/power_correction"][ch] = actual_correction - corr
            np.testing.assert_allclose(actual_correction, corr, atol=1e-11, rtol=1e-10)
        else:
            _, _, a = grid_response(enu, hz, 64, 0.5, l, m)
            corr = np.ones((64, 64))

        def project(response):
            result = np.zeros((64, 64, 4))
            result[:, :, 0] = np.sum(
                (response @ r) * response.conj(), axis=1
            ).real.reshape(64, 64)
            return result

        refs = {"fx_3d": project(ideal), "moff": project(a) * corr[..., None]}
        refs["fx_matched"] = refs["moff"]
        for k in BACKENDS:
            ref = refs[k]
            obs = measured[k][ch]
            group["reference/" + k][ch] = ref
            group["residual/" + k][ch] = obs - ref
            assert not np.any(obs[..., 1:])
            for p, hand in enumerate(PLANES):
                for domain, mask in [
                    ("grid", np.ones_like(visible)),
                    ("horizon", visible),
                ]:
                    rows.append(
                        (
                            label,
                            ch,
                            hz,
                            k,
                            hand,
                            domain,
                            *metrics(ref[..., p][mask], obs[..., p][mask]),
                        )
                    )
            np.testing.assert_allclose(
                obs, ref, rtol=4e-5, atol=4e-5 * max(1, abs(ref).max())
            )
        np.testing.assert_allclose(nr, r3, rtol=4e-5, atol=4e-5 * max(1, abs(r3).max()))
        if nch == 1 or ch in (0, 256, 512):
            for k, response in [("fx_3d", ideal), ("moff", a)]:
                check = oracle(v[:, ch], response, True).reshape(64, 64, 4)
                if k == "moff":
                    check *= corr[..., None]
                np.testing.assert_allclose(check, refs[k], rtol=1e-9, atol=1e-8)
    print(label, nch, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--prior-image", type=Path, required=True)
    p.add_argument("--device-all", type=Path, required=True)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--tables", type=Path, required=True)
    args = p.parse_args()
    d = args.raw_dir
    args.tables.mkdir(parents=True, exist_ok=True)
    args.export.mkdir(parents=True, exist_ok=True)
    with np.load(d / "tart-all-513.npz") as z:
        full, enu, freq = (z[k] for k in ("voltage", "enu_m", "freq_hz"))
    with np.load(d / "ghana.npz") as z:
        np.testing.assert_array_equal(z["voltage"], full[:64, 256:257])
        np.testing.assert_array_equal(enu, z["enu_m"])
    rows = []
    meta = []
    with h5py.File(args.export / "tart-comparisons.h5", "w") as f:
        compare_record(f, "all_513", args.device_all, full, enu, freq, rows, meta)
        for key, path in [
            ("current_bilinear", d / "tart_final.npz"),
            ("previous_bilinear", args.prior_image),
            ("initial_bilinear", d / "tart_new.npz"),
            ("npu_epic", d / "tart-epic.npz"),
            ("cpu_epic", d / "ghana-epic-cpu.npz"),
        ]:
            compare_record(
                f, key, path, full[:64, 256:257], enu, freq[256:257], rows, meta
            )
        pairs = {
            "replay_minus_prior": ("current_bilinear", "previous_bilinear"),
            "final_minus_initial": ("current_bilinear", "initial_bilinear"),
            "npu_minus_cpu_epic": ("npu_epic", "cpu_epic"),
        }
        for k, (n, r) in pairs.items():
            g = f.create_group(k)
            g.attrs.update(left=n, right=r)
            for output in f[n + "/device"]:
                if output not in f[r + "/device"]:
                    g.attrs["added_" + output] = True
                    continue
                left = f[n + "/device/" + output][()]
                right = f[r + "/device/" + output][()]
                if np.asarray(left).dtype.kind in "fc":
                    delta = (
                        left.astype("c16" if np.iscomplexobj(left) else "f8") - right
                    )
                    g[output] = delta
                else:
                    np.testing.assert_array_equal(left, right)
    with (args.tables / "metrics.csv").open("w") as ff:
        w = csv.writer(ff)
        w.writerow(
            [
                "case",
                "channel",
                "rf_hz",
                "array",
                "plane",
                "domain",
                "elements",
                "max_abs",
                "rms",
                "relative_L2",
            ]
        )
        w.writerows(rows)
    with (args.tables / "output_inventory.csv").open("w") as ff:
        w = csv.DictWriter(ff, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print(len(rows), "comparisons")


if __name__ == "__main__":
    main()
