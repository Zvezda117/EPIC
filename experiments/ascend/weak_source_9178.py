"""Prepare surveyed 9178 coordinates, then stress-test synthetic weak-source recovery."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C, RF, SIZE, SPACING = 299792458.0, 1.355e9, 64, 32.0


def prepare(path):
    import yaml

    sys.path.insert(0, str(ROOT / "src/python"))
    from array_geometry import load_itrf_array, ordered_antenna_names

    full = yaml.safe_load((ROOT / "antenna_mapping_9178_full16.yaml").read_text())
    wiring = yaml.safe_load((ROOT / "antenna_mapping_9178.yaml").read_text())
    names = ordered_antenna_names(full["antenna_to_epic_index"])
    geometry = load_itrf_array(ROOT / "antenna_coordinates.csv", names)
    pos = geometry["positions_m"].copy()
    pos[10:] = pos[:10].mean(axis=0)  # upstream's padded-stand convention
    present = np.zeros((len(names), 2), dtype=bool)
    for terminal in wiring["terminal_mapping"].values():
        for index in ("pol0", "pol1"):
            p = ("H", "V").index(terminal[index + "_polarization"])
            present[names.index(terminal[index]), p] = True
    with path.open("xb") as stream:
        np.savez(
            stream,
            pos=pos,
            present=present,
            names=np.array(names),
            survey_sha256=geometry["coordinate_sha256"],
        )


def run(path, device, atlas_dir=None):
    if atlas_dir is not None:
        from atlas.validation_cases import save_case
    import torch

    if device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(device)
        torch_npu.npu.matmul.allow_hf32 = False
    sys.path.insert(0, str(ROOT / "src/ascend"))
    from dual_imager import (
        covariance_sums,
        fx_image,
        moff,
        exact_response,
        oracle,
        butterfly_plan,
    )
    from epic_aperture import epic_grid_response, epic_texture_dim

    with np.load(path, allow_pickle=False) as data:
        pos, present, names, sha = [
            data[k] for k in ("pos", "present", "names", "survey_sha256")
        ]
    assert present.sum(axis=0).tolist() == [5, 7] and np.sum(present.all(axis=1)) == 2

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device=device, dtype=torch.float32
        )

    axis = np.fft.fftshift(np.fft.fftfreq(SIZE, SPACING))
    l, m = np.meshgrid(axis, axis)
    exact = exact_response(pos, RF, l, m)
    ix, w, approx, corr = epic_grid_response(
        pos, RF, SIZE, SPACING, 2, epic_texture_dim(RF), 2
    )
    idx, weight = torch.as_tensor(ix, device=device), tensor(w)
    footprint = tensor(approx.real), tensor(approx.imag)
    steering = tensor(exact.real), tensor(exact.imag)
    power = tensor(corr[..., None])
    native = device.startswith("npu")
    plan = None if native else butterfly_plan(SIZE, device, torch.float32)

    def images(v):
        r, i = tensor(v.real), tensor(v.imag)
        cov = covariance_sums(r, i) / len(v)
        fx = fx_image(cov, steering, True).reshape(SIZE, SIZE, 4)
        mo = moff(
            r,
            i,
            idx,
            weight,
            footprint,
            SIZE,
            True,
            plan,
            "asdsip" if native else "butterfly",
        )
        return {
            "fx_3d": fx.cpu().numpy().astype(float),
            "moff_epic": (mo.reshape(SIZE, SIZE, 4) * power)
            .cpu()
            .numpy()
            .astype(float),
        }

    rng = np.random.default_rng(9178)
    t = np.arange(128)
    noise = (
        rng.standard_normal((128, len(pos), 2))
        + 1j * rng.standard_normal((128, len(pos), 2))
    ) / np.sqrt(2)
    bright = np.exp(1j * np.pi / 2 * (t % 4))
    base = ((noise + bright[:, None, None]) * present).astype(np.complex64)
    # A tiny known correlated component avoids dividing by an exactly zero XY.
    epsilon = 1e-4 * (1 + 0.5j)
    weak_x, weak_y = np.ones(len(t)), (-1.0) ** t + epsilon
    analytic = [
        0.2,
        0.42 * (1 + abs(epsilon) ** 2),
        0.33 * epsilon.real,
        -0.33 * epsilon.imag,
    ]
    records = []
    for length in (16, 128):
        base_images = images(base[:length])
        for radius, kx, ky in ((0.28, 6, -4), (0.70, 6, -4), (0.70, 18, -12)):
            target = SIZE // 2 + ky, SIZE // 2 + kx
            true_phase = exact.reshape(SIZE, SIZE, -1)[target].conj()
            weak = (
                0.1
                * np.stack((weak_x, weak_y), axis=1)[:, None, :]
                * true_phase[None, :, None]
                * present
            ).astype("F")
            plus, minus = images((base + weak)[:length]), images((base - weak)[:length])
            # Independent FP64 direct electric fields for a source-only image. The small, known
            # complex cross power is evaluated in absolute units for both integrations.
            sky = np.hypot(l, m) <= np.sin(np.deg2rad(radius))
            gold = np.zeros((SIZE, SIZE, 4))
            if atlas_dir is None:
                gold[sky] = oracle(weak[:length], exact[sky.ravel()], True)
            else:
                gold[:] = oracle(weak[:length], exact, True).reshape(SIZE, SIZE, 4)
            peak = float(gold[target][:2].sum())
            if not np.allclose(gold[target], analytic, rtol=1e-5, atol=1e-7):
                raise RuntimeError(f"wrong physical sky or H/V auto convention, {peak}")
            for name, off in base_images.items():
                sym = 0.5 * (plus[name] + minus[name]) - off
                one_sided = plus[name] - off
                if atlas_dir is not None:
                    key = f"{name}-T{length}-r{radius:.2f}-x{kx}-y{ky}"
                    save_case(
                        atlas_dir / "weak-9178",
                        key,
                        sym,
                        gold,
                        axis,
                        sky,
                        plus=plus[name],
                        minus=minus[name],
                        background=off,
                        single_on_minus_off=one_sided,
                        single_on_minus_off_minus_source_only=one_sided - gold,
                        rf_hz=RF,
                        source_xy_bins=[kx, ky],
                        field_radius_deg=radius,
                        enu_m=pos,
                        available_pols=present,
                        voltage_background=base[:length],
                        voltage_injection=weak[:length],
                        comparison="symmetric injection minus exact source-only fields; finite-sample on-off stored separately",
                    )
                intensity = sym[:, :, :2].sum(axis=-1)
                gold_i = gold[:, :, :2].sum(axis=-1)
                winner = np.unravel_index(
                    np.argmax(np.where(sky, intensity, -np.inf)), sky.shape
                )
                miss = float(np.hypot(winner[0] - target[0], winner[1] - target[1]))
                bias = float(intensity[target] / peak - 1)
                leakage = float(
                    np.max(
                        np.hypot(sym[sky, 2] - gold[sky, 2], sym[sky, 3] - gold[sky, 3])
                    )
                    / peak
                )
                difference = float(
                    np.linalg.norm(intensity[sky] - gold_i[sky])
                    / np.linalg.norm(gold_i[sky])
                )
                records.append(
                    dict(
                        method=name,
                        t=length,
                        field_radius_deg=radius,
                        source_xy_bins=[kx, ky],
                        source_lm=[float(l[target]), float(m[target])],
                        valid_pixels=int(sky.sum()),
                        analytic_source_XX_YY_ReXY_ImXY=analytic,
                        source_symmetric_XX_YY_ReXY_ImXY=sym[target].tolist(),
                        source_single_on_minus_off=one_sided[target].tolist(),
                        peak_error_pixels=miss,
                        weak_I_flux_bias_fraction=bias,
                        field_relative_l2_I=difference,
                        max_crosshand_residual_over_weak_peak_I=leakage,
                        within_assumed_limits=abs(bias) <= 0.05
                        and miss <= 1
                        and difference <= 0.05
                        and leakage <= 0.01,
                    )
                )
    # Calibrated mixed X/Y on exactly one physical stand: XX/YY and both complex
    # cross components must vanish after self subtraction, even off boresight.
    one = np.zeros_like(base[:16])
    ant = np.flatnonzero(present.all(axis=1))[0]
    one[:, ant, :] = [1 + 2j, 3 + 4j]
    only = images(one)
    if atlas_dir is not None:
        for name, im in only.items():
            save_case(
                atlas_dir / "weak-9178",
                name + "-single-physical-stand",
                im,
                np.zeros_like(im),
                axis,
                np.hypot(l, m) <= 1,
                rf_hz=RF,
                comparison="single physical stand analytically has zero cross-antenna products",
            )
    single = {
        name: np.max(abs(image), axis=(0, 1)).tolist() for name, image in only.items()
    }
    print(
        json.dumps(
            dict(
                device=device,
                kind="synthetic voltages on surveyed 9178 geometry",
                survey_sha256=str(sha),
                antenna_names=names.tolist(),
                h_slots=np.flatnonzero(present[:, 0]).tolist(),
                v_slots=np.flatnonzero(present[:, 1]).tolist(),
                grid=SIZE,
                spacing_lambda=SPACING,
                rf_hz=RF,
                noise_rms_per_active_voltage=1.0,
                boresight_voltage_amplitude=1.0,
                injected_voltage_amplitude=0.1,
                weak_power_per_active_pol=0.01,
                limit_flux_abs=0.05,
                limit_peak_pixels=1,
                limit_field_relative_l2=0.05,
                limit_xy_fraction=0.01,
                integration_units="synthetic snapshots; no assumed physical cadence",
                source_estimator="(image(base+weak)+image(base-weak))/2-image(base); shared noise",
                one_sided_estimator="image(base+weak)-image(base); finite-sample terms retained",
                single_stand=names[ant],
                single_stand_XX_YY_ReXY_ImXY_pure_self=[5.0, 25.0, 11.0, 2.0],
                single_stand_removed_full_grid_max_abs=single,
                records=records,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("prepare")
    gen.add_argument("geometry", type=Path)
    measure = sub.add_parser("measure")
    measure.add_argument("geometry", type=Path)
    measure.add_argument("--device", required=True)
    measure.add_argument("--atlas-dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.geometry)
    else:
        run(args.geometry, args.device, args.atlas_dir)
