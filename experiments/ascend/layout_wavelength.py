"""Factorial synthetic point-source controls using the published AAVS2 ENU survey."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/ascend"))
from dual_imager import covariance_sums, exact_response, fx_image, grid_response, moff
from epic_aperture import epic_grid_response, epic_texture_dim

C, LOW, HIGH, N, G, STEP = 299792458.0, 159375000.0, 1575420000.0, 8, 64, 1.0


def layouts(pos):
    xy = pos[:, :2]
    distance = np.linalg.norm(xy - xy.mean(axis=0), axis=-1)
    spread = [int(np.argmax(distance))]
    distances = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    for _ in range(N - 1):
        spread.append(int(np.argmax(distances[:, spread].min(axis=1))))
    return {
        "compact": np.argsort(distance, kind="stable")[:N],
        "spread": np.array(spread),
        "random": np.random.default_rng(9178).choice(len(pos), N, replace=False),
    }


def epic_admission(pos, hz):
    # Aperture matching here requires an untruncated stencil for each antenna.
    # Production can renormalize surviving taps, which changes the PSF.
    plane = pos[:, :2]
    xy = (plane - (plane.max(axis=0) + plane.min(axis=0)) / 2) * hz / (C * STEP) + G / 2
    half = 1  # support=2; x offsets (-1,0), y offsets (+1,0).
    gx = np.trunc(xy[:, 0, None] + np.array([-half, 0]))
    gy = np.trunc(xy[:, 1, None] + np.array([half, 0]))
    return np.all((gx >= 0) & (gx < G)) and np.all((gy >= 0) & (gy < G))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--atlas-dir", type=Path)
    args = parser.parse_args()
    if args.atlas_dir is not None:
        from atlas.validation_cases import save_case
    import torch_npu

    torch_npu.npu.set_device(args.device)
    torch_npu.npu.matmul.allow_hf32 = False

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device=args.device, dtype=torch.float32
        )

    pos = np.loadtxt(args.coordinates, usecols=(1, 2, 3))
    labels = np.loadtxt(args.coordinates, usecols=0, dtype=str)
    if pos.shape != (256, 3):
        raise ValueError("expected the full AAVS2 survey")
    axis = np.fft.fftshift(np.fft.fftfreq(G, STEP))
    l, m = np.meshgrid(axis, axis)
    target = G // 2 - 3, G // 2 + 4
    expected_peak = (
        N * (N - 1) * 1.25
    )  # X=1, Y=0.5i, no physical-antenna autocorrelations
    records = []
    for layout, slots in layouts(pos).items():
        for case, hz, scale in (
            ("low_fixed_m", LOW, 1.0),
            ("high_fixed_m", HIGH, 1.0),
            ("high_fixed_Dlambda", HIGH, LOW / HIGH),
        ):
            xyz = (pos[slots] - pos[slots].mean(axis=0)) * scale
            diameter = np.linalg.norm(xyz[None, :, :] - xyz[:, None, :], axis=2).max()
            a = exact_response(xyz, hz, l, m)
            src = a.reshape(G, G, N)[target].conj()
            samples = (
                np.exp(0.5j * np.pi * np.arange(8))[:, None, None]
                * src[None, :, None]
                * np.array([1.0, 0.5j])[None, None, :]
            ).astype(np.complex64)
            # Analytic dirty beam of one calibrated dual-pol point, including w.
            gold = (abs(a @ src) ** 2 - N).reshape(G, G) * 1.25
            if abs(gold[target] - expected_peak) > 1e-8:
                raise ValueError("analytic point-source normalization failed")
            r, i = tensor(samples.real), tensor(samples.imag)
            models = {}
            pairs = tensor(a.real), tensor(a.imag)
            fx = fx_image(covariance_sums(r, i) / len(samples), pairs, True)
            models["fx_3d"] = fx.reshape(G, G, 4)
            rejected = {}
            for method in ("moff_bilinear", "moff_epic"):
                if method == "moff_bilinear":
                    try:
                        ix, w, matched = grid_response(xyz, hz, G, STEP, l, m)
                    except ValueError as exc:
                        if str(exc) != "array footprint exceeds the aperture grid":
                            raise
                        rejected[method] = str(exc)
                        continue
                    correction = np.ones((G, G))
                else:
                    if not epic_admission(xyz, hz):
                        rejected[method] = (
                            "one or more physical antenna stencils crosses aperture boundary"
                        )
                        continue
                    ix, w, matched, correction = epic_grid_response(
                        xyz, hz, G, STEP, 2, epic_texture_dim(hz), 2
                    )
                plan = tensor(matched.real), tensor(matched.imag)
                image = moff(
                    r,
                    i,
                    torch.as_tensor(ix, device=args.device),
                    tensor(w),
                    plan,
                    G,
                    True,
                    None,
                    "asdsip",
                )
                models[method] = image.reshape(G, G, 4) * tensor(correction[:, :, None])
            metrics = {}
            for method, output in models.items():
                data = output.cpu().numpy().astype(float)
                intensity = data[:, :, :2].sum(axis=2)
                if args.atlas_dir is not None:
                    products = (
                        gold[:, :, None] / 1.25 * np.array([1.0, 0.25, 0.0, -0.5])
                    )
                    keep10 = np.hypot(l, m) <= np.sin(np.deg2rad(10.0))
                    keep25 = np.hypot(l, m) <= np.sin(np.deg2rad(25.0))
                    save_case(
                        args.atlas_dir / "layout",
                        f"{layout}-{case}-{method}",
                        data,
                        products,
                        axis,
                        keep25,
                        valid_10deg=keep10,
                        valid_25deg=keep25,
                        intensity_I=intensity,
                        reference_I=gold,
                        diff_I=intensity - gold,
                        rf_hz=hz,
                        enu_m=xyz,
                        selected_stations=slots,
                        source_xy_bins=[4, -3],
                        comparison="physical exact 3D point dirty beam",
                    )
                bias = float(intensity[target] / expected_peak - 1)
                fields = []
                for radius in (10.0, 25.0):
                    mask = np.hypot(l, m) <= np.sin(np.deg2rad(radius))
                    peak = np.unravel_index(
                        np.argmax(np.where(mask, intensity, -np.inf)), mask.shape
                    )
                    error = float(
                        np.linalg.norm((intensity - gold)[mask])
                        / np.linalg.norm(gold[mask])
                    )
                    miss = float(np.hypot(peak[0] - target[0], peak[1] - target[1]))
                    fields.append(
                        dict(
                            radius_deg=radius,
                            valid_pixels=int(mask.sum()),
                            peak_offset_xy_bins=[
                                int(peak[1] - G // 2),
                                int(peak[0] - G // 2),
                            ],
                            peak_error_pixels=miss,
                            psf_I_relative_l2=error,
                            max_abs_I_over_source_peak=float(
                                np.max(abs(intensity - gold)[mask]) / expected_peak
                            ),
                            within_assumed_limits=abs(bias) <= 0.05
                            and miss <= 1.0
                            and error <= 0.05,
                        )
                    )
                metrics[method] = dict(
                    admitted=True,
                    source_I=float(intensity[target]),
                    source_flux_bias=bias,
                    fields=fields,
                )
            metrics.update(
                {
                    name: dict(admitted=False, reason=reason)
                    for name, reason in rejected.items()
                }
            )
            records.append(
                dict(
                    layout=layout,
                    slots=slots.tolist(),
                    station_ids=labels[slots].tolist(),
                    condition=case,
                    rf_hz=hz,
                    metre_scale=scale,
                    max_baseline_m=float(diameter),
                    max_baseline_in_wavelengths=float(diameter * hz / C),
                    xy_span_grid_cells=(
                        np.ptp(xyz[:, :2], axis=0) * hz / (C * STEP)
                    ).tolist(),
                    methods=metrics,
                )
            )
    print(
        json.dumps(
            dict(
                device=args.device,
                kind="synthetic point on published AAVS2 station coordinates",
                coordinate_file=args.coordinates.name,
                coordinate_sha256=hashlib.sha256(
                    args.coordinates.read_bytes()
                ).hexdigest(),
                subarray_count=N,
                grid=G,
                spacing_lambda=STEP,
                point_xy_bins=[4, -3],
                point_lm=[4 / (G * STEP), -3 / (G * STEP)],
                sample_count=8,
                source_X_real_imag=[1, 0],
                source_Y_real_imag=[0, 0.5],
                remove_auto=True,
                exact_source_I=expected_peak,
                metric_domain="centred circular sky masks",
                thresholds=dict(
                    psf_relative_l2=0.05,
                    absolute_source_flux_fraction=0.05,
                    position_pixels=1.0,
                ),
                layout_rules=dict(
                    compact="8 nearest to all-ENU centroid in horizontal distance",
                    spread="first farthest from all-ENU centroid, then greedy maximin horizontal distance",
                    random="NumPy default_rng(9178), choice without replacement",
                ),
                gcf=dict(
                    support=2,
                    oversample=2,
                    effective_area_m2=25.0,
                    correction="upstream relative DC=1",
                    notes="fixed physical texture area; wavelength-matched scaling does not fix physical illumination",
                ),
                records=records,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
