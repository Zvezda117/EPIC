"""Paired full-array native FFT MOFF timings for dense and nonempty-row gridding."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np
import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/ascend"))
from compact_grid import CompactGrid
from dual_imager import moff, oracle
from epic_aperture import epic_grid_response, epic_texture_dim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    if args.pairs < 20:
        parser.error("use at least 20 timing pairs")
    torch_npu.npu.set_device(args.device)
    torch_npu.npu.matmul.allow_hf32 = False
    sync = torch_npu.npu.synchronize

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device=args.device, dtype=torch.float32
        )

    results = []
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as d:
            v = d["voltage"][:64, 0]
            enu, hz = d["enu_m"], float(d["freq_hz"][0])
        if len(v) != 64:
            raise ValueError("need at least 64 snapshots")
        n = 64
        ix, w, resp, corr = epic_grid_response(
            enu, hz, n, 0.5, texture_dim=epic_texture_dim(hz)
        )
        dense_ix, dense_w = torch.as_tensor(ix, device=args.device), tensor(w)
        sync()
        tick = perf_counter_ns()
        compact = CompactGrid.from_footprint(ix, w, n, args.device)
        sync()
        setup_ms = (perf_counter_ns() - tick) / 1e6
        pair = tensor(resp.real), tensor(resp.imag)
        correction = tensor(corr.reshape(-1, 1))
        for t in (8, 64):
            re, im = tensor(v[:t].real), tensor(v[:t].imag)

            def run(plan):
                return (
                    moff(re, im, dense_ix, dense_w, pair, n, True, None, "asdsip", plan)
                    * correction
                )

            for _ in range(5):
                for plan in (None, compact):
                    run(plan)
                    sync()
            times = {"dense": [], "compact": []}
            outputs = {}
            for iteration in range(args.pairs):
                order = ("compact", "dense") if iteration % 2 else ("dense", "compact")
                for method in order:
                    sync()
                    tick = perf_counter_ns()
                    outputs[method] = run(compact if method == "compact" else None)
                    sync()
                    times[method].append((perf_counter_ns() - tick) / 1e6)
            dense, small = (
                outputs[k].cpu().numpy().astype(float) for k in ("dense", "compact")
            )
            # Direct FP64 field oracle on the identical full aperture response.
            gold = oracle(v[:t], resp, True, 8) * corr.reshape(-1, 1)
            peak = np.max(abs(gold), axis=0)
            errors = {}
            for name, value in (("dense", dense), ("compact", small)):
                delta = abs(value - gold)
                errors[name] = dict(
                    max_abs_by_product=np.max(delta, axis=0).tolist(),
                    scaled_max=float(delta.max() / max(peak.max(), 1e-15)),
                )
                if not np.all(delta <= 4e-5 * (np.maximum(peak, 1.0) + abs(gold))):
                    raise ValueError(f"{name} failed FP64 oracle for {path.name} T={t}")
            max_abs = abs(dense - small).max(axis=0)
            if not np.all(max_abs <= 4e-5 * np.maximum(peak, 1.0)):
                raise ValueError("paired grid implementations disagree")
            summaries = {
                k: dict(
                    zip(
                        ("p10_ms", "p50_ms", "p90_ms"),
                        np.percentile(a, [10, 50, 90]).tolist(),
                    )
                )
                for k, a in times.items()
            }
            results.append(
                dict(
                    input_name=path.name,
                    input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    rf_hz=hz,
                    t=t,
                    n=len(enu),
                    rows_dense=len(ix),
                    rows_active=len(compact.rows),
                    padded_slots=ix.shape[1],
                    original_nonzero_weights=int(np.count_nonzero(w)),
                    compact_setup_ms=setup_ms,
                    grid_size=n,
                    spacing_lambda=0.5,
                    timing_ms=times,
                    summary=summaries,
                    speedup_dense_over_compact=summaries["dense"]["p50_ms"]
                    / summaries["compact"]["p50_ms"],
                    raw_max_abs_dense_vs_compact_by_product=max_abs.tolist(),
                    oracle_errors=errors,
                )
            )
    with args.output.open("x") as out:
        json.dump(
            dict(
                device=args.device,
                kind="full-array resident same-GCF MOFF with native ASDSIP C2C",
                profile="full device-resident gridding, FFT, four products, auto subtraction and correction",
                timing="synchronized host wall time; alternating order, excluding geometry, H2D and output D2H",
                repeat_pairs=args.pairs,
                warmup_per_method=5,
                remove_auto=True,
                support=2,
                oversample=2,
                effective_area_m2=25.0,
                records=results,
            ),
            out,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
