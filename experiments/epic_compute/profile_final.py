"""Collect CANN task aggregates on the same 64-frame job and on 128 exposures."""

from pathlib import Path
import argparse
import json
import numpy as np

from workloads import inputs, responses
from profile_stages import cann
from field_imager import configure
from field_compute import FFTImager, ElectricImager, SplitFXImager


def run(folder, out, device):
    meta = configure(device)
    v, enu, hz = inputs(folder, "aavs2")
    ap, _, _, exact = responses(enu, hz, False)
    out.mkdir(exist_ok=True, parents=True)
    with FFTImager(ap, device, grid="dense") as fft, FFTImager(ap, device) as sparse:
        for label, m, t, frames in [
            ("dense64", fft, 64, None),
            ("sparse64", sparse, 64, None),
            ("dense128images", fft, 512, 4),
            ("fx128images", SplitFXImager(exact, device), 512, 4),
            ("direct128images", ElectricImager(exact, device), 512, 4),
        ]:

            def job():
                return m.image(v[:t], frames=frames)

            got = job()
            for _ in range(3):
                np.testing.assert_array_equal(job(), got)
            trace = cann(job)
            np.testing.assert_array_equal(job(), got)
            print(label, trace["summed_task_us"], trace["groups"][:1], flush=True)
            (out / (label + ".json")).write_text(
                json.dumps(dict(**meta, cann=trace), indent=2) + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    a = p.parse_args()
    run(a.inputs, a.out, a.device)
