"""Independent phase sign, FFT bin, scale and cross-hand sign regression."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="npu:0")
args = parser.parse_args()
n, size = 5, 16
rf = 8_417_525_000.0
wavelength = 299_792_458.0 / rf
pos_waves = 0.5 * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
east, north = 0.25, -0.125
phase = np.exp(-2j * np.pi * (pos_waves[:, 0] * east + pos_waves[:, 1] * north))
voltage = np.stack([phase, 1j * phase], -1)[None, None].astype(np.complex64)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    np.savez(
        root / "input.npz", voltage=voltage, enu_m=pos_waves * wavelength, freq_hz=[rf]
    )
    output = root / "image.npz"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("dual_imager.py")),
            "--device",
            args.device,
            "--input",
            str(root / "input.npz"),
            "--output",
            str(output),
            "--remove-auto",
            "--size",
            str(size),
        ],
        check=True,
    )
    with np.load(output) as data:
        for path in ("moff", "fx_matched", "fx_3d"):
            measured = data[path][0]
            peak = np.unravel_index(
                np.argmax(np.where(data["valid_sky"], measured[..., 0], -np.inf)),
                (size, size),
            )
            assert peak == (7, 10), (path, peak)
            expected = (n * n - n) * np.array([1.0, 1.0, 0.0, -1.0])
            np.testing.assert_allclose(measured[peak], expected, atol=2e-5, rtol=2e-6)
            print(f"{path} peak {peak}: {measured[peak].tolist()}")
