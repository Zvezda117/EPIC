"""Compare offline aperture images to the original C++ CUDA regression's direct DFT."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "ascend"))
from epic_aperture import C, _footprints, _profile, correction_grid, epic_grid_response


class GcfCudaConventionTest(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("c++"), "C++ compiler required for upstream oracle"
    )
    def test_all_products_gain_self_scale_and_layout(self):
        self.compare()

    @staticmethod
    def compare(capture_arrays=None):
        source = (ROOT / "tests/gpu/imager_regression.cu").read_text()
        case = source[
            source.index("struct Point") : source.index(
                "template<class T> struct Device"
            )
        ]
        dft = source[
            source.index("static std::vector<double> reference(") : source.index(
                "template<class FFT> static bool run("
            )
        ]
        # CPU POD storage replaces only the CUDA input datatypes and the independent
        # C++ DFT oracle is extracted without rewriting any of its arithmetic.
        program = (
            """
        #include <vector>
        #include <complex>
        #include <string>
        #include <cmath>
        #include <cstdio>
        using C = std::complex<double>;
        struct float3 { float x,y,z; };
        struct float4 { float x,y,z,w; };
        struct CNib { float re,im; };
        struct CNib2 { CNib X,Y; };
        """
            + case
            + dft
            + """
        int main() {
            Case t{"aperture",64,3,2,true,0,1,16};
            std::vector<float3> pos(16);
            std::vector<float> kernel(16*9);
            std::vector<float4> gains(16);
            std::vector<CNib2> voltage(2*16);
            if (std::fread(pos.data(), sizeof(float3), 16, stdin)!=16 ||
                std::fread(kernel.data(), 4, 16*9, stdin)!=16*9 ||
                std::fread(gains.data(), sizeof(float4), 16, stdin)!=16 ||
                std::fread(voltage.data(), sizeof(CNib2), 32, stdin)!=32) return 2;
            for(bool remove : {false,true}) {
                t.remove_auto = remove;
                auto result = reference(t,voltage,pos,gains,kernel);
                std::fwrite(result.data(),sizeof(double),64*64*4,stdout);
            }
        }
        """
        )
        size, spacing, hz, support, oversample = 64, 0.5, 159375000.0, 3, 2
        rng = np.random.default_rng(9362)
        enu = rng.uniform(-5, 5, (16, 3))
        center = (enu.min(axis=0) + enu.max(axis=0)) / 2
        xyz = ((enu - center) * hz / (C * spacing) + size / 2).astype("f")
        dim = 50
        dist = np.float32(C) / np.float32(hz) * np.float32(spacing) * np.float32(10)
        _, ker = _footprints(xyz[:, :2], size, support, dist, _profile(dim))
        _, fine = _footprints(
            xyz[:, :2], size, support * oversample, dist / oversample, _profile(dim)
        )
        raw_correction = correction_grid(
            fine.sum(axis=0), size, support * oversample, 1, oversample
        )[0]
        gains = rng.uniform(-1, 1, (16, 4)).astype("f")
        voltage = rng.integers(-7, 8, (2, 16, 4)).astype("f")
        with tempfile.TemporaryDirectory() as where:
            cpp = Path(where) / "reference.cpp"
            exe = Path(where) / "reference"
            cpp.write_text(program)
            subprocess.run(
                ["c++", "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True
            )
            payload = b"".join(
                x.astype("f").tobytes() for x in (xyz, ker, gains, voltage)
            )
            raw = subprocess.run(
                [str(exe)], input=payload, stdout=subprocess.PIPE, check=True
            ).stdout
        legacy = np.frombuffer(raw, dtype=np.float64).reshape(2, size, size, 4)
        _, _, a, corr = epic_grid_response(
            enu, hz, size, spacing, support, dim, oversample
        )
        x = (voltage[:, :, 0] + 1j * voltage[:, :, 1]).astype(complex) * (
            gains[:, 0] + 1j * gains[:, 1]
        )
        y = (voltage[:, :, 2] + 1j * voltage[:, :, 3]).astype(complex) * (
            gains[:, 2] + 1j * gains[:, 3]
        )

        def correlations(x, y):
            xy = x * y.conj()
            return np.stack((abs(x) ** 2, abs(y) ** 2, xy.real, xy.imag), axis=-1).mean(
                axis=0
            )

        direct = correlations(x @ a.T, y @ a.T)
        auto = abs(a) ** 2 @ correlations(x, y)
        for i, remove in enumerate((False, True)):
            ours = (direct - (auto if remove else 0)).reshape(size, size, 4) * corr[
                :, :, None
            ]
            # Recover the original backend's native memory order and its time sum,
            # N/64^2 FFT product factor and absolute DC gain of the correction grid.
            predicted = (
                np.fft.ifftshift(ours, axes=(0, 1)).transpose(1, 0, 2)
                * len(voltage)
                * size
                / (64**2)
                * (size * oversample) ** 4
            )
            expected = legacy[i] * raw_correction[:, :, None]
            if capture_arrays is not None:
                capture_arrays(
                    enu,
                    hz,
                    spacing,
                    support,
                    dim,
                    oversample,
                    x,
                    y,
                    remove,
                    ours,
                    predicted,
                    expected,
                    raw_correction,
                )
            relative = np.max(abs(predicted - expected), axis=(0, 1)) / np.max(
                abs(expected), axis=(0, 1)
            )
            print(
                f"CUDA C++ DFT oracle remove_auto={remove}: per-plane peak-scaled error {relative}"
            )
            for p in range(4):
                peak = abs(expected[:, :, p]).max()
                np.testing.assert_allclose(
                    predicted[:, :, p], expected[:, :, p], rtol=1e-6, atol=2e-7 * peak
                )


if __name__ == "__main__":
    unittest.main()
