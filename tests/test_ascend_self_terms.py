"""Check the CLI on CPU or the device selected by EPIC_ASCEND_TEST_DEVICE."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ascend"))


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("scipy"),
    "offline EPIC imager requires PyTorch and SciPy",
)
class SingleAntennaTest(unittest.TestCase):
    def image(self, voltage, enu):
        from dual_imager import main

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, result = base / "voltage.npz", base / "result.npz"
            np.savez(source, voltage=voltage, enu_m=enu, freq_hz=[159375000.0])
            argv = [
                "dual_imager",
                "--device",
                os.environ.get("EPIC_ASCEND_TEST_DEVICE", "cpu"),
                "--input",
                str(source),
                "--output",
                str(result),
                "--aperture",
                "epic",
                "--size",
                "16",
                "--remove-auto",
                "--save-vis",
            ]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
            with np.load(result) as data:
                return {key: data[key] for key in data.files}

    def test_remove_self_leaves_zero_image_and_preserves_raw_covariance(self):
        rng = np.random.default_rng(3)
        shape = (8, 1, 1, 2)
        voltage = (20 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))).astype(
            "c8"
        )
        x, y = voltage[:, 0, 0].astype("c16").T
        raw = np.array(
            [np.mean(abs(x) ** 2), np.mean(abs(y) ** 2), np.mean(x * y.conj())]
        )
        data = self.image(voltage, np.zeros((1, 3)))
        for product in ("moff", "fx_matched", "fx_3d"):
            np.testing.assert_array_equal(data[product], 0)
        np.testing.assert_allclose(
            data["R_pre_mask_XX_YY_XY"][0, :, 0, 0], raw, rtol=2e-6
        )

    def test_disjoint_feeds_retain_cross_hand_while_time_varying_autos_vanish(self):
        # Each parallel hand has one active antenna per sample. Half the
        # samples have a genuine XY baseline, and half have only an XY self.
        voltage = np.zeros((8, 1, 3, 2), dtype="c8")
        voltage[::2, 0, 0, 0] = 12 + 16j
        voltage[::2, 0, 1, 1] = 10j
        voltage[1::2, 0, 2, :] = [16j, 20]
        data = self.image(
            voltage, np.array([[-0.5, 0.1, 0], [0.6, -0.2, 0], [0.32, 0.2, 0]])
        )
        for product in ("moff", "fx_matched", "fx_3d"):
            image = data[product]
            np.testing.assert_array_equal(image[..., :2], 0)
            # At zenith, each normalized antenna response is 1 and the
            # surviving XY = (12+16j) * conj(10j) / 2.
            np.testing.assert_allclose(image[0, 8, 8, 2:], [80, -60], atol=1e-4)

    def test_epic_rejects_one_or_more_entirely_missing_physical_antennas(self):
        voltage = np.ones((2, 1, 3, 2), dtype="c8")
        enu = np.zeros((3, 3))
        enu[:, 0] = [-500, 0, 500]
        with self.assertRaisesRegex(ValueError, "antenna|aperture"):
            self.image(voltage, enu)


if __name__ == "__main__":
    unittest.main()
