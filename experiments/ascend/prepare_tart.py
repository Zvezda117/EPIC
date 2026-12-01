"""Build the Ghana TART engineering replay with Python, NumPy and h5py.

Run python prepare_tart.py from any directory. Optional --raw and --geometry
arguments accept already downloaded HDF5 files. Default output is a sibling
tart_replay.npz. Both input hashes are checked before opening either HDF5 file.

The TART Observation HDF5 writer uses numpy.packbits per antenna and the reader
uses numpy.unpackbits. Rows are receiver IDs in both files. Keep bit order MSB
first, map 0 -> -1 and 1 -> +1, and use unit gains. Only antenna_positions is
used from the earlier visibility record. The reference receiver and absolute
phase, polarization handedness, delay and amplitude scale are uncalibrated.
Slot 0 carries the sole measured feed and slot 1 is zero-filled for the image
API. Its XX label denotes single-feed power in arbitrary units in this test.

Keep the first 64 disjoint 1024-sample rectangular FFT frames. Select k=256
in the negative-exponent DFT of the real IF and divide by sqrt(1024). Use the
positive IF and the recorded low-side LO to label the bin LO+k*Fs/1024.
The bin sits at the nominal RF center. These phase conventions specify the
engineering model; the archived visibility amplitudes do not enter it.

TART reference workflow: https://tart.elec.ac.nz/docs/advanced/image-from-raw/
"""

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
from public_download import open_public

import h5py
import numpy as np


RAW_URL = "https://api.elec.ac.nz/tart/ghana/raw/2026/8/30/data_2026-08-30_03_46_53.443296.hdf"
GEO_URL = "https://tart.s3.us-west-2.amazonaws.com/ghana/vis/2026/8/30/vis_2026-08-30_03_46_34.420827.hdf"
RAW_SHA = "11b65d11f790885227fa41ab0c2f85b1bbdb6d503b7f7a6bcd0cab12ee71bfa9"
GEO_SHA = "38ad76236df7ff9c4fc428779d40976a032a38dfce65f8072adb81b18fdab6a1"
FRAME, COUNT, BIN = 1024, 64, 256


def verified_bytes(path, url, sha):
    if path is None:
        with open_public(url, timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {path or url}")
    return io.BytesIO(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().with_name("tart_replay.npz"),
    )
    args = parser.parse_args()
    with ExitStack() as files:
        raw_data = verified_bytes(args.raw, RAW_URL, RAW_SHA)
        geo_data = verified_bytes(args.geometry, GEO_URL, GEO_SHA)
        raw = files.enter_context(h5py.File(raw_data, "r"))
        geometry = files.enter_context(h5py.File(geo_data, "r"))
        config = json.loads(raw["config"][0])
        if (
            config != json.loads(geometry["config"][0])
            or config["axes"] != ["East", "North", "Up"]
            or config["orientation"] != 0
        ):
            raise ValueError("Station configuration or coordinate convention mismatch")
        positions = geometry["antenna_positions"][:].astype(np.float64)
        timestamps = [raw["timestamp"][0].decode(), geometry["timestamp"][-1].decode()]
        if raw["data"].shape != (24, 131072) or positions.shape != (24, 3):
            raise ValueError("Unexpected number of antennas or samples")
        packed = raw["data"][:, : COUNT * FRAME // 8]
    bits = np.unpackbits(packed, axis=1, bitorder="big")
    frames = (2 * bits.astype(np.int16) - 1).reshape(24, COUNT, FRAME)
    values = np.fft.rfft(frames, axis=-1, norm="ortho")[:, :, BIN]
    # At k=frame/4 the four phase factors are 1, -i, -1, +i. Cross-check the
    # chosen sign, bin, normalization and antenna/time axes without an FFT.
    phases = frames.reshape(24, COUNT, FRAME // 4, 4).sum(axis=2)
    direct = (
        phases[..., 0] - phases[..., 2] + 1j * (phases[..., 3] - phases[..., 1])
    ) / np.sqrt(FRAME)
    np.testing.assert_allclose(values, direct, atol=1e-12, rtol=0)
    spacing = config["sampling_frequency"] / FRAME
    rf = config["L0_frequency"] + BIN * spacing
    if rf != config["frequency"] or BIN * spacing != config["baseband_frequency"]:
        raise ValueError(
            "Receiver metadata does not place the chosen IF bin at RF center"
        )
    voltage = np.zeros((COUNT, 1, 24, 2), dtype=np.complex64)
    voltage[:, 0, :, 0] = values.T
    np.savez(args.output, voltage=voltage, enu_m=positions, freq_hz=np.array([rf]))
    print(f"raw timestamp={timestamps[0]}, geometry record ends={timestamps[1]}")
    print(
        f"shape={voltage.shape}, RF={rf:g} Hz, bin spacing={spacing} Hz, "
        f"span={COUNT * FRAME / config['sampling_frequency']:.9f} s"
    )


if __name__ == "__main__":
    main()
