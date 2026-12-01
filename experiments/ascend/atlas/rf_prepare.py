"""Build all ATA Fourier voltages and RDV70 frame-aligned spectral voltages."""

import argparse
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))


def ata(root, out):
    from ata_psyche import geometry, unpack

    raw, _ = unpack(root)
    frames, n = raw.shape[:2]
    t = (np.arange(frames) + 0.5) * n / 128000.0
    enu, delays = geometry(root, t)
    rf = 8417525000.0 + np.fft.fftshift(np.fft.fftfreq(n, 1 / 128000.0))
    rawvolt = np.fft.fftshift(
        np.fft.fft(raw.astype(np.complex128), axis=1, norm="ortho"), axes=1
    )
    np.save(out / "ata_voltage.npy", rawvolt.astype(np.complex64))
    phase = np.exp(-2j * np.pi * rf[None, :, None] * delays[:, None, :])
    z = (rawvolt * phase[..., None]).astype(np.complex64)
    np.save(out / "ata_tracked.npy", z)
    # The receive phase is positive for Psyche; transpose celestial offsets to the
    # instrument's positive-steering convention by reversing station coordinates.
    rows = (
        (root / "horizons_1s.txt")
        .read_text()
        .split("$$SOE")[1]
        .split("$$EOE")[0]
        .strip()
        .splitlines()
    )
    az, el = np.deg2rad([float(rows[8].split(",")[i]) for i in [3, 4]])
    b = np.array(
        [
            [np.cos(az), -np.sin(az), 0],
            [-np.sin(el) * np.sin(az), -np.sin(el) * np.cos(az), np.cos(el)],
            [np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)],
        ]
    )
    np.savez(
        out / "ata_axes.npz",
        time_s=t,
        rf_hz=rf,
        geometric_advance_s=delays,
        enu_m=enu,
        signed_tangent_positions=-(enu - enu[0]) @ b.T,
        tangent_basis=b,
        snapshot_azel_deg=np.rad2deg([az, el]),
    )
    print("ATA complete", flush=True)


def rdv(root, out):
    from rdv70_closure import load_extended, read_swin, IDENTIFIERS, NAMES
    from rdv70_sx import FRAME_COUNT, FRAME, SAMPLE_RATE, LO_MHZ, FINE_HZ, spectra

    st, _ = load_extended(root, False)
    refs = read_swin(root)
    reference = np.empty((2, 2, 32, 3, 3), dtype=np.complex128)
    weights = np.empty(reference.shape, dtype=float)
    from rdv70_sx import HEADER

    sw = (root / "DIFX_54656_074996.s0000.b0000").read_bytes()
    w = {}
    for p in range(0, len(sw), HEADER.size + 256):
        h = HEADER.unpack_from(sw, p)
        w[(h[4], h[2], h[7])] = h[10]
    for wi, start in enumerate([75016, 75018]):
        z = np.lib.format.open_memmap(
            out / f"rdv_voltage_{wi}.npy",
            mode="w+",
            shape=(FRAME_COUNT, 64, 3),
            dtype=np.complex64,
        )
        for k in range(0, FRAME_COUNT, 2500):
            t = start + np.arange(k, k + 2500) * FRAME / SAMPLE_RATE
            for a, src in enumerate(st):
                z[k : k + 2500, :, a] = spectra(src, t).reshape(len(t), 64)
        z.flush()
        for b, band in enumerate((0, 4)):
            for i, ai in enumerate(IDENTIFIERS):
                for j, aj in enumerate(IDENTIFIERS):
                    a1, a2 = sorted([ai + 1, aj + 1])
                    key = (start + 1, a1 * 256 + a2, band)
                    r = refs[key]
                    reference[wi, b, :, i, j] = r if i <= j else r.conj()
                    weights[wi, b, :, i, j] = w[key]
        print(f"RDV window {wi} complete", flush=True)
    np.savez(
        out / "rdv_external.npz",
        uvw_reference="DiFX SWIN station auto and directed cross spectra",
        swin=reference,
        weight=weights,
        rf_hz=LO_MHZ[:, None] * 1e6 + FINE_HZ,
        center_sod=[75017, 75019],
        station=NAMES,
        polarization="RR",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ata(a.raw / "ata", a.out)
    rdv(a.raw / "rdv70", a.out)
