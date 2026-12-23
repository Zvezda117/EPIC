"""Power sampling on the dual of the integer lattice (p,0), (s,p)."""

from dataclasses import dataclass
import numpy as np
from scipy import fft
from scipy.signal import fftconvolve


def smooth_even(lo, hi):
    """Enumerate even FFT lengths with no prime factor above 5."""
    for n in range(lo + lo % 2, hi + 1, 2):
        q = n
        for p in (2, 3, 5):
            while q % p == 0:
                q //= p
        if q == 1:
            yield n


@dataclass
class Lattice:
    side: int
    shear: int
    phase: np.ndarray
    u: np.ndarray
    v: np.ndarray
    residues: np.ndarray

    def fields(self, cells):
        # Positive phase, first x then y. Between the two transforms shift the
        # sampled y frequencies by -s*a/p² on column a.
        return fft.ifft(
            fft.ifft(cells, axis=-1, norm="forward") * self.phase,
            axis=-2,
            norm="forward",
        )

    def unfold(self, power, size):
        # First undo the y transform. At y residue b, remove its x phase
        # ramp. The ordinary x DFT then gives the unique residue amplitudes.
        tmp = fft.fft(power, axis=-2, norm="forward") * self.phase.conj()
        folded = fft.fft(tmp, axis=-1, norm="forward")
        spectrum = np.zeros((*power.shape[:-2], size, size), dtype=np.complex128)
        spectrum[..., self.v % size, self.u % size] = folded.reshape(
            *power.shape[:-2], -1
        )[..., self.residues]
        return spectrum


def design(ap):
    """Find the smallest admissible smooth square and first valid shear."""
    occupied = np.zeros((ap.size, ap.size))
    occupied.ravel()[ap.cells().ravel()] = 1
    # The convolution is integer valued, with rounding to guard FFT noise.
    counts = fftconvolve(occupied, occupied[::-1, ::-1])
    v, u = np.array(np.where(counts > 0.5)) - (ap.size - 1)
    for p in smooth_even(ap.size, 2 * ap.size):
        if p * p < len(u):
            continue
        for s in range(p):
            residues = (v % p) * p + (u - (v // p) * s) % p
            if np.count_nonzero(np.bincount(residues)) == len(u):
                k = np.arange(p)
                phase = np.exp((-2j * np.pi * s / p**2) * np.outer(k, k))
                return Lattice(p, s, phase, u, v, residues)
    raise RuntimeError("No admissible lattice")


@dataclass
class Cyclic:
    length: int
    multiplier: int
    u: np.ndarray
    v: np.ndarray
    residues: np.ndarray

    def indices(self, x, y):
        return (self.multiplier * x + y) % self.length

    def fields(self, cells):
        return fft.ifft(cells, axis=-1, norm="forward")

    def unfold(self, power, size):
        folded = fft.fft(power[..., 0, :], axis=-1, norm="forward")
        spectrum = np.zeros((*power.shape[:-2], size, size), dtype=np.complex128)
        spectrum[..., self.v % size, self.u % size] = folded[..., self.residues]
        return spectrum


def cyclic(u, v):
    """Find an injective j=(a*x+y) mod M on occupied lags, for even smooth M."""
    dx, dy = int(abs(u).max()), int(abs(v).max())
    occupied = np.zeros((2 * dy + 1, 2 * dx + 1))
    occupied[v + dy, u + dx] = 1
    collision = fftconvolve(occupied, occupied[::-1, ::-1]) > 0.5
    # A collision needs a*d + e == 0 mod M for a nonzero difference of lags
    # (d,e). Both signs occur, so only d>0 needs scanning when M>2*dy.
    for n in smooth_even(max(len(u), 2 * dy + 1), (2 * dx + 2) * (2 * dy + 2)):
        a = np.arange(n)
        for d in range(1, 2 * dx + 1):
            forbidden = np.zeros(n, bool)
            e = np.flatnonzero(collision[:, d + 2 * dx]) - 2 * dy
            forbidden[e % n] = True
            a = a[~forbidden[(-d * a) % n]]
            if len(a) == 0:
                break
        if len(a):
            residues = (a[0] * u + v) % n
            if len(np.unique(residues)) != len(u):
                raise ArithmeticError("Repeated cyclic lag index")
            return Cyclic(n, int(a[0]), u, v, residues)
    raise RuntimeError("No injective cyclic map in the search range")
