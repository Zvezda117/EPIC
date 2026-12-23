"""Resample uncompensated integrated power from a zero-padded aperture FFT."""

import numpy as np


def cardinal(x, p):
    """Real even-length periodic interpolation, omitting the unused Nyquist term."""
    # D_{p/2-1}(x-j/p) / p, with the continuous limit at integer arguments.
    delta = (x[:, None] - np.arange(p) / p + 0.5) % 1 - 0.5
    return (p - 1) / p * np.sinc((p - 1) * delta) / np.sinc(delta)


class PowerSampler:
    """On a p by p grid with per-axis lag strictly below p/2.

    For each output coordinate, contract the y and x cardinal vectors with
    the unshifted grid. Window corrections and self-pair subtraction follow
    resampling because neither correction is generally band-limited.
    """

    def __init__(self, p, spacing, lm, device):
        import torch

        if p % 2:
            raise ValueError("expected an even grid")
        self.x, self.y = [
            torch.as_tensor(cardinal(z, p), device=device, dtype=torch.float32)
            for z in (spacing * lm).T
        ]

    def __call__(self, grids):
        import torch

        return torch.stack([((self.y @ g) * self.x).sum(1) for g in grids], dim=1)
