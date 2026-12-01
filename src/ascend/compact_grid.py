"""Grid voltages using the nonempty rows of a precomputed antenna footprint."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class CompactGrid:
    size: int
    rows: torch.Tensor
    antennas: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def from_footprint(cls, index, weight, size, device):
        index, weight = np.asarray(index), np.asarray(weight)
        if index.ndim != 2 or index.shape != weight.shape or len(index) != size * size:
            raise ValueError(
                "footprint must contain one antenna/weight row per grid cell"
            )
        rows = np.flatnonzero(np.any(weight != 0, axis=1))
        return cls(
            size,
            torch.as_tensor(rows, dtype=torch.long, device=device),
            torch.as_tensor(index[rows], dtype=torch.long, device=device),
            torch.as_tensor(weight[rows], dtype=torch.float32, device=device),
        )

    def grid(self, x):
        full = x.new_zeros((len(x), self.size * self.size, 2))
        if len(self.rows):
            samples = x.index_select(1, self.antennas.flatten())
            samples = samples.reshape(len(x), *self.antennas.shape, 2)
            # Keep the original padded slot order and reduction axis, including
            # repeated antennas or different antennas sharing a cell.
            summed = (samples * self.weights[None, :, :, None]).sum(2)
            full.index_copy_(1, self.rows, summed)
        return full.reshape(len(x), self.size, self.size, 2).permute(0, 3, 1, 2)
