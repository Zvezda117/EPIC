"""Validate quadrant weighting from real frames and a geometry-matched control.

The one fixed scramble preserves group sizes within each validity pattern
(XY, X-only, Y-only, neither). It cannot change the number of baselines.
No CPU covariance is used by the two independent voltage calculations.
"""

import csv
import numpy as np
from edge_scan import (
    DATA,
    OUT,
    cpu_paths,
    targets,
    project,
    separation,
    save_csv,
    positions,
)
from wide import cen, off_plane, transferred, CAP
from weight_study import input_sets, prepare
from beam_weights import parallel_hands
from eda import recorded
from sky import eda_input


class BeamPower:
    """FP64 power map of selected directions using explicit voltage sums."""

    def __init__(self, a):
        self.a = a

    def image(self, v):
        vals = []
        for z in v.transpose(2, 0, 1):
            power = (abs(z @ self.a.T) ** 2).mean(0)
            auto = (abs(self.a) ** 2) @ (abs(z) ** 2).mean(0)
            vals.append(power - auto)
        return np.array(vals).T


def four_fields(group, active, v, a):
    """One group per antenna. Form four coherent fields, then combine."""
    n = active.sum(0)
    by_group = np.stack([active[group == g].sum(0) for g in range(4)])
    total = n**2 - (by_group**2).sum(0)
    result = []
    for z in v.transpose(2, 0, 1):
        fields = np.stack([z[:, group == g] @ a[:, group == g].T for g in range(4)])
        cross = abs(fields.sum(0)) ** 2 - (abs(fields) ** 2).sum(0)
        result.append(cross.mean(0))
    return np.array(result).T * (n * (n - 1) / total)


def scramble(q, active):
    rng = np.random.Generator(np.random.PCG64(20261223))
    marks = active[:, 0].astype(int) + 2 * active[:, 1]
    out = q.copy()
    for status in range(4):
        idx = np.flatnonzero(marks == status)
        out[idx] = q[rng.permutation(idx)]
    return out


def pair_weight(g, active):
    w = g[:, None] != g[None, :]
    valid = active[:, None, :] & active[None, :, :]
    return w, (valid * w[:, :, None]).sum((0, 1))


def main(root=DATA, out=OUT):
    with (out / "weights.csv").open() as f:
        reference = {
            (row["station"], int(row["ch"]), row["hand"]): row
            for row in csv.DictReader(f)
            if row["mode"] == "quadrants"
        }
    lm0 = np.load(root / "sky/AAVS2-55-256.npz")["lm"]
    rows = []
    previous_time = None
    for name, ch, t, xyz, v, cov in input_sets(root):
        if t != previous_time:
            previous_time = t
            lm = lm0[off_plane(lm0, positions(lm0, t).galactic.b.deg, targets(t)[0])]
            offset = separation(lm, cen(t))
            near = offset < 3
        residual, active, sun, template = prepare(xyz, v, cov, t)
        a = transferred(xyz, 55, budget=CAP).response(lm)
        y = xyz - xyz.mean(0)
        groups = (y[:, 0] >= 0).astype(int) + 2 * (y[:, 1] >= 0)
        mixed = scramble(groups, active)
        n = active.sum(0)
        w0, pairs = pair_weight(groups, active)
        w1, pairs1 = pair_weight(mixed, active)
        np.testing.assert_array_equal(pairs, pairs1)
        short = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1) < 5
        short_fraction = np.array(
            [
                ((w & short)[:, :, None] * active[:, None, :] * active[None, :, :]).sum(
                    (0, 1)
                )
                / pairs
                for w in [w0, w1]
            ]
        )
        maps = []
        for w in (w0, w1):
            maps.append(
                np.column_stack([project(a, (r * w)[None])[:, 0] for r in residual])
                * n
                * (n - 1)
                / pairs
            )
        data, control = maps
        select = []
        for plane in [*data.T, data.mean(1), *control.T, control.mean(1)]:
            select.append(np.argmax(np.where(near, plane, -np.inf)))
            select.append(np.argmax(np.where(~near, plane, -np.inf)))
        chosen = np.unique(select)
        ap = a[chosen]
        # The EDA2 reference uses external visibilities. Recover the same frames
        # through published gain corrections at original precision for comparison.
        if v is None:
            gain = eda_input(root / "sky")[3]
            v, _ = recorded(root / "sky")
            np.multiply(v, gain, out=v)

        def voltage_map(fun):
            block = np.zeros((len(chosen), 2))
            for first in range(0, len(v), 4096):
                part = v[first : first + 4096].astype(complex)
                block += len(part) * fun(part)
            return block / len(v) - fun(template[None])

        direct = voltage_map(lambda z: four_fields(groups, active, z, ap))
        signs = voltage_map(
            lambda z: parallel_hands(BeamPower(ap), z, xyz, "quadrants", active)
        )
        direct_errors = abs(direct - data[chosen]).max(0) / sun
        sign_errors = abs(direct - signs).max(0) / sun
        np.testing.assert_allclose(sign_errors, 0, atol=1e-12)
        np.testing.assert_allclose(
            direct_errors, 0, atol=1e-7 if name == "EDA2" else 1e-12
        )
        for hand, h in enumerate(["XX", "YY", "mean"]):

            def plane(z):
                return z[:, hand] if hand < 2 else z.mean(1)

            ref = reference[name, ch, h]
            norm = sun[hand] if hand < 2 else sun.mean()
            real = plane(data)
            alt = plane(control)
            i, j = np.argmax(real), np.argmax(alt)
            np.testing.assert_allclose(
                lm[i], [float(ref["peak_l"]), float(ref["peak_m"])], atol=1e-12, rtol=0
            )
            rows.append(
                dict(
                    station=name,
                    ch=ch,
                    hand=h,
                    quadrants_within3=int(near[i]),
                    scrambled_within3=int(near[j]),
                    scrambled_offset=offset[j],
                    scrambled_margin=(alt[near].max() - alt[~near].max()) / norm,
                    pairs=int(pairs[hand]) if hand < 2 else "",
                    quadrants_short_fraction=(
                        short_fraction[0, hand] if hand < 2 else ""
                    ),
                    scrambled_short_fraction=(
                        short_fraction[1, hand] if hand < 2 else ""
                    ),
                    test_directions=len(chosen),
                    direct_error=max(abs(plane(direct) - real[chosen])) / norm,
                    signs_error=max(abs(plane(direct) - plane(signs))) / norm,
                )
            )
        print(
            name,
            ch,
            "pass after scramble",
            *(s["scrambled_within3"] for s in rows[-3:]),
            "max errors",
            direct_errors.max(),
            sign_errors.max(),
            flush=True
        )
        save_csv(out / "grouping.csv", rows)
        del v
    for hand in ("XX", "YY", "mean"):
        s = [x for x in rows if x["station"] == "AAVS2-tail" and x["hand"] == hand]
        print(
            hand,
            "passes",
            sum(x["scrambled_within3"] for x in s),
            "margin",
            np.median([x["scrambled_margin"] for x in s]),
        )


if __name__ == "__main__":
    main(*cpu_paths())
