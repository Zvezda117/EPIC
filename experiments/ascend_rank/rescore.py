"""Post-hoc diagnostic. Revisit two off-plane candidates from saved voltages."""

import argparse
from pathlib import Path

import numpy as np


def top_two(image, lm):
    """Choose the second direction outside the first peak's matching radius."""
    first = int(np.argmax(image))
    vectors = np.column_stack((lm, np.sqrt(1 - np.sum(lm * lm, axis=1))))
    separated = vectors @ vectors[first] <= np.cos(np.deg2rad(3))
    if not separated.any():
        raise ValueError("no separated candidate")
    return np.array([first, np.argmax(np.where(separated, image, -np.inf))])


def revisit(v, model, a, w):
    """Exact XX power from saved voltage rows without forming a covariance."""
    live = np.any(v != 0, axis=0)
    count = live.sum()
    scale = count * (count - 1) / (live @ w @ live)
    scores = []
    for beam in a:
        y = v * beam
        q = np.vdot(y, y @ w).real / len(v)
        solar = beam * model
        scores.append((q - np.vdot(solar, solar @ w).real) * scale)
    return np.asarray(scores)


def diagnose(root, out):
    from study import (
        highpass,
        eigenfields,
        fit,
        power_weight,
        exact_field,
        separation,
        cen,
        prepare,
        load,
        table,
        save_csv,
    )

    xyz, v, lm, t = load(root / "aavs2-tail.npz", False)
    offset = separation(lm, cen(t))
    tests = {
        int(x["channel"]): x
        for x in table(out / "channels.csv")
        if x["fields"] == "16" and x["method"] == "relative"
    }
    rows = []
    for ch in range(32):
        r, active, sun, model = prepare(xyz[ch], v[:, ch], None, t)
        h = active[:, 0]
        n = h.sum()
        a = exact_field(xyz[ch], lm)
        w = highpass(xyz[ch], 5)
        c, _ = eigenfields(w, 16)
        z = power_weight(*fit(w, c[1:])[:2])

        def project(weight):
            scale = n * (n - 1) / (h @ weight @ h)
            return np.einsum("ij,ij->i", a @ (r[0] * weight), a.conj()).real * scale

        approximate = project(z)
        indices = top_two(approximate, lm)
        p, q = indices
        np.testing.assert_allclose(offset[p], float(tests[ch]["xx_deg"]), atol=1e-9)
        refined = revisit(v[:, ch, :, 0], model[:, 0], a[indices], w)
        # The dense oracle and catalog checks below never select the candidates.
        exact = project(w)
        error = np.max(abs(refined - exact[indices])) / sun[0]
        if not error < 1e-11:
            raise ArithmeticError(error)
        final = indices[np.argmax(refined)]
        rows.append(
            dict(
                ch=ch,
                approx_winner=p,
                approx_second=q,
                final_winner=final,
                exact_winner=exact.argmax(),
                first_deg=offset[p],
                second_deg=offset[q],
                final_deg=offset[final],
                exact_deg=offset[exact.argmax()],
                approx_first_over_sun=approximate[p] / sun[0],
                approx_second_over_sun=approximate[q] / sun[0],
                exact_first_over_sun=refined[0] / sun[0],
                exact_second_over_sun=refined[1] / sun[0],
                max_error_over_sun=error,
            )
        )
        print(ch, round(offset[p], 3), round(offset[final], 3), flush=True)
    save_csv(out / "rescore.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    diagnose(args.inputs, args.out)
