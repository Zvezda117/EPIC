"""Reuse a normalized 45-degree window on a wider physical disk; refit true heights."""

from dataclasses import replace
import numpy as np
from astropy.coordinates import SkyCoord
from sky import directions, exact_field, frame, en, separation
from field_kernel import design, SIDE
from bounded_window import design_window, _refit, R

CEN = SkyCoord("13h25m27.615s -43d01m08.805s", frame="icrs")
CAP = float(
    design_window(np.zeros((1, 3)), "kb_ls").inverse(np.array([[R, 0.0]]))[0] ** 2
)


def transferred(xyz, radius, kind="square", budget=6.0, paraxial=False):
    """Fix s sin(radius), the stencil, normalized node set and real correction.

    In normalized coordinates, only the w(n-1) term changes nonlinearly.
    """
    if not 0 < radius < 90:
        raise ValueError("invalid radius")
    g = R / np.sin(np.deg2rad(radius))
    xyz = np.array(xyz, float)
    virtual = xyz / np.array([g, g, g * g])
    base = design_window(virtual, kind, budget=budget)
    spacing = 0.5 * g
    weights = base.weights.copy()
    if not paraxial:
        lm, inv, pinv = _refit(base.window, False)
        d = xyz.copy()
        d[:, :2] -= spacing * (base.origins - 32 + 0.5)
        weights[:, SIDE] = (pinv @ (exact_field(d, lm / g) - inv)).T
        weights[:, 12] = 1 - weights[:, SIDE].sum(1)

    def window(lm):
        return base.window(g * np.asarray(lm))

    return replace(
        base, spacing=spacing, radius_deg=radius, weights=weights, window=window
    )


def choices(xyz):
    h = transferred(xyz, 55, budget=CAP)
    return dict(
        gaussian05=design(xyz, radius_deg=55.0),
        gaussian=design(xyz, spacing=h.spacing, radius_deg=55.0),
        paraxial=transferred(xyz, 55, budget=CAP, paraxial=True),
        bounded6=transferred(xyz, 55),
        kb_ls=transferred(xyz, 55, "kb_ls"),
        bounded21=h,
    )


def off_plane(lm, b, sun):
    return (np.abs(b) >= 12) & (separation(lm, sun) >= 10)


def cen(t):
    a = CEN.transform_to(frame(t))
    if a.alt.deg <= 0:
        raise ValueError("Cen A below horizon")
    return en(a)
