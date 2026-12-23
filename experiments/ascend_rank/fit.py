"""Fit signed, intrinsically zero-diagonal high-pass fields in antenna space."""

import numpy as np
from scipy.optimize import minimize


def signed_fields(v):
    """Rows are antennas. Return K real coefficient rows and K signs."""
    radii = np.linalg.norm(v, axis=1)
    c = np.vstack((radii, v.T))
    s = -np.ones(len(c))
    s[0] = 1
    return c, s


def loss_and_gradient(flat, target, metric):
    """One quarter of the ordered-pair squared loss, and its gradient."""
    v = flat.reshape(len(target), -1)
    r = np.linalg.norm(v, axis=1)
    if np.any(r == 0):
        raise ValueError("zero coefficient vector has undefined norm derivative")
    error = np.outer(r, r) - v @ v.T - target
    d = metric * error
    gradient = ((d @ r) / r)[:, None] * v - d @ v
    return np.sum(d * error) / 4, gradient.ravel()


def fit(target, negative, exponent=2.0, maxiter=150, *, metric=None):
    """Refine the K-1 negative coefficient rows of a Gaussian high-pass.

    target[N,N] is the full physical weight matrix, with distinct antennas.
    Use exponent=0 for absolute squared errors, 2 for relative squared errors.
    The iteration budget is a cap, not a claim of global optimality.
    """
    w = np.asarray(target, dtype=np.float64)
    c = np.asarray(negative, dtype=np.float64)
    if (
        w.ndim != 2
        or w.shape != (len(w), len(w))
        or len(w) < 2
        or not np.all(np.isfinite(w))
        or not np.array_equal(w, w.T)
        or np.any(w.diagonal() != 0)
        or np.any(w + np.eye(len(w)) <= 0)
    ):
        raise ValueError("expected a symmetric target with positive off-diagonals")
    if (
        c.ndim != 2
        or not 1 <= len(c) < len(w)
        or c.shape[1] != len(w)
        or not np.isfinite(c).all()
        or not np.isfinite(exponent)
        or exponent < 0
        or maxiter < 1
    ):
        raise ValueError("invalid initialization or optimization controls")
    if metric is None:
        metric = (w + np.eye(len(w))) ** (-exponent)
    else:
        metric = np.array(metric, dtype=np.float64, copy=True)
        if (
            metric.shape != w.shape
            or not np.isfinite(metric).all()
            or not np.allclose(metric, metric.T)
            or metric.min() < 0
        ):
            raise ValueError("expected nonnegative symmetric metric")
        metric = (metric + metric.T) / 2
    np.fill_diagonal(metric, 0.0)
    result = minimize(
        loss_and_gradient,
        c.T.ravel(),
        args=(w, metric),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-11),
    )
    if not np.isfinite(result.fun) or (not result.success and result.nit < maxiter):
        raise ArithmeticError(result.message)
    return (*signed_fields(result.x.reshape(len(w), -1)), result.nit)


def voltage_power(voltage, response, solar_model, c, signs, dtype=np.complex128):
    """Signed XX/YY residuals at selected pixels, using no pair covariance.

    Inputs: voltage[T,N,2], response[P,N], solar_model[N,2], c[K,N].
    Flagged voltages and their solar model entries must both be zero.
    """
    weights = (c[:, None, :] * response[None]).reshape(-1, len(c.T)).astype(dtype)
    v = np.asarray(voltage, dtype=dtype)
    active = np.abs(v).sum(axis=0) > 0
    n = active.sum(axis=0)
    denom = signs @ ((c @ active) ** 2)
    if np.any(n < 2) or np.any(denom <= 0):
        raise ValueError("not enough active baselines")
    signal = np.column_stack(
        [(abs(v[:, :, hand] @ weights.T) ** 2).mean(axis=0) for hand in (0, 1)]
    )
    template = abs(weights @ np.asarray(solar_model, dtype=dtype)) ** 2
    power = (signal - template).reshape(len(signs), len(response), 2)
    return np.einsum("k,kph->ph", signs.astype(power.dtype), power) * (
        n * (n - 1) / denom
    )
