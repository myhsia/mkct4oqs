"""Jacobi (J-fraction) coefficients of a moment sequence.

For ``mu_n = L(x^n)`` (``mu_0 = 1``) the Stieltjes recurrence
``p_{n+1} = (x - alpha_n) p_n - beta_n p_{n-1}`` with ``p_{-1} = 0``,
``p_0 = 1``, ``alpha_n = L(x p_n^2) / L(p_n^2)`` and
``beta_n = L(p_n^2) / L(p_{n-1}^2)`` gives the continued fraction

    F(z) = mu_0 / (z - alpha_0 - beta_1 / (z - alpha_1 - ...)),

whose tridiagonal matrix is the reduced generator behind the J-fraction.

This module was moved here from the Cayley algebra when that programme was
deleted (`REJECTED.md`, section 10): the recurrence is a general device, and
this package -- the surviving `cdfit` method -- is its only consumer.

The moment array convention follows the rest of the library: the archives store
``Omega_1 .. Omega_N`` (no ``Omega_0``), so a caller restores ``Omega_0 = 1``
first; :func:`prepend_unit` does that.

The module prints nothing and writes nothing.
"""
import numpy as np
from numpy.typing import NDArray

try:  # mpmath is a project dependency; keep the fallback for stand-alone use
    import mpmath as mp
except ImportError:  # pragma: no cover
    mp = None


__all__ = ["prepend_unit", "jacobi_coeffs", "tridiagonal"]


# %% ----------------------------------------------------------- moment arrays
def prepend_unit(moments) -> NDArray[np.complex128]:
    """``Omega_1 .. Omega_N`` -> ``Omega_0 .. Omega_N`` with ``Omega_0 = 1``.

    The archives store the moments without the zeroth one; every construction
    here and in the reconstruction drivers wants ``mu_0 = 1`` explicit.  Arrays
    with a trailing operator basis are supported: the unit entry keeps its shape.
    """
    om = np.asarray(moments, dtype = np.complex128)
    if om.ndim == 1:
        unit = np.array([1.0 + 0.0j])
    else:
        unit = np.ones((1,) + om.shape[1:], dtype = np.complex128)
    return np.concatenate([unit, om], axis = 0)


# %% -------------------------------------------------------- numeric helpers
def _to_complex(values) -> NDArray[np.complex128]:
    return np.array([complex(v) for v in values], dtype = np.complex128)


def _estimate_scale(moments) -> float:
    """Characteristic scale of a moment sequence (``max_n |mu_n|^{1/n}``).

    The moment sequences of the spin-boson model grow by orders of magnitude
    per order, which makes the unscaled Hankel/Jacobi recurrences useless in
    double precision.  Building them on ``mu_n / scale^n`` and rescaling the
    result is the same numerical device as the config ``scale``.
    """
    m = np.abs(np.asarray(moments, dtype = np.complex128).ravel())
    n = np.arange(1, m.size + 1, dtype = np.float64)
    rate = m ** (1.0 / n)
    rate = rate[np.isfinite(rate) & (rate > 0)]
    return float(np.max(rate)) if rate.size else 1.0


def _L_square(p, mu):
    """Moment functional of ``p(x)^2``: ``sum_{i,j} p_i p_j mu_{i+j}``."""
    total = 0.0 + 0.0j
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        for j, pj in enumerate(p):
            total += pi * pj * mu[i + j]
    return total


def _L_x_square(p, mu):
    """Moment functional of ``x p(x)^2``."""
    total = 0.0 + 0.0j
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        for j, pj in enumerate(p):
            total += pi * pj * mu[i + j + 1]
    return total


# %% ------------------------------------------------------- the J-fraction
def jacobi_coeffs(mu, M: int, precise: bool = False, dps: int = 50,
                  scale: float = None):
    """``alpha_0 .. alpha_{M-1}`` and ``beta_0 .. beta_{M-1}`` of the J-fraction.

    For the moment sequence ``mu_n = L(x^n)`` (``mu_0 = 1``) the Stieltjes
    recurrence ``p_{n+1} = (x - alpha_n) p_n - beta_n p_{n-1}`` with
    ``p_{-1} = 0``, ``p_0 = 1``, ``alpha_n = L(x p_n^2) / L(p_n^2)`` and
    ``beta_n = L(p_n^2) / L(p_{n-1}^2)`` gives the continued fraction

        F(z) = mu_0 / (z - alpha_0 - beta_1 / (z - alpha_1 - ...)).

    ``beta_0 = mu_0`` is returned for convenience (it multiplies ``p_{-1}``
    and is not used by the recurrence).  The call returns
    ``(alpha, beta, norms)`` where ``norms[n] = L(p_n^2)`` lets a caller
    detect a breakdown (a vanishing or exploding norm).

    The recurrence runs on ``mu_n / scale^n`` (``scale`` estimated from the
    moment growth unless given) and the coefficients are rescaled back,
    ``alpha -> scale * alpha`` and ``beta -> scale^2 * beta``; without this
    rescaling the spin-boson moment sequences (which grow by many orders of
    magnitude) make the recurrence numerically meaningless.
    """
    mu = np.asarray(mu, dtype = np.complex128).ravel()
    if M < 1:
        raise ValueError(f"M must be positive; got {M}.")
    if mu.size < 2 * M:
        raise ValueError(
            f"{M} Jacobi levels need at least {2 * M} moments; "
            f"got {mu.size}.")

    lam = _estimate_scale(mu) if scale is None else float(scale)
    lam_pow = np.array([lam ** n for n in range(mu.size)])
    mu_s = mu / lam_pow

    if precise:
        if mp is None:  # pragma: no cover
            raise ImportError("precise = True requires mpmath.")
        with mp.workdps(dps):
            mum = [mp.mpc(v) for v in mu_s]
            p_prev, p_cur = [mp.mpc(0)], [mp.mpc(1)]
            norm_prev = mp.mpc(1)
            alpha = [mp.mpc(0)] * M
            beta = [mp.mpc(0)] * M
            norms = [mp.mpc(0)] * M
            for n in range(M):
                lp2 = _L_square(p_cur, mum)
                alpha[n] = _L_x_square(p_cur, mum) / lp2
                beta[n] = lp2 / norm_prev
                norms[n] = lp2
                if n == M - 1:
                    break
                p_next = [mp.mpc(0)] * (len(p_cur) + 1)
                for i, c in enumerate(p_cur):
                    p_next[i + 1] += c
                    p_next[i] -= alpha[n] * c
                for i, c in enumerate(p_prev):
                    p_next[i] -= beta[n] * c
                p_prev, p_cur = p_cur, p_next
                norm_prev = lp2
            alpha = _to_complex(alpha)
            beta = _to_complex(beta)
            norms = _to_complex(norms)
        alpha = alpha * lam
        beta = beta * lam ** 2
        beta[0] = mu[0]
        return alpha, beta, norms

    p_prev, p_cur = [0.0 + 0.0j], [1.0 + 0.0j]
    norm_prev = 1.0 + 0.0j
    alpha = np.zeros(M, dtype = np.complex128)
    beta = np.zeros(M, dtype = np.complex128)
    norms = np.zeros(M, dtype = np.complex128)
    for n in range(M):
        lp2 = _L_square(p_cur, mu_s)
        alpha[n] = _L_x_square(p_cur, mu_s) / lp2
        beta[n] = lp2 / norm_prev
        norms[n] = lp2
        if n == M - 1:
            break
        p_next = [0.0 + 0.0j] * (len(p_cur) + 1)
        for i, c in enumerate(p_cur):
            p_next[i + 1] += c
            p_next[i] -= alpha[n] * c
        for i, c in enumerate(p_prev):
            p_next[i] -= beta[n] * c
        p_prev, p_cur = p_cur, p_next
        norm_prev = lp2
    alpha = alpha * lam
    beta = beta * lam ** 2
    beta[0] = mu[0]
    return alpha, beta, norms


def tridiagonal(alpha, beta) -> NDArray[np.complex128]:
    """The reduced generator of the J-fraction (upper entries are one)."""
    alpha = np.asarray(alpha, dtype = np.complex128).ravel()
    beta = np.asarray(beta, dtype = np.complex128).ravel()
    M = alpha.size
    T = np.diag(alpha)
    if M > 1:
        T += np.diag(np.ones(M - 1, dtype = np.complex128), 1)
        T += np.diag(beta[1:M], -1)
    return T
