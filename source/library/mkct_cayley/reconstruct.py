# %%
"""Physical-time dynamics from Cayley moments.

Two reconstruction routes are implemented:

- the Laguerre expansion of the inverse Cayley transform,
  ``c(t) = exp(-gamma t) sum_n [L_n(2 gamma t) - L_{n-1}(2 gamma t)] mu_n``
  (``L_{-1} = 0``), with an optional Abel damping ``r^n`` (``r <= 1``);
- the reduced generator ``G_M = gamma (T_M + I)(T_M - I)^{-1}`` of the reduced
  Cayley operator ``T_M``, whose dynamics is ``e_1^T exp(G_M t) e_1``.

``T_M`` is built from the moments alone by the Jacobi (J-fraction)
coefficients of the moment sequence (:func:`mkct_cayley.resolvent.jacobi_coeffs`),
which is the moment-only equivalent of the Arnoldi reduction used in the
verification script of the original derivation.

A matrix moment array ``(N + 1, d, d)`` is reconstructed entry by entry: each
matrix element carries its own moment sequence ``Omega_{n,ij}`` and therefore
its own reduced generator.  The result is a ``(len(t), d, d)`` correlation
matrix with ``C(0) = I``; the reconstruction is a per-element rational
approximant, not a single matrix Krylov reduction.
"""
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.special import eval_laguerre

from mkct_cayley.resolvent import (
    generator_from_reduced,
    jacobi_coeffs,
    tridiagonal,
)


__all__ = [
    "laguerre_coeffs",
    "laguerre_reconstruct",
    "reduced_representation",
    "reduced_dynamics",
    "dynamics_from_generator",
]


# ---------------------------------------------------------------------------
# Laguerre expansion
# ---------------------------------------------------------------------------
def laguerre_coeffs(t, gamma, N: int,
                    damping: float = 1.0) -> NDArray[np.complex128]:
    """Coefficients ``a_n(t) = exp(-gamma t) [L_n(2 gamma t) - L_{n-1}(2 gamma t)]``.

    Returns an array ``(len(t), N + 1)``; the optional ``damping`` multiplies
    ``a_n`` by ``r^n`` (Abel summation with ``r <= 1``).
    """
    t = np.asarray(t, dtype = np.float64)
    x = 2.0 * gamma * t
    out = np.zeros((t.size, N + 1), dtype = np.complex128)
    prev = np.zeros_like(x)
    for n in range(N + 1):
        cur = eval_laguerre(n, x)
        out[:, n] = np.exp(-gamma * t) * (cur - prev) * damping ** n
        prev = cur
    return out


def laguerre_reconstruct(mu, t, gamma, damping: float = 1.0):
    """Physical-time correlation function from the Cayley moments.

    ``mu`` is ``mu_0 .. mu_N`` (``mu_0 = 1``) either as ``(N + 1,)`` or as
    ``(N + 1, d, d)``.  Returns ``(len(t),)`` or ``(len(t), d, d)``.
    """
    mu = np.asarray(mu, dtype = np.complex128)
    N = mu.shape[0] - 1
    a = laguerre_coeffs(t, gamma, N, damping = damping)
    if mu.ndim == 1:
        return a @ mu
    d1, d2 = mu.shape[1], mu.shape[2]
    flat = mu.reshape(N + 1, d1 * d2)
    return (a @ flat).reshape(len(a), d1, d2)


# ---------------------------------------------------------------------------
# reduced generator from the moments
# ---------------------------------------------------------------------------
def _leading_shift(seq, tol: float = 1e-12) -> int:
    """Number of leading vanishing moments of a moment sequence."""
    nz = np.nonzero(np.abs(seq) > tol)[0]
    return int(nz[0]) if nz.size else int(seq.size)


def _entry_reduced(seq, M: int, gamma, convention: str, precise: bool):
    """Reduced operator of one moment sequence, with its leading-zero shift.

    A matrix element ``(i, j)`` with ``i != j`` starts at ``mu_0 = 0``.  The
    leading ``m`` vanishing moments are factored out (``F(z) = z^{-m} F_s(z)``)
    and the reduced operator is built for the shifted sequence; the dynamics is
    integrated ``m`` times in :func:`reduced_dynamics`.
    """
    seq = np.asarray(seq, dtype = np.complex128)
    shift = _leading_shift(seq)
    if shift >= seq.size:
        return None, shift
    seq_s = seq[shift:]
    M_eff = min(M, seq_s.size // 2)
    if M_eff < 1:
        return None, shift
    rep = _scalar_reduced(seq_s, M_eff, gamma, convention, precise)
    rep["shift"] = shift
    rep["M"] = M_eff
    return rep, shift


def _scalar_reduced(mu, M: int, gamma, convention: str, precise: bool):
    alpha, beta, norms = jacobi_coeffs(mu, M, precise = precise)
    T = tridiagonal(alpha, beta)
    G = generator_from_reduced(T, gamma, convention = convention)
    return {"T": T, "G": G, "alpha": alpha, "beta": beta, "norms": norms}


def reduced_representation(mu, M: int = None, gamma = 1.0,
                           convention: str = "U", precise: bool = False):
    """Reduced operator ``T_M`` and generator ``G_M`` from a moment sequence.

    For a scalar sequence ``mu_0 .. mu_N`` (``mu_0 = 1``) this returns one
    dict ``{"T", "G", "alpha", "beta", "norms", "shift", "M"}`` (``M`` defaults
    to ``(N + 1) // 2``).  For a matrix array ``(N + 1, d, d)`` it returns a
    ``(d, d)`` object array of such dicts, one per matrix element, each built
    on the element's leading-zero-shifted sequence.
    """
    mu = np.asarray(mu, dtype = np.complex128)
    if mu.ndim == 1:
        M = (mu.size // 2) if M is None else M
        rep, _ = _entry_reduced(mu, M, gamma, convention, precise)
        return rep

    d1, d2 = mu.shape[1], mu.shape[2]
    M = (mu.shape[0] // 2) if M is None else M
    out = np.empty((d1, d2), dtype = object)
    for i in range(d1):
        for j in range(d2):
            out[i, j] = _entry_reduced(mu[:, i, j], M, gamma, convention,
                                       precise)[0]
    return out


def _propagate_reduced(G, t):
    """``e_1^T exp(G t) e_1`` via the eigendecomposition (``expm`` fallback)."""
    t = np.asarray(t, dtype = np.float64)
    e1 = np.zeros(G.shape[0], dtype = np.complex128)
    e1[0] = 1.0
    vals, vecs = np.linalg.eig(G)
    cond = np.linalg.cond(vecs)
    if not np.isfinite(cond) or cond > 1e12:
        return np.array([(e1.conj() @ (expm(G * ti) @ e1)) for ti in t],
                        dtype = np.complex128)
    left = np.linalg.solve(vecs, e1)
    weights = vecs[0, :] * left
    return np.exp(np.outer(t, vals)) @ weights


def _cumint(h, t):
    """Cumulative trapezoidal integral of ``h(t)`` from zero."""
    if h.size < 2:
        return np.zeros_like(h)
    return np.concatenate(([0.0 + 0.0j],
                           np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(t))))


def reduced_dynamics(mu, t, M: int = None, gamma = 1.0,
                     convention: str = "U", precise: bool = False):
    """Physical-time correlation function from the reduced generator.

    ``mu`` is ``mu_0 .. mu_N`` (``mu_0 = 1``) or ``(N + 1, d, d)``; the result
    is ``(len(t),)`` or ``(len(t), d, d)``.  For ``convention = "U"`` the
    moments must be those of ``U_gamma``; for ``"W"`` those of ``-U_gamma``.
    An element with ``m`` leading vanishing moments is integrated ``m`` times
    (the resolvent ``F(z) = z^{-m} F_s(z)``), so the off-diagonal correlation
    matrix elements start at zero.
    """
    mu = np.asarray(mu, dtype = np.complex128)
    t = np.asarray(t, dtype = np.float64)
    if mu.ndim == 1:
        M = mu.size // 2 if M is None else M
        rep, shift = _entry_reduced(mu, M, gamma, convention, precise)
        if rep is None:
            return np.zeros_like(t, dtype = np.complex128)
        h = _propagate_reduced(rep["G"], t)
        for _ in range(shift):
            h = _cumint(h, t)
        return h

    d1, d2 = mu.shape[1], mu.shape[2]
    M = (mu.shape[0] // 2) if M is None else M
    out = np.empty((t.size, d1, d2), dtype = np.complex128)
    for i in range(d1):
        for j in range(d2):
            rep, shift = _entry_reduced(mu[:, i, j], M, gamma, convention,
                                        precise)
            if rep is None:
                out[:, i, j] = 0.0
                continue
            h = _propagate_reduced(rep["G"], t)
            for _ in range(shift):
                h = _cumint(h, t)
            out[:, i, j] = h
    return out


def dynamics_from_generator(G, t):
    """Exact ``e_1^T exp(G t) e_1`` of a given reduced generator."""
    G = np.asarray(G, dtype = np.complex128)
    return _propagate_reduced(G, np.asarray(t, dtype = np.float64))


# %%
