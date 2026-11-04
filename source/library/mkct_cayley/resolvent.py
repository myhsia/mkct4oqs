# %%
"""Scalar resolvent of a moment sequence, and Cayley moments built from it.

Given the normalised moments ``Omega_m = <G^m>`` (``Omega_0 = 1``) of a
generator ``G`` this module builds

- the ``[M-1/M]`` Pade approximant of the scalar resolvent
  ``F(z) = ((z I - G)^{-1} A, A) = sum_m Omega_m z^{-m-1}``,
- the shifted inverse moments ``R_k(gamma) = ((gamma I - G)^{-k} A, A)`` from
  the analytic derivatives of that rational function,
- the Cayley moments of ``U_gamma = (G + gamma)(G - gamma)^{-1}`` and of
  ``W_tau = -U_gamma`` (``gamma = 2 / tau``),
- the Jacobi (J-fraction) coefficients of the moment sequence, whose
  tridiagonal matrix is the reduced generator behind the continued fraction.

The formulas are the ones of the verified derivation in
``bibliography/08-cayley/Calculating Cayley Moments.md``: the denominator of
the Pade approximant solves

    Omega_k + sum_{j=1}^{M} b_j Omega_{k-j} = 0,   k = M, ..., 2M-1;

the denominator's Taylor coefficients at ``gamma`` give ``R_k`` through
``R_k = (-1)^{k-1} / (k-1)! F^{(k-1)}(gamma)`` and the Cayley moments are
``mu_n = sum_{k=0}^{n} C(n,k) (-2 gamma)^k R_k``.

The moment array convention follows the rest of the library: the archives
store ``Omega_1 .. Omega_N`` (no ``Omega_0``), so :func:`prepend_unit`
restores ``Omega_0 = 1``.
"""
import math

import numpy as np
from numpy.typing import NDArray

try:  # mpmath is a project dependency; keep the fallback for stand-alone use
    import mpmath as mp
except ImportError:  # pragma: no cover
    mp = None


__all__ = [
    "prepend_unit",
    "moment_pade",
    "pade_taylor",
    "resolvent_R",
    "resolvent_eval",
    "cayley_from_omega",
    "block_moment_pade",
    "block_cayley_from_moments",
    "R_from_moments",
    "jacobi_coeffs",
    "tridiagonal",
    "generator_from_reduced",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def prepend_unit(moments) -> NDArray[np.complex128]:
    """Restore ``Omega_0 = 1`` (or ``I``) in front of an archive moment array.

    The archived moments are ``Omega_1 .. Omega_N``; a leading ``Omega_0`` is
    added when the first element is not already the normalisation (so the
    function is idempotent on a sequence that already carries ``Omega_0``).
    A matrix moment array ``(N, d, d)`` is prepended with the identity.
    """
    moments = np.asarray(moments, dtype = np.complex128)
    if moments.ndim == 1:
        if moments.size and np.isclose(moments.flat[0], 1.0, rtol = 0.0,
                                       atol = 1e-14):
            return moments
        return np.concatenate(([1.0 + 0.0j], moments))
    unit = np.eye(moments.shape[1], dtype = np.complex128)
    if moments.shape[0] and np.allclose(moments[0], unit, rtol = 0.0,
                                        atol = 1e-14):
        return moments
    return np.concatenate((unit[None], moments), axis = 0)


def _mp_array(values, dps: int):
    with mp.workdps(dps):
        return [mp.mpc(v) for v in np.asarray(values,
                                              dtype = np.complex128).ravel()]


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


def _desc_shift(coeffs, gamma, precise: bool = False, dps: int = 50):
    """Taylor coefficients at ``gamma`` of a polynomial given in descending
    powers of ``z`` (i.e. the shifted polynomial in ``x = z - gamma``,
    returned as ascending powers of ``x``)."""
    coeffs = list(coeffs)
    n = len(coeffs)
    if precise:
        with mp.workdps(dps):
            gamma = mp.mpc(gamma)
            out = [mp.mpc(0)] * n
            for i, c in enumerate(coeffs):
                d = n - 1 - i
                for k in range(d + 1):
                    out[k] += (mp.mpc(c) * mp.binomial(d, k)
                               * gamma ** (d - k))
        return out
    gamma = complex(gamma)
    powers = [gamma ** j for j in range(n)]
    out = [0.0 + 0.0j] * n
    for i, c in enumerate(coeffs):
        d = n - 1 - i
        for k in range(d + 1):
            out[k] += complex(c) * math.comb(d, k) * powers[d - k]
    return out


def _taylor_divide(p, q, K: int, precise: bool = False, dps: int = 50):
    """First ``K`` Taylor coefficients of ``p(x) / q(x)`` at ``x = 0``."""
    if precise:
        with mp.workdps(dps):
            f = [mp.mpc(0)] * K
            for k in range(K):
                acc = mp.mpc(p[k]) if k < len(p) else mp.mpc(0)
                for j in range(1, k + 1):
                    if j < len(q):
                        acc -= mp.mpc(q[j]) * f[k - j]
                f[k] = acc / mp.mpc(q[0])
        return f
    f = [0.0 + 0.0j] * K
    q0 = complex(q[0])
    for k in range(K):
        acc = complex(p[k]) if k < len(p) else 0.0 + 0.0j
        for j in range(1, k + 1):
            if j < len(q):
                acc -= complex(q[j]) * f[k - j]
        f[k] = acc / q0
    return f


# ---------------------------------------------------------------------------
# moment Pade approximant of F(z)
# ---------------------------------------------------------------------------
def moment_pade(omega, M: int, precise: bool = False, dps: int = 50,
                scale: float = None):
    """``[M-1/M]`` Pade approximant of the resolvent from ``2M`` moments.

    ``omega`` is the normalised moment sequence ``Omega_0 .. Omega_{2M-1}``
    (``Omega_0 = 1``; use :func:`prepend_unit` for an archive array).  The
    returned ``p`` and ``q`` give

        F_M(z) = (p[0] z^{M-1} + ... + p[M-1])
                 / (z^M + q[1] z^{M-1} + ... + q[M]),

    both as descending-power coefficient arrays to be used with
    ``np.polyval``.  ``info`` carries the linear-system condition number and
    the residuals of the matched moment equations.

    The denominator solves the coefficient-matching system

        sum_{j=1}^{M} Omega_{M+r-j} b_j = -Omega_{M+r},  r = 0, ..., M-1,

    and the numerator is ``p = (q * omega[:M])[:M]``.  The system is built on
    the rescaled moments ``Omega_n / scale^n`` (``scale`` estimated from the
    moment growth unless given) and the resulting coefficients are rescaled
    back, which is essential for the spin-boson moment sequences.
    """
    omega = np.asarray(omega, dtype = np.complex128).ravel()
    if M < 1:
        raise ValueError(f"M must be positive; got {M}.")
    if omega.size < 2 * M:
        raise ValueError(
            f"the [M-1/M] Pade approximant needs 2*M = {2 * M} moments; "
            f"got {omega.size}.")
    if not np.isclose(omega[0], 1.0, rtol = 0.0, atol = 1e-14):
        raise ValueError(
            "the moment sequence must be normalised (Omega_0 = 1); "
            f"got Omega_0 = {omega[0]!r}.")

    lam = _estimate_scale(omega) if scale is None else float(scale)
    lam_pow = np.array([lam ** n for n in range(omega.size)])
    w = omega / lam_pow

    # coefficient-matching matrix and right-hand side (descending powers)
    A = np.array([[w[M + r - j] for j in range(1, M + 1)]
                  for r in range(M)], dtype = np.complex128)
    rhs = -w[M:2 * M]
    cond = float(np.linalg.cond(A)) if M > 1 else 1.0

    if precise:
        with mp.workdps(dps):
            Am = mp.matrix([[mp.mpc(A[r, c]) for c in range(M)]
                            for r in range(M)])
            bm = mp.matrix([mp.mpc(v) for v in rhs])
            b = [complex(v) for v in mp.lu_solve(Am, bm)]
    else:
        b = np.linalg.solve(A, rhs)
        b = [complex(v) for v in b]

    q = np.array([1.0 + 0.0j] + b, dtype = np.complex128)
    p = np.convolve(q, w[:M])[:M]
    # back to the physical variable: p_i * lam^i, q_j * lam^j
    p = p * lam_pow[:M]
    q = q * lam_pow[:M + 1]
    matched = np.array([omega[M + r] + sum(q[j] * omega[M + r - j]
                                           for j in range(1, M + 1))
                        for r in range(M)], dtype = np.complex128)
    info = {
        "M":             M,
        "scale":         lam,
        "condition":     cond,
        "matched":       matched,
        "match_residual": float(np.max(np.abs(matched)) / max(
            1.0, float(np.max(np.abs(omega[M:2 * M]))))),
    }
    return p, q, info


def resolvent_eval(omega, z, M: int = None, precise: bool = False,
                   dps: int = 50):
    """Evaluate the moments' Pade resolvent ``F_M(z)`` at ``z``."""
    omega = np.asarray(omega, dtype = np.complex128).ravel()
    M = (omega.size // 2) if M is None else M
    p, q, _ = moment_pade(omega, M, precise = precise, dps = dps)
    return np.polyval(p, z) / np.polyval(q, z)


def pade_taylor(p, q, gamma, K: int, precise: bool = False, dps: int = 50):
    """First ``K`` Taylor coefficients ``F^{(k)}(gamma)/k!`` of ``p/q``.

    The rational function is shifted to ``x = z - gamma`` and divided, so the
    derivatives are analytic (no finite differences).  Returns the list
    ``[f_0, ..., f_{K-1}]`` with ``f_k = F^{(k)}(gamma) / k!``.
    """
    shifted_p = _desc_shift(p, gamma, precise = precise, dps = dps)
    shifted_q = _desc_shift(q, gamma, precise = precise, dps = dps)
    return _taylor_divide(shifted_p, shifted_q, K, precise = precise,
                          dps = dps)


# ---------------------------------------------------------------------------
# shifted inverse moments and Cayley moments
# ---------------------------------------------------------------------------
def resolvent_R(omega, gamma, K: int, M: int = None, precise: bool = False,
                dps: int = 50):
    """``R_0 .. R_K`` with ``R_k = ((gamma I - G)^{-k} A, A)``.

    Uses ``R_0 = 1`` and ``R_k = (-1)^{k-1} f_{k-1}``, where ``f_{k-1}`` is
    the ``(k-1)``-th Taylor coefficient of ``F`` at ``gamma`` (the factorials
    of ``R_k = (-1)^{k-1}/(k-1)! F^{(k-1)}(gamma)`` cancel against the Taylor
    coefficients).
    """
    omega = np.asarray(omega, dtype = np.complex128).ravel()
    if K < 0:
        raise ValueError(f"K must be non-negative; got {K}.")
    M = (omega.size // 2) if M is None else M
    p, q, info = moment_pade(omega, M, precise = precise, dps = dps)
    f = pade_taylor(p, q, gamma, max(K, 1), precise = precise, dps = dps)
    R = np.zeros(K + 1, dtype = np.complex128)
    R[0] = 1.0 + 0.0j
    for k in range(1, K + 1):
        R[k] = ((-1) ** (k - 1)) * complex(f[k - 1])
    return R, info


# ---------------------------------------------------------------------------
# matrix (block) version: the operator-basis moment arrays
# ---------------------------------------------------------------------------
def _shift_matrix_poly(coeffs_desc, gamma):
    """Taylor coefficients of a matrix polynomial at ``gamma``.

    ``coeffs_desc`` is a list of ``d x d`` coefficient matrices in descending
    powers of ``z``; the result is the list in ascending powers of ``x = z -
    gamma``.
    """
    n = len(coeffs_desc)
    d = coeffs_desc[0].shape[0]
    gamma = complex(gamma)
    powers = [gamma ** j for j in range(n)]
    out = [np.zeros((d, d), dtype = np.complex128) for _ in range(n)]
    for i, C in enumerate(coeffs_desc):
        deg = n - 1 - i
        for k in range(deg + 1):
            out[k] += math.comb(deg, k) * powers[deg - k] * C
    return out


def _matrix_taylor_divide(p_asc, q_asc, K: int):
    """First ``K`` matrix Taylor coefficients of ``p(x) q(x)^{-1}`` at 0."""
    d = q_asc[0].shape[0]
    q0_inv = np.linalg.inv(q_asc[0])
    f = []
    for k in range(K):
        acc = (p_asc[k].copy() if k < len(p_asc)
               else np.zeros((d, d), dtype = np.complex128))
        for j in range(1, k + 1):
            if j < len(q_asc):
                acc -= f[k - j] @ q_asc[j]
        f.append(acc @ q0_inv)
    return f


def block_moment_pade(mu, M: int, scale: float = None):
    """``[M-1/M]`` right matrix Pade approximant of the matrix resolvent.

    ``mu`` is ``(N + 1, d, d)`` (``mu_0 = I``).  The denominator coefficients
    ``B_1 .. B_M`` solve the block coefficient-matching system
    ``sum_{j=1}^{M} mu_{M+r-j} B_j = -mu_{M+r}`` (``r = 0 .. M-1``) and the
    numerator is ``p_k = sum_{j=0}^{k} mu_{k-j} B_j`` (``k = 0 .. M-1``).
    Returns ``(pz, qz, info)`` with ``pz``/``qz`` lists of ``d x d`` matrices in
    descending powers of ``z`` (``qz[0] = I``).  The system is built on the
    rescaled moments ``mu_n / scale^n`` and rescaled back.
    """
    mu = np.asarray(mu, dtype = np.complex128)
    if mu.ndim != 3 or mu.shape[1] != mu.shape[2]:
        raise ValueError(f"mu must be (N + 1, d, d); got {mu.shape}.")
    N, d, _ = mu.shape
    if N < 2 * M:
        raise ValueError(
            f"the [M-1/M] block Pade needs 2*M = {2 * M} moments; got {N}.")
    lam = _estimate_scale(mu) if scale is None else float(scale)
    lam_pow = np.array([lam ** n for n in range(N)])
    w = mu / lam_pow[:, None, None]
    A = np.zeros((M * d, M * d), dtype = np.complex128)
    rhs = np.zeros((M * d, d), dtype = np.complex128)
    for r in range(M):
        k = M + r
        for j in range(1, M + 1):
            A[r * d:(r + 1) * d, (j - 1) * d:j * d] = w[k - j]
        rhs[r * d:(r + 1) * d, :] = -w[k]
    sol, *_ = np.linalg.lstsq(A, rhs, rcond = None)
    Bs = [np.eye(d, dtype = np.complex128)]
    Bs += [sol[j * d:(j + 1) * d, :] for j in range(M)]
    pz = []
    for k in range(M):
        acc = np.zeros((d, d), dtype = np.complex128)
        for j in range(0, min(k, M) + 1):
            acc += w[k - j] @ Bs[j]
        pz.append(acc)
    qz = Bs
    # back to the physical variable: p_k lam^k, B_j lam^j
    pz = [pz[k] * lam ** k for k in range(M)]
    qz = [qz[j] * lam ** j for j in range(M + 1)]
    matched = np.array([sum(np.linalg.norm(mu[M + r] + sum(
        mu[M + r - j] @ qz[j] for j in range(1, M + 1)))
        for r in range(M))])
    info = {
        "M":          M,
        "scale":      lam,
        "condition":  float(np.linalg.cond(A)),
        "rank":       int(np.linalg.matrix_rank(A)),
        "match_residual": float(matched[0] / max(
            1.0, float(np.linalg.norm(mu[M:2 * M])))),
    }
    return pz, qz, info


def block_cayley_from_moments(mu, gamma, N: int, M: int = None,
                              convention: str = "U"):
    """Cayley moments of a matrix moment array, from the block Pade resolvent.

    The matrix analogue of :func:`cayley_from_omega`: the shifted inverse
    moments ``R_k`` are the matrix Taylor coefficients of
    ``P(z) Q(z)^{-1}`` at ``gamma``, and
    ``mu_n = sum_k C(n,k) (-2 gamma)^k R_k``.
    """
    mu = np.asarray(mu, dtype = np.complex128)
    Nm, d, _ = mu.shape
    M = (Nm // 2) if M is None else M
    pz, qz, info = block_moment_pade(mu, M)
    p_asc = _shift_matrix_poly(pz, gamma)
    q_asc = _shift_matrix_poly(qz, gamma)
    f = _matrix_taylor_divide(p_asc, q_asc, max(N, 1))
    R = [np.eye(d, dtype = np.complex128)]
    for k in range(1, N + 1):
        R.append(((-1) ** (k - 1)) * f[k - 1])
    mu_c = np.zeros((N + 1, d, d), dtype = np.complex128)
    for n in range(N + 1):
        acc = np.zeros((d, d), dtype = np.complex128)
        for k in range(n + 1):
            acc += math.comb(n, k) * (-2.0 * complex(gamma)) ** k * R[k]
        mu_c[n] = acc
    if str(convention).upper() == "W":
        mu_c = mu_c * np.array([(-1) ** n for n in range(N + 1)]
                               )[:, None, None]
    return mu_c, info


def R_from_moments(omega, gamma, K: int):
    """``R_k`` from the Laurent coefficients, ``R_k = sum_m Omega_m
    C(m+k-1, k-1) gamma^{-m-k}``.

    This is the direct (non-Pade) expansion; it agrees with
    :func:`resolvent_R` in the large-``gamma`` regime and is used as a
    cross-check.
    """
    omega = np.asarray(omega, dtype = np.complex128).ravel()
    R = np.zeros(K + 1, dtype = np.complex128)
    R[0] = 1.0 + 0.0j
    for k in range(1, K + 1):
        R[k] = sum(omega[m] * math.comb(m + k - 1, k - 1) / gamma ** (m + k)
                   for m in range(omega.size))
    return R


def cayley_from_omega(omega, gamma, N: int, M: int = None,
                      convention: str = "U", precise: bool = False,
                      dps: int = 50):
    """Cayley moments ``mu_0 .. mu_N`` from the ordinary moments.

    ``mu_n = sum_{k=0}^{n} C(n,k) (-2 gamma)^k R_k`` are the moments of
    ``U_gamma = (G + gamma)(G - gamma)^{-1}``; with ``convention = "W"`` the
    moments of ``W_tau = -U_gamma`` (``gamma = 2 / tau``) are returned, which
    is ``(-1)^n mu_n``.  ``mu_0 = 1`` in both conventions.

    ``R_k`` comes from the ``[M-1/M]`` Pade approximant of the resolvent, so
    at most ``2M`` ordinary moments are used; ``M`` defaults to
    ``len(omega) // 2``.
    """
    convention = str(convention).upper()
    if convention not in ("U", "W"):
        raise ValueError(f"unknown convention {convention!r}; use 'U' or 'W'.")
    R, info = resolvent_R(omega, gamma, N, M, precise = precise, dps = dps)
    mu = np.zeros(N + 1, dtype = np.complex128)
    for n in range(N + 1):
        mu[n] = sum(math.comb(n, k) * (-2.0 * complex(gamma)) ** k * R[k]
                    for k in range(n + 1))
    if convention == "W":
        mu = mu * np.array([(-1) ** n for n in range(N + 1)])
    return mu, info


# ---------------------------------------------------------------------------
# Jacobi coefficients of the moment sequence (the J-fraction)
# ---------------------------------------------------------------------------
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


def generator_from_reduced(T, gamma, convention: str = "U"):
    """Invert the Cayley transform on a reduced representation.

    For ``T`` representing ``U_gamma`` the generator is
    ``gamma (T + I)(T - I)^{-1}``; for ``T`` representing ``W_tau = -U_gamma``
    it is ``gamma (T - I)(T + I)^{-1}``.  This is the
    ``G_M = gamma (T_M + I)(T_M - I)^{-1}`` reconstruction of the reduced
    dynamics, with a matrix ``T``.
    """
    convention = str(convention).upper()
    if convention not in ("U", "W"):
        raise ValueError(f"unknown convention {convention!r}; use 'U' or 'W'.")
    T = np.asarray(T, dtype = np.complex128)
    I = np.eye(T.shape[0], dtype = np.complex128)
    if convention == "U":
        return gamma * (T + I) @ np.linalg.inv(T - I)
    return gamma * (T - I) @ np.linalg.inv(T + I)


# %%
