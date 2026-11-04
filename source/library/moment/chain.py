# %%
"""Star-to-chain mapping of a discrete harmonic bath (the MPS prerequisite).

The star bath

    H_B = sum_j omega_j a_j^dagger a_j,
    H_SB = S * sum_j c_j q_j,          q_j = (a_j + a_j^dagger)/sqrt(2 omega_j)

couples the system to *every* mode.  In the single-excitation subspace its
position operator is the ``M x M`` matrix ``diag(omega)`` with the coupling
vector ``c``, so a Lanczos tridiagonalisation started from ``c`` gives an
equivalent one-dimensional chain

    H_chain = sum_n eps_n b_n^dagger b_n
              + sum_n t_n (b_n^dagger b_{n+1} + h.c.),
    H_SB    = S * ||c|| * x_0,

with the same single-excitation spectrum and the same coupling norm: for every
function ``f``,

    sum_j c_j^2 f(omega_j) = ||c||^2 sum_n w_n f(E_n),

where ``E_n``/``w_n`` are the eigenvalues and the first-component weights of the
tridiagonal matrix.  For a discrete bath the mapping is exact (a similarity
transform); for a continuum it is the standard first step of a
chain/tensor-network representation, where the nearest-neighbour structure is
what allows a bond-dimension truncation (an MPS/TDVP propagation) instead of a
per-mode total-degree cutoff.

The chain coefficients are the ones the MPS construction needs; the tensor
network itself is not part of this module.
"""
import numpy as np


__all__ = ["star_to_chain", "chain_spectral", "chain_weights"]


def star_to_chain(omega, c, tol: float = 1e-14):
    """Lanczos chain coefficients of the star bath.

    ``omega``/``c`` are the mode frequencies and the couplings of
    ``H_SB = S sum_j c_j q_j``.  Returns ``(eps, t, norm, V)``: the on-site
    energies ``eps`` (M,), the hoppings ``t`` (M-1,), the coupling norm
    ``||c||``, and the Lanczos basis ``V`` (M, M) whose columns are the chain
    orbitals expressed in the mode basis.

    The recurrence is the standard three-term Lanczos one,
    ``beta_{n+1} q_{n+1} = (H - alpha_n) q_n - beta_n q_{n-1}``, with
    ``q_0 = c / ||c||`` and full reorthogonalisation (the single-excitation
    space is small, so the extra cost is negligible and the basis stays
    orthonormal).
    """
    omega = np.asarray(omega, dtype = np.float64)
    c = np.asarray(c, dtype = np.float64)
    if omega.shape != c.shape:
        raise ValueError(f"omega and c must have the same shape; "
                         f"got {omega.shape} and {c.shape}.")
    M = omega.size
    norm = float(np.linalg.norm(c))
    if norm < tol:
        raise ValueError("the coupling vector is zero.")
    H = np.diag(omega)
    V = np.zeros((M, M), dtype = np.float64)
    eps = np.zeros(M, dtype = np.float64)
    t = np.zeros(max(M - 1, 0), dtype = np.float64)
    q_prev = np.zeros(M, dtype = np.float64)
    q = c / norm
    beta_prev = 0.0
    for n in range(M):
        V[:, n] = q
        w = H @ q - beta_prev * q_prev
        eps[n] = float(q @ w)
        w = w - eps[n] * q
        # full reorthogonalisation against the basis built so far
        w = w - V[:, :n + 1] @ (V[:, :n + 1].T @ w)
        beta = float(np.linalg.norm(w))
        if n < M - 1:
            if beta < tol:
                # the Krylov space closed early (degenerate/decoupled modes)
                beta = 0.0
                q_next = np.zeros(M, dtype = np.float64)
            else:
                q_next = w / beta
            t[n] = beta
        q_prev, q = q, (q_next if n < M - 1 else np.zeros(M))
        beta_prev = beta
    return eps, t, norm, V


def chain_weights(eps, t, norm: float = 1.0):
    """Eigenvalues and first-orbital weights of the chain.

    Returns ``(E, w)`` such that ``sum_j c_j^2 f(omega_j) =
    norm^2 sum_n w_n f(E_n)``.
    """
    eps = np.asarray(eps, dtype = np.float64)
    t = np.asarray(t, dtype = np.float64)
    M = eps.size
    T = np.diag(eps)
    if M > 1:
        T += np.diag(t, 1) + np.diag(t, -1)
    E, V = np.linalg.eigh(T)
    w = V[0, :] ** 2
    return E, norm ** 2 * w


def chain_spectral(eps, t, norm: float, z, weights_only: bool = False):
    """Chain resolvent ``norm^2 <0|(z - T)^{-1}|0>``.

    Equals the star resolvent ``sum_j c_j^2 / (z - omega_j)``; useful as an
    exact check of the mapping and as the object a continued-fraction/MPS
    representation approximates.
    """
    eps = np.asarray(eps, dtype = np.float64)
    t = np.asarray(t, dtype = np.float64)
    z = np.asarray(z, dtype = np.complex128)
    M = eps.size
    if M == 1:
        out = norm ** 2 / (z - eps[0])
        return out
    # backward continued fraction: f_n = 1 / (z - eps_n - t_n^2 f_{n+1})
    f = np.zeros_like(z)
    for n in range(M - 1, -1, -1):
        denom = z - eps[n]
        if n < M - 1:
            denom = denom - t[n] ** 2 * f
        f = 1.0 / denom
    out = norm ** 2 * f
    if weights_only:
        return out.real
    return out


# %%
