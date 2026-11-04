# %%
"""Discrete Cayley-MKCT: memory kernel and recurrence in the Cayley index.

The Cayley-transformed propagator ``W_tau = -U_gamma`` evolves the auxiliary
operators ``B_m = W_tau^m A``.  With ``ell(X) = (X, A)``, ``P = A ell`` and
``Q = I - P``, the projected algebra gives the exact discrete memory equation

    C_{m+1} = nu_1 C_m + sum_{j=0}^{m-1} k_j C_{m-1-j},
    k_j     = ell[W_tau (Q W_tau)^j Q W_tau A],

with the auxiliary kernels ``K_n^{[m]} = ell[W_tau^n (Q W_tau)^m Q W_tau A]``
and the recursion

    K_n^{[m+1]} = K_{n+1}^{[m]} - nu_n K_1^{[m]},
    K_n^{[0]}   = nu_{n+1} - nu_n nu_1,       k_j = K_1^{[j]}.

The same kernel is the block form ``k_j = b^T D^j c`` of the reduced operator
``T_M = [[a, b^T], [c, D]]`` in the correlated-variable / auxiliary-variable
partition (first row and column of the reduced Cayley operator).

Both constructions are implemented; the module also returns the discrete
correlation sequence ``C_m``, which equals ``nu_m`` exactly for an untruncated
moment sequence (the recurrence is an identity), so it is a consistency check
for the two kernel routes.
"""
import numpy as np
from numpy.typing import NDArray


__all__ = [
    "kernel_initial",
    "memory_kernel",
    "discrete_dynamics",
    "memory_kernel_from_T",
]


def kernel_initial(nu, n_max: int) -> NDArray[np.complex128]:
    """``K_n^{[0]} = nu_{n+1} - nu_n nu_1`` for ``n = 1 .. n_max``.

    ``nu`` is ``nu_0 .. nu_N`` (``nu_0 = 1``); the returned array is indexed
    by ``n`` (element 0 is unused and set to zero).
    """
    nu = np.asarray(nu, dtype = np.complex128).ravel()
    if n_max + 2 > nu.size:
        raise ValueError(
            f"kernel_initial(n_max = {n_max}) needs nu_0 .. nu_{n_max + 1} "
            f"({n_max + 2} values); got {nu.size}.")
    K = np.zeros(n_max + 1, dtype = np.complex128)
    for n in range(1, n_max + 1):
        K[n] = nu[n + 1] - nu[n] * nu[1]
    return K


def memory_kernel(nu, j_max: int) -> NDArray[np.complex128]:
    """``k_0 .. k_{j_max}`` from the auxiliary-kernel recursion.

    ``nu`` must carry ``nu_0 .. nu_{j_max + 2}``.
    """
    nu = np.asarray(nu, dtype = np.complex128).ravel()
    if j_max + 3 > nu.size:
        raise ValueError(
            f"memory_kernel(j_max = {j_max}) needs nu_0 .. nu_{j_max + 2} "
            f"({j_max + 3} values); got {nu.size}.")
    n_max = j_max + 1
    K = kernel_initial(nu, n_max)
    k = np.zeros(j_max + 1, dtype = np.complex128)
    k[0] = K[1]
    for m in range(1, j_max + 1):
        new = np.zeros_like(K)
        for n in range(1, n_max - m + 1):
            new[n] = K[n + 1] - nu[n] * K[1]
        K = new
        k[m] = K[1]
    return k


def discrete_dynamics(nu, m_max: int) -> NDArray[np.complex128]:
    """``C_0 .. C_{m_max}`` of the discrete memory equation.

    For a complete moment sequence the recurrence returns ``C_m = nu_m``
    exactly, so the result doubles as a consistency check of the kernel.
    """
    nu = np.asarray(nu, dtype = np.complex128).ravel()
    if m_max + 1 > nu.size:
        raise ValueError(
            f"discrete_dynamics(m_max = {m_max}) needs nu_0 .. nu_{m_max} "
            f"({m_max + 1} values); got {nu.size}.")
    if m_max < 0:
        raise ValueError(f"m_max must be non-negative; got {m_max}.")
    C = np.zeros(m_max + 1, dtype = np.complex128)
    C[0] = nu[0]
    if m_max == 0:
        return C
    k = memory_kernel(nu, max(0, m_max - 2))
    for m in range(1, m_max + 1):
        acc = nu[1] * C[m - 1]
        for j in range(0, m - 1):
            acc += k[j] * C[m - 2 - j]
        C[m] = acc
    return C


def memory_kernel_from_T(T, j_max: int) -> NDArray[np.complex128]:
    """``k_j = b^T D^j c`` of the reduced operator ``T = [[a, b^T], [c, D]]``.

    The first row and column of ``T`` are the correlated variable; the rest is
    the auxiliary block ``D``.
    """
    T = np.asarray(T, dtype = np.complex128)
    if T.ndim != 2 or T.shape[0] != T.shape[1]:
        raise ValueError(f"T must be a square matrix; got shape {T.shape}.")
    if T.shape[0] < 2:
        raise ValueError("T must have at least one auxiliary variable.")
    b = T[0, 1:]
    c = T[1:, 0]
    D = T[1:, 1:]
    k = np.zeros(j_max + 1, dtype = np.complex128)
    vec = c.copy()
    for j in range(j_max + 1):
        k[j] = b @ vec
        vec = D @ vec
    return k


# %%
