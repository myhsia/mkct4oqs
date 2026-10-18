import os

import numpy as np

from fsutils import moments_filename, save_moments
from block_sparse.bath_basis import BathStringBasis, key_order, key_to_str
from block_sparse.block_L import BlockLiouvillian
from block_sparse.expval_bath_poly import expval_BathPoly

from tqdm import tqdm
from typing import Callable, List, Optional


def _case_tag(quantum: bool, anharmon: float) -> str:
    """Case tag (qhm/qah/chm/cah), as in moments.py."""
    if quantum and anharmon != 0:
        return "qah"
    if quantum:
        return "qhm"
    if anharmon != 0:
        return "cah"
    return "chm"


def block_moments(
    K_max: int,
    Nmax_Omega: int,
    Hs: np.ndarray,
    V: np.ndarray,
    mu: np.ndarray,
    sigma_0: np.ndarray,
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Optional[Callable[[str], complex]] = None,
    poly_coeffs: Optional[List[complex]] = None,
    dir: str = "./",
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    verbose: bool = True,
) -> List[complex]:
    """Moments Omega_n from the block-sparse Liouvillian.

    Builds the block-sparse matrix L whose block indices encode normally
    ordered bath strings truncated at total order K_max, then iterates
        x_{n+1} = L x_n ,   Omega_n = phi . x_n ,   x_0 = vec(mu) in the
    empty-string block, where phi encodes
        Tr(G_alpha mu sigma_0) / Tr(mu mu sigma_0) * <alpha>_beta .

    Returns the list [Omega_1, ..., Omega_Nmax_Omega] and writes it as the
    scalar moments ``moments_<case>.scl.npz`` under ``dir`` (the canonical
    ``fsutils`` schema: key ``moments``, native shape ``(Nmax_Omega,)``).
    """
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]  # H_SB = V q
    if expval_func is None:
        expval_func = lambda s: expval_BathPoly(s, theta_func, eta_func)

    # notice: a_0 V is absorbed into the system Hamiltonian
    Hsp = np.asarray(Hs) + poly_coeffs[-1] * np.asarray(V)

    L = BlockLiouvillian.build(
        K_max, Nmax_Omega, Hsp, V, poly_coeffs, theta_func,
        progress = verbose, quantum = quantum, anharmon = anharmon, beta = beta)

    basis = L.basis
    Ns = L.dim
    m = Ns * Ns

    # ------------------------------------------------------------------
    # projection covector phi
    # ------------------------------------------------------------------
    denominator = np.trace(mu @ mu @ sigma_0)
    X0 = np.asarray(mu) @ np.asarray(sigma_0)
    # Tr(G X0) = vec_F(G) . vec_F(X0^T)
    w = X0.T.reshape(-1, order = 'F')

    phi = np.zeros(len(basis) * m, dtype = np.complex128)
    for i, key in enumerate(tqdm(
            basis.keys, desc = "wick expectation values",
            disable = not verbose)):
        if key_order(key) % 2 != 0:
            continue  # Gaussian expectation of an odd string vanishes
        ev = expval_func(key_to_str(key))
        if ev == 0:
            continue
        phi[i * m:(i + 1) * m] = ev / denominator * w

    # ------------------------------------------------------------------
    # iterate x_{n+1} = L x_n, Omega_n = phi . x_n
    # ------------------------------------------------------------------
    # Assemble the global CSR matrix once: the C-level sparse matvec below is
    # orders of magnitude faster than the pure-Python triple loop for large
    # bases (identical operator; to_sparse() is verified against matvec()).
    A = L.to_sparse()

    x = np.zeros(len(basis) * m, dtype = np.complex128)
    i_empty = basis.index_of(((), ()))
    x[i_empty * m:(i_empty + 1) * m] = np.asarray(mu, dtype = np.complex128).reshape(-1, order = 'F')

    moments = []
    for order in range(1, Nmax_Omega + 1):
        x = A @ x
        Omega_n = np.dot(phi, x)
        moments.append(complex(Omega_n))

    save_moments(os.path.join(
        dir, moments_filename(_case_tag(quantum, anharmon), "scalar")), moments)

    return moments


def block_tensor_moments(
    K_max: int,
    Nmax_Omega: int,
    Hs: np.ndarray,
    V: np.ndarray,
    A_list: np.ndarray,
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Optional[Callable[[str], complex]] = None,
    poly_coeffs: Optional[List[complex]] = None,
    dir: str = "./",
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    verbose: bool = True,
) -> List[np.ndarray]:
    """Tensorial (matrix) moments Omega_n from the block-sparse Liouvillian.

    Same machinery as block_moments(), but the initial condition is a stack of
    `dim = A_list.shape[0]` system operators (the natural basis of Liouville
    space, e.g. the matrix units). The block state therefore carries an extra
    stack index, x_alpha[stack] = vec_F(G_alpha^{(stack)}), and each order is
    projected onto the operator basis:

        Omega_n[j, i] = sum_alpha <alpha>_beta * Tr(G_alpha^{(j)} A_i^dagger)
                      = sum_alpha ev_alpha * <X_alpha[j], conj(A_list[i])>_F

    (no sigma_0 and no normalization, matching the legacy
    SBGeneralTerm.project_to_A_list). The iteration uses the global CSR matrix
    from `BlockLiouvillian.to_sparse()` and carries the stack index as extra
    columns of the state. Returns [Omega_1, ..., Omega_Nmax_Omega] as
    (dim, dim) matrices and writes them as the matrix moments
    ``moments_<case>.mat.npz`` under ``dir`` (the canonical ``fsutils`` schema:
    key ``moments``, native shape ``(Nmax_Omega, dim, dim)``).
    """
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]  # H_SB = V q
    if expval_func is None:
        expval_func = lambda s: expval_BathPoly(s, theta_func, eta_func)

    A_list = np.asarray(A_list, dtype = np.complex128)
    dim = A_list.shape[0]

    # notice: a_0 V is absorbed into the system Hamiltonian
    Hsp = np.asarray(Hs) + poly_coeffs[-1] * np.asarray(V)

    L = BlockLiouvillian.build(
        K_max, Nmax_Omega, Hsp, V, poly_coeffs, theta_func,
        progress = verbose, quantum = quantum, anharmon = anharmon, beta = beta)

    basis = L.basis
    Ns = L.dim
    nb = len(basis)
    conjA = A_list.conj()

    # ------------------------------------------------------------------
    # bath expectation values, one per string
    # ------------------------------------------------------------------
    ev = np.zeros(nb, dtype = np.complex128)
    for i, key in enumerate(tqdm(
            basis.keys, desc = "wick expectation values",
            disable = not verbose)):
        if key_order(key) % 2 != 0:
            continue  # Gaussian expectation of an odd string vanishes
        ev[i] = expval_func(key_to_str(key))

    # ------------------------------------------------------------------
    # iterate x_{n+1} = L x_n, Omega_n[j, i] = sum_alpha ev_alpha
    # <X_alpha[j], conj(A_i)>_F
    # ------------------------------------------------------------------
    # Assemble the global CSR matrix once and carry the state as a dense
    # (N, dim) matrix: the `dim` Liouville-space stacks are just extra columns,
    # which scipy multiplies in C (identical operator; to_sparse() is verified
    # against matvec()). The state is only mapped back to block form for the
    # projection.
    A = L.to_sparse()
    m = Ns * Ns

    X = np.zeros((nb * m, dim), dtype = np.complex128)
    i_empty = basis.index_of(((), ()))
    X[i_empty * m:(i_empty + 1) * m] = A_list.transpose(0, 2, 1).reshape(m, dim)

    moments = []
    for order in range(1, Nmax_Omega + 1):
        X = A @ X
        blocks = np.stack(
            [L.vec_to_blocks(X[:, j]) for j in range(dim)], axis = 1)
        Y = np.einsum('b,bjdq->jdq', ev, blocks)
        Omega_n = np.einsum('jdq,idq->ji', Y, conjA)
        moments.append(Omega_n)

    save_moments(os.path.join(
        dir, moments_filename(_case_tag(quantum, anharmon), "matrix")), moments)

    return moments
