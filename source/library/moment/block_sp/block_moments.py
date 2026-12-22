import time

import numpy as np

from qutils import detect_projection
from moment import cpu_agg
from moment.block_sp.bath_basis import BathStringBasis, key_order, key_to_str
from moment.block_sp.block_L import BlockLiouvillian
from moment.block_sp.expval_bath_poly import expval_BathPoly

from tqdm import tqdm
from typing import Callable, List, Optional


def block_moments(
    Nmax_Omega: int,
    K_max: Optional[int],
    njobs: int,
    innermax: int,
    Hs: np.ndarray,
    V: np.ndarray,
    A: np.ndarray,
    sigma_0: Optional[np.ndarray] = None,
    poly_coeffs: Optional[List[complex]] = None,
    theta_func: Optional[Callable[[int], complex]] = None,
    eta_func: Optional[Callable[[int], complex]] = None,
    expval_func: Optional[Callable[[str], complex]] = None,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    verbose: bool = True,
    timing: Optional[list] = None,
) -> List[complex]:
    """Moments Omega_n from the block-sparse Liouvillian (both projections).

    Builds the block-sparse matrix L whose block indices encode normally
    ordered bath strings truncated at total order K_max, then iterates
    ``x_{n+1} = L x_n`` and projects each order.  The projection mode is
    inferred from the shape of ``A`` / ``sigma_0`` (see ``detect_projection``):

    - scalar, ``A = mu`` (d, d) with ``sigma_0`` (d, d): the projection covector
      is ``Tr(G_alpha mu sigma_0) / Tr(mu mu sigma_0) * <alpha>`` and
      ``Omega_n = phi . x_n``;
    - matrix, ``A = A_list`` (N, d, d): the state carries one extra stack column
      per operator and each order is projected onto the basis,
      ``Omega_n[j, i] = sum_alpha <alpha> Tr(G_alpha^{(j)} A_i^dagger)``.

    Returns ``[Omega_1, ..., Omega_Nmax_Omega]`` (complex scalars for the scalar
    projection, ``(d, d)`` matrices for the matrix one) without any IO; the
    driver writes it in the canonical ``fsutils`` moments archive.
    """
    projection = detect_projection(A, sigma_0)
    A = np.asarray(A)
    cpu_agg.reset()
    t_cpu = time.process_time()
    t_wall = time.perf_counter()

    def cpu_since():
        return time.process_time() - t_cpu + cpu_agg.extra()

    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]  # H_SB = V q
    if K_max is None:
        # bath-string truncation: exact for the first Nmax_Omega moments
        K_max = (len(poly_coeffs) - 1) * Nmax_Omega
    if expval_func is None:
        expval_func = lambda s: expval_BathPoly(s, theta_func, eta_func)

    # notice: a_0 V is absorbed into the system Hamiltonian
    Hsp = np.asarray(Hs) + poly_coeffs[-1] * np.asarray(V)

    L = BlockLiouvillian.build(
        K_max, Nmax_Omega, Hsp, V, poly_coeffs, theta_func,
        progress = verbose, quantum = quantum, anharmon = anharmon, beta = beta,
        njobs = njobs, innermax = innermax)

    basis = L.basis
    Ns = L.dim
    m = Ns * Ns
    nb = len(basis)
    i_empty = basis.index_of(((), ()))

    # Assemble the global CSR matrix once: the C-level sparse matvec below is
    # orders of magnitude faster than the pure-Python triple loop for large
    # bases (identical operator; to_sparse() is verified against matvec()).
    L_csr = L.to_sparse()
    # the CSR form is all the iteration needs; drop the (large) triple list to
    # keep each parallel worker's memory down
    L.triples = []

    if projection == "scalar":
        # --------------------------------------------------------------
        # projection covector phi
        # --------------------------------------------------------------
        denominator = np.trace(A @ A @ np.asarray(sigma_0))
        X0 = A @ np.asarray(sigma_0)
        # Tr(G X0) = vec_F(G) . vec_F(X0^T)
        w = X0.T.reshape(-1, order = 'F')

        phi = np.zeros(nb * m, dtype = np.complex128)
        for i, key in enumerate(tqdm(
                basis.keys, desc = "wick expectation values",
                disable = not verbose)):
            if key_order(key) % 2 != 0:
                continue  # Gaussian expectation of an odd string vanishes
            ev = expval_func(key_to_str(key))
            if ev == 0:
                continue
            phi[i * m:(i + 1) * m] = ev / denominator * w

        # --------------------------------------------------------------
        # iterate x_{n+1} = L x_n, Omega_n = phi . x_n
        # --------------------------------------------------------------
        if timing is not None:
            timing.append((0, cpu_since(), time.perf_counter() - t_wall))
        x = np.zeros(nb * m, dtype = np.complex128)
        x[i_empty * m:(i_empty + 1) * m] = A.astype(np.complex128).reshape(-1, order = 'F')

        moments = []
        for order in range(1, Nmax_Omega + 1):
            x = L_csr @ x
            moments.append(complex(np.dot(phi, x)))
            if timing is not None:
                timing.append((order, cpu_since(),
                               time.perf_counter() - t_wall))

        return moments

    # --------------------------------------------------------------
    # matrix projection: one extra stack column per operator
    # --------------------------------------------------------------
    dim = A.shape[0]
    conjA = A.conj()

    # bath expectation values, one per string
    ev = np.zeros(nb, dtype = np.complex128)
    for i, key in enumerate(tqdm(
            basis.keys, desc = "wick expectation values",
            disable = not verbose)):
        if key_order(key) % 2 != 0:
            continue  # Gaussian expectation of an odd string vanishes
        ev[i] = expval_func(key_to_str(key))

    # carry the state as a dense (nb*m, dim) matrix: the `dim` Liouville-space
    # stacks are just extra columns, which scipy multiplies in C; the state is
    # only mapped back to block form for the projection.
    if timing is not None:
        timing.append((0, cpu_since(), time.perf_counter() - t_wall))
    X = np.zeros((nb * m, dim), dtype = np.complex128)
    X[i_empty * m:(i_empty + 1) * m] = A.transpose(0, 2, 1).reshape(m, dim)

    moments = []
    for order in range(1, Nmax_Omega + 1):
        X = L_csr @ X
        blocks = np.stack(
            [L.vec_to_blocks(X[:, j]) for j in range(dim)], axis = 1)
        Y = np.einsum('b,bjdq->jdq', ev, blocks)
        moments.append(np.einsum('jdq,idq->ji', Y, conjA))
        if timing is not None:
            timing.append((order, cpu_since(),
                           time.perf_counter() - t_wall))

    return moments
