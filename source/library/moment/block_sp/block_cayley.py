# %%
"""Cayley moments from the block-sparse Liouvillian (the third moment engine).

The engine builds the same truncated generator as :mod:`block_moments` and
replaces the power iteration ``x_{n+1} = L x_n`` by the shifted linear solve of
the Cayley transform.

With ``G = L`` (the block-sparse Liouvillian, ``x' = L x``) and

    U_gamma = (G + gamma I) (G - gamma I)^{-1},
    W_tau   = -U_gamma = (I + tau G / 2)(I - tau G / 2)^{-1},  tau = 2 / gamma,

the moments are ``mu_n = phi . B_n`` with ``B_0`` the initial state and

    (G - gamma I) B_{n+1} = (G + gamma I) B_n                  (convention "U"),
    (I - tau G / 2) B_{n+1} = (I + tau G / 2) B_n              (convention "W"),

i.e. one sparse solve per moment.  The projector ``phi`` and the initial state
are exactly those of :func:`block_moments`, so ``mu_0`` is the same
normalisation (``1`` scalar, the identity matrix for the operator basis) and
the archive schema is unchanged.

Stability caveat (measured, see ``check_cayley.py``): the truncated
bath-string basis is not orthonormal, so the coefficient truncation is an
oblique projection and the compressed generator is not skew.  The shifted
iteration then amplifies any mode with ``Re lambda > 0``, because

    |(lambda + gamma) / (lambda - gamma)|^2 = 1 + 4 gamma Re(lambda)
                                              / |lambda - gamma|^2 > 1.

The engine therefore reports the solve residuals, the growth of ``|mu_n|`` and
an estimate of the largest Cayley growth factor (from the eigenvalues of ``G``
closest to ``+gamma``, obtained with the same LU factorisation).  The
dressed/orthonormal hierarchy is the stable variant; this module is the direct
one.
"""
import time

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import LinearOperator, eigs, gmres, splu

from qutils import detect_projection
from moment.block_sp.bath_basis import key_order, key_to_str
from moment.block_sp.block_L import BlockLiouvillian
from moment.block_sp.expval_bath_poly import expval_BathPoly

from tqdm import tqdm
from typing import Callable, List, Optional, Tuple


__all__ = ["build_block_liouvillian", "block_cayley"]


def build_block_liouvillian(
    Nmax: int,
    K_max: int,
    Hs: np.ndarray,
    V: np.ndarray,
    poly_coeffs: Optional[List[complex]] = None,
    theta_func = None,
    njobs: int = 1,
    innermax: int = 1,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    verbose: bool = True,
) -> Tuple[BlockLiouvillian, sps.csr_matrix]:
    """Build the truncated block-sparse Liouvillian and its CSR matrix.

    Shared by the Cayley and the direct-propagation diagnostics.  ``K_max`` is
    the bath-string truncation and ``Nmax`` the letter cap of the basis.
    """
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]
    Hsp = np.asarray(Hs) + poly_coeffs[-1] * np.asarray(V)
    L = BlockLiouvillian.build(
        K_max, Nmax, Hsp, V, poly_coeffs, theta_func,
        progress = verbose, quantum = quantum, anharmon = anharmon,
        beta = beta, njobs = njobs, innermax = innermax)
    L_csr = L.to_sparse()
    return L, L_csr


def _state_and_projector(
    L: BlockLiouvillian,
    A: np.ndarray,
    sigma_0,
    projection: str,
    expval_func,
    verbose: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Initial state and readout of the block hierarchy (as in block_moments).

    Returns ``(x0, phi, ev)``: the scalar projection uses the covector ``phi``;
    the matrix projection uses the per-string bath expectations ``ev``.
    """
    basis = L.basis
    nb = len(basis)
    m = L.dim * L.dim
    i_empty = basis.index_of(((), ()))

    if projection == "scalar":
        A = np.asarray(A)
        sigma_0 = np.asarray(sigma_0)
        denominator = np.trace(A @ A @ sigma_0)
        X0 = A @ sigma_0
        w = X0.T.reshape(-1, order = 'F')
        phi = np.zeros(nb * m, dtype = np.complex128)
        for i, key in enumerate(tqdm(
                basis.keys, desc = "wick expectation values",
                disable = not verbose)):
            if key_order(key) % 2 != 0:
                continue
            ev = expval_func(key_to_str(key))
            if ev == 0:
                continue
            phi[i * m:(i + 1) * m] = ev / denominator * w
        x0 = np.zeros(nb * m, dtype = np.complex128)
        x0[i_empty * m:(i_empty + 1) * m] = A.astype(np.complex128).reshape(
            -1, order = 'F')
        return x0, phi, None

    A = np.asarray(A)
    dim = A.shape[0]
    ev = np.zeros(nb, dtype = np.complex128)
    for i, key in enumerate(tqdm(
            basis.keys, desc = "wick expectation values",
            disable = not verbose)):
        if key_order(key) % 2 != 0:
            continue
        ev[i] = expval_func(key_to_str(key))
    x0 = np.zeros((nb * m, dim), dtype = np.complex128)
    x0[i_empty * m:(i_empty + 1) * m] = A.transpose(0, 2, 1).reshape(m, dim)
    return x0, None, ev


def _project(L: BlockLiouvillian, A: np.ndarray, state, phi, ev):
    """Project one hierarchy state onto the observable(s)."""
    if phi is not None:
        return complex(np.dot(phi, state))
    dim = A.shape[0]
    blocks = np.stack([L.vec_to_blocks(state[:, j]) for j in range(dim)],
                      axis = 1)
    Y = np.einsum('b,bjdq->jdq', ev, blocks)
    return np.einsum('jdq,idq->ji', Y, A.conj())


def _growth_factor(L_csr, lu, gamma, k: int = 6):
    """Largest ``|(lambda + gamma)/(lambda - gamma)|`` over the modes near gamma.

    The eigenvalues are found with shift-invert around ``gamma``, reusing the
    Cayley LU factorisation; ``nan`` is returned when the eigensolver fails.
    """
    n = L_csr.shape[0]
    if n <= k + 2:
        return float("nan"), np.array([])
    try:
        op = LinearOperator((n, n), matvec = lu.solve, dtype = np.complex128)
        vals = eigs(L_csr, k = k, sigma = gamma, OPinv = op, which = "LM",
                    maxiter = 200, tol = 1e-8, return_eigenvectors = False)
    except Exception:
        return float("nan"), np.array([])
    fac = np.abs((vals + gamma) / (vals - gamma))
    return float(np.max(fac)), vals


def block_cayley(
    Nmax_Omega: int,
    K_max: Optional[int],
    njobs: int,
    innermax: int,
    Hs: np.ndarray,
    V: np.ndarray,
    A: np.ndarray,
    sigma_0 = None,
    poly_coeffs: Optional[List[complex]] = None,
    theta_func: Optional[Callable[[int], complex]] = None,
    eta_func: Optional[Callable[[int], complex]] = None,
    expval_func: Optional[Callable[[str], complex]] = None,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    convention: str = "U",
    solver: str = "auto",
    rtol: float = 1e-11,
    eigs_check: bool = True,
    verbose: bool = True,
    timing: Optional[list] = None,
):
    """Cayley moments ``mu_1 .. mu_N`` of the truncated block hierarchy.

    Returns ``(moments, diagnostics)``.  ``moments`` mirrors the moment-archive
    schema (``mu_1 .. mu_N``; prepend ``mu_0 = 1`` for the reconstruction).
    ``diagnostics`` holds the shift ``gamma``, the convention, the solve
    residuals, the norm and moment growth, and the largest Cayley growth factor
    of the truncated generator.

    ``solver`` is ``"splu"`` (one sparse factorisation, many right-hand sides),
    ``"gmres"`` (matrix-free, diagonally preconditioned) or ``"auto"`` (LU for a
    projected size below 20000, GMRES above it).
    """
    convention = str(convention).upper()
    if convention not in ("U", "W"):
        raise ValueError(f"unknown convention {convention!r}; use 'U' or 'W'.")
    solver = str(solver).lower()
    if solver not in ("auto", "splu", "gmres"):
        raise ValueError(
            f"unknown solver {solver!r}; use 'auto', 'splu' or 'gmres'.")
    if gamma <= 0:
        raise ValueError(f"gamma must be positive; got {gamma}.")

    projection = detect_projection(A, sigma_0)
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]
    if K_max is None:
        K_max = (len(poly_coeffs) - 1) * Nmax_Omega
    if expval_func is None:
        expval_func = lambda s: expval_BathPoly(s, theta_func, eta_func)

    t_cpu = time.process_time()
    t_wall = time.perf_counter()

    L, L_csr = build_block_liouvillian(
        Nmax_Omega, K_max, Hs, V, poly_coeffs, theta_func, njobs, innermax,
        quantum = quantum, anharmon = anharmon, beta = beta, verbose = verbose)
    # the CSR form is all the iteration needs
    L.triples = []
    if solver == "auto":
        # the sparse LU fill-in is prohibitive on the large bath-string
        # hierarchies; switch to preconditioned GMRES above this size
        solver = "splu" if L_csr.shape[0] <= 20000 else "gmres"

    x0, phi, ev = _state_and_projector(
        L, A, sigma_0, projection, expval_func, verbose)
    mu0 = _project(L, A, x0, phi, ev)

    shift = complex(gamma) * 1.0
    if convention == "W":
        # (I - tau G / 2) B' = (I + tau G / 2) B, tau = 2 / gamma
        # == -[(G - gamma) B' = (G + gamma) B]
        sign = -1.0
    else:
        sign = 1.0
    A_shift = (L_csr - shift * sps.eye(L_csr.shape[0],
                                       format = "csr", dtype = np.complex128))

    if timing is not None:
        timing.append((0, time.process_time() - t_cpu,
                       time.perf_counter() - t_wall))

    residuals = []
    norms = [float(np.linalg.norm(x0.reshape(-1)))]
    moments = []
    state = x0.copy()
    lu = None
    inverse_diag = None
    if solver == "splu":
        lu = splu(A_shift.tocsc())
    else:
        inverse_diag = 1.0 / A_shift.diagonal()

    def _solve(rhs):
        if lu is not None:
            return lu.solve(rhs)
        pre = LinearOperator(A_shift.shape,
                             matvec = lambda x: inverse_diag * x)
        if rhs.ndim == 1:
            y, info = gmres(A_shift, rhs, M = pre, restart = 40, maxiter = 20,
                            rtol = rtol, atol = 0.0)
        else:
            y = np.empty_like(rhs)
            info = 0
            for j in range(rhs.shape[1]):
                y[:, j], info_j = gmres(A_shift, rhs[:, j], M = pre,
                                        restart = 40, maxiter = 20,
                                        rtol = rtol, atol = 0.0)
                info = max(info, info_j)
        if info:
            raise RuntimeError(f"GMRES failed in the Cayley solve (info={info}).")
        return y

    for order in range(1, Nmax_Omega + 1):
        rhs = L_csr @ state + shift * state
        nxt = sign * _solve(rhs)
        if solver == "splu":
            res = np.linalg.norm(A_shift @ nxt - sign * rhs)
            res /= max(np.linalg.norm(rhs), 1e-300)
            residuals.append(float(res))
        state = nxt
        moments.append(_project(L, A, state, phi, ev))
        norms.append(float(np.linalg.norm(state.reshape(-1))))
        if timing is not None:
            timing.append((order, time.process_time() - t_cpu,
                           time.perf_counter() - t_wall))

    if projection == "matrix":
        # the operator basis spans the (4, d, d) system operators, so the
        # moment array is indexed by the basis operators (as in block_moments)
        d = A.shape[0]
        mu_arr = np.array(moments).reshape(Nmax_Omega, d, d)
        growth_mu = float(np.max(np.abs(mu_arr))) / max(
            1.0, float(np.max(np.abs(mu0))))
    else:
        mu_arr = np.array(moments, dtype = np.complex128)
        growth_mu = float(np.max(np.abs(mu_arr))) / max(
            1.0, float(np.abs(mu0)))

    growth, eigvals = (float("nan"), np.array([]))
    if eigs_check and lu is not None:
        growth, eigvals = _growth_factor(L_csr, lu, shift, k = 6)

    # exact shifted inverse moments R_k = phi . (gamma I - G)^-k B_0, from the
    # same factorisation; they make the binomial identity mu_n = sum_k
    # C(n,k) (-2 gamma)^k R_k checkable and give the resolvent route a
    # reference that does not depend on a Pade approximant.
    resolvent_moments = []
    if lu is not None:
        y = x0.copy()
        for _k in range(1, Nmax_Omega + 1):
            y = -_solve(y)
            resolvent_moments.append(_project(L, A, y, phi, ev))

    diagnostics = {
        "gamma":       float(gamma),
        "convention":  convention,
        "solver":      solver,
        "projection":  projection,
        "n_strings":   int(len(L.basis)),
        "dimension":   int(L_csr.shape[0]),
        "nnz":         int(L_csr.nnz),
        "mu0":         mu0,
        "residual":    residuals,
        "max_residual": float(np.max(residuals)) if residuals else 0.0,
        "norm_growth": float(np.max(norms) / max(norms[0], 1e-300))
                       if norms else 1.0,
        "moment_growth": growth_mu,
        "cayley_growth": growth,
        "eigenvalues_near_shift": eigvals,
        "resolvent_R": resolvent_moments,
    }
    return list(mu_arr) if projection == "matrix" else [
        complex(v) for v in mu_arr], diagnostics


# %%
