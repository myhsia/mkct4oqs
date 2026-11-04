# %%
"""Thermally dressed (orthonormal) operator hierarchy for the harmonic bath.

The bare bath-string basis of :mod:`moment.block_sp` is not orthonormal, so its
degree truncation is an oblique projection and the compressed Liouvillian is not
skew; the Cayley iteration then amplifies every mode with ``Re lambda > 0``
(measured in ``check_cayley.py``).  The cure of the derivation recorded in
``bibliography/08-cayley/Calculating Cayley Moments.md`` is the Gaussian-dressed
basis

    F_alpha = O_alpha P_alpha(q, p) rho_B,

whose Hilbert-Schmidt overlap is a Gaussian average at ``2 beta`` and whose
truncation is a true orthogonal projection.  In the doubled (Bogoliubov)
oscillator representation the dressed basis is orthonormal by construction:
each physical mode carries a forward and a backward occupation index, the
operator-space vacuum represents ``rho_B / ||rho_B||_HS`` and the Bogoliubov
factors use ``nbar(2 beta omega)``.  The hierarchy is truncated by the total
degree ``K``.

The construction, the shifted Cayley solve and the reconstruction are those
validated in ``bibliography/08-cayley/continuum_bath_benchmark/`` for a
two-mode and a discretized Ohmic bath.  It is exact for the quantum harmonic
bath; the anharmonic (quartic) and classical branches are not Gaussian, so the
dressed metric is not exact there and this module does not implement them.

Conventions
-----------
The spectral discretization is the library one (:func:`qutils.discretize`):
``sum_j c_j^2 f(omega_j) = (2/pi) int J f`` and the system-bath coupling is
``V * sum_j c_j (a_j + a_j^dagger) / sqrt(2 omega_j)``, so the Pauli-Feynman
coupling constant is ``g_j = c_j / sqrt(2 omega_j)``.  ``Hs`` and ``V`` are the
``(d, d)`` system operators in the *half* convention of the benchmark
(``Hs = (epsilon/2) sigma_z + (Delta/2) sigma_x``, ``V = sigma_z``); the
generator is ``G = i [H, .]``, so ``C(t) = Tr[A e^{iHt}(A rho_0) e^{-iHt}]``
with ``rho_0 = I_s/2 (x) rho_B`` is ``ell exp(t G) b``.
"""
import itertools as it
from bisect import bisect_right
from functools import reduce
from math import comb

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import LinearOperator, expm_multiply, gmres, splu

from qutils import Pauli


__all__ = [
    "spin_map",
    "build_dressed",
    "cayley_moments",
    "propagate",
    "exact_dynamics",
    "discrete_dephasing",
]


# 1. spin algebra
_PAULI = np.array([np.eye(2), Pauli("x"), Pauli("y"), Pauli("z")],
                  dtype = np.complex128)
_OBS_INDEX = {"x": 1, "y": 2, "z": 3}


def spin_map(mat, right: bool = False):
    """Matrix of ``op -> mat @ op`` (or ``op -> op @ mat``) in the Pauli basis.

    Element ``(b, a)`` is the coefficient of ``P_b`` in ``mat @ P_a`` (left) or
    ``P_a @ mat`` (right), i.e. ``Tr(P_b mat P_a) / 2`` and
    ``Tr(P_b P_a mat) / 2``.
    """
    out = np.empty((4, 4), dtype = np.complex128)
    for b in range(4):
        for a in range(4):
            op = _PAULI[a] @ mat if right else mat @ _PAULI[a]
            out[b, a] = np.trace(_PAULI[b] @ op) / 2.0
    return out


# 2. the dressed hierarchy
def build_dressed(omega, c, Hs, V, beta: float, K: int, obs: str = "z",
                  pure: bool = False, check: bool = True):
    """Build the thermally dressed Hilbert-Schmidt hierarchy.

    ``omega``/``c`` are the discretized modes, ``Hs``/``V`` the system operators
    (half convention), ``beta`` the inverse temperature and ``K`` the total
    degree.  ``obs`` selects the measured Pauli (``"x"``, ``"y"`` or ``"z"``);
    with ``pure = True`` the decoupled off-diagonal (pure-dephasing) sector is
    built instead (``V = sigma_z``, ``A = sigma_x``).

    Returns ``{"G", "b", "ell", ...}`` with ``G = i[H, .]`` anti-Hermitian, and
    the initial vector and readout normalized so that ``ell @ b = 1``.
    """
    omega = np.asarray(omega, dtype = np.float64)
    c = np.asarray(c, dtype = np.float64)
    M = omega.size
    n_modes = 2 * M
    g = c / np.sqrt(2.0 * omega)

    states = [s for d in range(K + 1)
              for s in it.combinations_with_replacement(range(n_modes), d)]
    index = {s: i for i, s in enumerate(states)}
    dim_b = len(states)
    frequency = np.repeat(omega, 2) * np.tile([1.0, -1.0], M)
    diagonal = np.array([sum(frequency[list(s)]) if s else 0.0
                         for s in states])

    x = 2.0 * beta * omega
    nb = 1.0 / np.expm1(x)
    cosh, sinh = np.sqrt(nb + 1.0), np.sqrt(nb)
    left_coeff = np.column_stack([g * cosh, g * sinh]).ravel()
    right_coeff = np.column_stack([g * sinh, g * cosh]).ravel()

    n_edges = n_modes * comb(n_modes + K - 1, K - 1)
    row = np.empty(2 * n_edges, dtype = np.int32)
    col = np.empty(2 * n_edges, dtype = np.int32)
    dl = np.empty(2 * n_edges, dtype = np.complex128)
    dr = np.empty(2 * n_edges, dtype = np.complex128)
    ptr = 0
    for j, st in enumerate(states):
        if len(st) == K:
            break
        for mode in range(n_modes):
            p = bisect_right(st, mode)
            dest = st[:p] + (mode,) + st[p:]
            i = index[dest]
            factor = np.sqrt(st.count(mode) + 1)
            row[ptr:ptr + 2] = (i, j)
            col[ptr:ptr + 2] = (j, i)
            dl[ptr:ptr + 2] = factor * left_coeff[mode]
            dr[ptr:ptr + 2] = factor * right_coeff[mode]
            ptr += 2
    if ptr != 2 * n_edges:
        raise RuntimeError("dressed edge count mismatch.")

    paired = np.array([all(st.count(mode) == st.count(mode ^ 1)
                           for mode in set(st)) for st in states])
    del index, states

    if pure:
        # decoupled off-diagonal spin sector; Hamiltonian diagonal i*(+eps/2)
        eps = 2.0 * Hs[1, 1].real
        L = (sps.diags(1j * (diagonal + eps), format = "csr")
             + 1j * sps.coo_matrix((dl + dr, (row, col)),
                                   shape = (dim_b, dim_b)).tocsr())
        b = np.zeros(dim_b, dtype = np.complex128)
        b[0] = 1.0
        ell = paired.astype(np.complex128)
    else:
        BL = sps.coo_matrix((dl, (row, col)), shape = (dim_b, dim_b)).tocsr()
        BR = sps.coo_matrix((dr, (row, col)), shape = (dim_b, dim_b)).tocsr()
        ls = spin_map(Hs) - spin_map(Hs, right = True)
        L = (sps.kron(sps.diags(diagonal), sps.eye(4), format = "csr")
             + sps.kron(sps.eye(dim_b), sps.csr_matrix(ls), format = "csr")
             + sps.kron(BL, sps.csr_matrix(spin_map(V)), format = "csr")
             - sps.kron(BR, sps.csr_matrix(spin_map(V, right = True)),
                        format = "csr"))
        G = (1j * L).tocsr()
        k = _OBS_INDEX[str(obs).lower()]
        b = np.zeros(4 * dim_b, dtype = np.complex128)
        b[k] = 1.0
        ell = np.zeros(4 * dim_b, dtype = np.complex128)
        ell[k::4] = paired
        G.eliminate_zeros()
        if check:
            _assert_skew(G)
        return {"G": G, "b": b, "ell": ell, "dim_bath": dim_b,
                "dim": G.shape[0], "nnz": G.nnz}

    del row, col, dl, dr
    L.eliminate_zeros()
    if check:
        _assert_skew(L)
    return {"G": L, "b": b, "ell": ell, "dim_bath": dim_b,
            "dim": L.shape[0], "nnz": L.nnz}


def _assert_skew(G, tol: float = 1e-12):
    defect = G + G.conj().T
    if defect.nnz:
        scale = max(1.0, float(np.max(np.abs(G.data))) if G.nnz else 1.0)
        err = float(np.max(np.abs(defect.data))) / scale
        if err > tol:
            raise RuntimeError(
                "the dressed hierarchy generator is not anti-Hermitian "
                f"(relative defect {err:.2e}).")


# 3. propagation and Cayley moments
def propagate(G, b, ell, times):
    """``C(t) = ell exp(t G) b`` by sparse exponential action."""
    times = np.asarray(times, dtype = np.float64)
    values = [complex(ell @ b)]
    state = b.copy()
    stride = 10
    for start in range(0, len(times) - 1, stride):
        stop = min(start + stride, len(times) - 1)
        out = expm_multiply(G, state, start = 0.0,
                            stop = times[stop] - times[start],
                            num = stop - start + 1)
        values.extend(out[1:] @ ell)
        state = out[-1].copy()
    return np.array(values)


def cayley_moments(G, b, ell, gamma: float, N: int, solver: str = "splu",
                   rtol: float = 1e-11):
    """Cayley moments ``mu_0 .. mu_N`` and their stability diagnostics.

    One shifted solve ``(G - gamma) B_{n+1} = (G + gamma) B_n`` per order (the
    ``U_gamma`` convention).  ``norm_defect`` is the drift of ``||B_n||``: it is
    the numerical contraction test, and it stays at round-off for the
    orthonormal dressed basis.
    """
    n = G.shape[0]
    A = (G - gamma * sps.eye(n, format = "csr",
                             dtype = np.complex128)).tocsc()
    mu = [complex(ell @ b)]
    state = b.astype(np.complex128).copy()
    norm0 = np.linalg.norm(state)
    norm_defect = 0.0
    residual = 0.0
    lu = splu(A) if solver == "splu" else None
    if lu is None:
        inverse_diag = 1.0 / A.diagonal()
        pre = LinearOperator(A.shape, matvec = lambda x: inverse_diag * x)
    for _ in range(N):
        rhs = G @ state + gamma * state
        if lu is not None:
            nxt = lu.solve(rhs)
            residual = max(residual, float(
                np.linalg.norm(A @ nxt - rhs) / max(np.linalg.norm(rhs),
                                                    1e-300)))
        else:
            nxt, info = gmres(A, rhs, M = pre, restart = 40, maxiter = 30,
                              rtol = rtol, atol = 0.0)
            if info:
                raise RuntimeError(f"GMRES failed in the Cayley solve ({info}).")
        state = nxt
        mu.append(complex(ell @ state))
        norm_defect = max(norm_defect,
                          float(abs(np.linalg.norm(state) - norm0)))
    return np.array(mu), {"residual": residual, "norm_defect": norm_defect,
                          "norm_growth": float(np.linalg.norm(state) / norm0)}


# 4. independent references
def _op_on(site_op, d, levels, M, site):
    """``I (x) ... (x) site_op (x) ... (x) I`` with the spin as site 0."""
    mats = [np.eye(d)] + [np.eye(levels)] * M
    mats[site] = site_op
    return reduce(np.kron, mats)


def exact_dynamics(omega, c, Hs, V, beta: float, obs: str, nmax: int, times,
                   rho_sys = None):
    """Exact finite-bath correlation by diagonalization.

    The bath keeps ``nmax`` quanta per mode; ``C(t) = Tr[A X(t)] /
    Tr[A^2 rho_0]`` with ``X(t) = e^{iHt}(A rho_0)e^{-iHt}`` and
    ``rho_0 = rho_sys (x) rho_B(beta)``.
    """
    from scipy.linalg import eigh

    omega = np.asarray(omega, dtype = np.float64)
    c = np.asarray(c, dtype = np.float64)
    g = c / np.sqrt(2.0 * omega)
    d = Hs.shape[0]
    levels = nmax + 1
    M = omega.size
    dim = d * levels ** M
    H = _op_on(Hs, d, levels, M, 0)
    for j in range(M):
        a = np.diag(np.sqrt(np.arange(1, levels)), 1)
        n = np.diag(np.arange(levels)).astype(np.complex128)
        H += omega[j] * _op_on(n, d, levels, M, j + 1)
        H += g[j] * _op_on(a + a.T, d, levels, M, j + 1) @ np.kron(
            V, np.eye(levels ** M))
    vals, vecs = eigh(H)

    rho_b = np.diag(np.exp(-beta * omega[0] * np.arange(levels)))
    for j in range(1, M):
        rho_b = np.kron(rho_b,
                        np.diag(np.exp(-beta * omega[j] * np.arange(levels))))
    rho_b /= np.trace(rho_b)
    if rho_sys is None:
        rho_sys = np.eye(d) / d
    rho0 = np.kron(rho_sys, rho_b)
    A = np.kron(_PAULI[_OBS_INDEX[str(obs).lower()]],
                np.eye(levels ** M))
    X0 = A @ rho0
    Y = vecs.conj().T @ X0 @ vecs
    times = np.asarray(times, dtype = np.float64)
    out = np.empty(times.size, dtype = np.complex128)
    for k, t in enumerate(times):
        ph = np.exp(1j * vals * t)
        X = (vecs * ph) @ (Y @ (vecs.conj().T * ph.conj()[:, None]))
        out[k] = np.trace(A @ X)
    return out / np.trace(A @ A @ rho0)


def discrete_dephasing(omega, c, beta: float, epsilon: float, times):
    """Exact ``C_xx(t)`` of the *discretized* bath in the pure-dephasing limit.

    ``C(t) = cos(epsilon t) exp[-4 sum_j (g_j^2/omega_j^2) coth(beta omega_j/2)
    (1 - cos omega_j t)]``, with ``g_j = c_j / sqrt(2 omega_j)``.
    """
    omega = np.asarray(omega, dtype = np.float64)
    c = np.asarray(c, dtype = np.float64)
    g = c / np.sqrt(2.0 * omega)
    times = np.asarray(times, dtype = np.float64)
    Q = 4.0 * ((g ** 2 / omega ** 2 / np.tanh(beta * omega / 2))[None, :]
               * (1.0 - np.cos(np.outer(times, omega)))).sum(axis = 1)
    return np.cos(epsilon * times) * np.exp(-Q)


# %%


# 5. the full basis correlation matrix (the four operator-basis units)
_BASIS = np.array([np.outer([1, 0], [1, 0]), np.outer([1, 0], [0, 1]),
                   np.outer([0, 1], [1, 0]), np.outer([0, 1], [0, 1])],
                  dtype = np.complex128)


def _pauli_coeffs(op):
    """``c_a = Tr(P_a op) / 2``: the Pauli expansion coefficients of ``op``."""
    return np.array([np.trace(_PAULI[a] @ op) / 2.0 for a in range(4)],
                    dtype = np.complex128)


def build_dressed_matrix(omega, c, Hs, V, beta: float, K: int,
                         check: bool = True):
    """Dressed hierarchy for the full basis correlation matrix.

    The generator is that of :func:`build_dressed` (the observable does not
    enter it).  Returns ``{"G", "B", "E", "alpha", ...}`` where the four
    columns of ``B`` are the initial states ``phi_k^dagger`` (system operator,
    bath in ``rho_B``) and the four rows of ``E`` are the readouts
    ``Tr[phi_j .]``; ``C_raw[j, k](t) = E_j exp(-t G) B_k`` and
    ``alpha = C_raw(0)[0, 0]`` normalises ``C(0) = I``.  The sign matches
    ``reference.py`` (``C[:, j, k] = Tr[phi_j rho_k(t)]`` with
    ``rho_k(0) = phi_k^dagger``).
    """
    base = build_dressed(omega, c, Hs, V, beta, K, obs = "z", check = check)
    G = base["G"]
    dim = G.shape[0]
    B = np.zeros((dim, 4), dtype = np.complex128)
    E = np.zeros((4, dim), dtype = np.complex128)
    paired = base["ell"][3::4].real  # the paired (trace) mask over bath states
    n_bath = dim // 4
    for k, phi in enumerate(_BASIS):
        B[0:4, k] = _pauli_coeffs(phi.conj().T)
        for a in range(4):
            E[k, a::4] = _pauli_coeffs(phi)[a] * paired
    C0 = E @ B
    alpha = C0[0, 0]
    if check:
        if not np.allclose(C0, alpha * np.eye(4), atol = 1e-10):
            raise RuntimeError(
                "the dressed basis correlation matrix is not normalised: "
                f"C(0) = {C0}")
    return {"G": G, "B": B, "E": E, "alpha": alpha, "dim": dim,
            "dim_bath": n_bath, "nnz": G.nnz}


def corrmat_dressed(G, B, E, times, alpha = 1.0):
    """``C_{jk}(t) = E_j exp(-t G) B_k / alpha`` (``C(0) = I``)."""
    times = np.asarray(times, dtype = np.float64)
    X = B.astype(np.complex128).copy()
    n = X.shape[0]
    out = np.empty((times.size, n, 4), dtype = np.complex128)
    out[0] = X
    stride = 10
    for start in range(0, len(times) - 1, stride):
        stop = min(start + stride, len(times) - 1)
        chunk = expm_multiply(-G, X, start = 0.0,
                              stop = times[stop] - times[start],
                              num = stop - start + 1)
        out[start + 1:stop + 1] = chunk[1:]
        X = chunk[-1].copy()
    return np.einsum("jd,tdk->tjk", E, out) / alpha


def exact_corrmat(omega, c, Hs, V, beta: float, nmax: int, times,
                  rho_sys = None):
    """Exact basis correlation matrix of the finite bath (see ``reference.py``).

    ``C[t, j, k] = Tr[phi_j rho_k(t)]`` with ``rho_k(0) = phi_k^dagger (x)
    rho_B(beta)`` and ``C(0) = I``.
    """
    from scipy.linalg import eigh

    omega = np.asarray(omega, dtype = np.float64)
    c = np.asarray(c, dtype = np.float64)
    g = c / np.sqrt(2.0 * omega)
    d = Hs.shape[0]
    levels = nmax + 1
    M = omega.size
    H = _op_on(Hs, d, levels, M, 0)
    for j in range(M):
        a = np.diag(np.sqrt(np.arange(1, levels)), 1)
        n = np.diag(np.arange(levels)).astype(np.complex128)
        H += omega[j] * _op_on(n, d, levels, M, j + 1)
        H += g[j] * (_op_on(a + a.T, d, levels, M, j + 1)
                     @ np.kron(V, np.eye(levels ** M)))
    vals, vecs = eigh(H)
    rho_b = np.diag(np.exp(-beta * omega[0] * np.arange(levels)))
    for j in range(1, M):
        rho_b = np.kron(rho_b,
                        np.diag(np.exp(-beta * omega[j] * np.arange(levels))))
    rho_b /= np.trace(rho_b)
    times = np.asarray(times, dtype = np.float64)
    C = np.zeros((times.size, 4, 4), dtype = np.complex128)
    for k, phi in enumerate(_BASIS):
        X0 = np.kron(phi.conj().T, rho_b)
        Y = vecs.conj().T @ X0 @ vecs
        for j, A in enumerate(_BASIS):
            A_full = np.kron(A, np.eye(levels ** M))
            for it, t in enumerate(times):
                ph = np.exp(-1j * vals * t)
                X = (vecs * ph) @ (Y @ (vecs.conj().T * ph.conj()[:, None]))
                C[it, j, k] = np.trace(A_full @ X)
    return C
