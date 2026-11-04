# %%
"""The spin-boson chain model in the MPS site ordering, with an ED reference.

Site order: site 0 is the two-level system, sites 1..N are the chain modes of
:func:`moment.chain.star_to_chain`.  The Hamiltonian is

    H = H_S (x) I + S (x) ||c|| x_0
        + sum_n eps_n b_n^dagger b_n
        + sum_n t_n (b_n^dagger b_{n+1} + h.c.),

with ``S`` the coupling system operator (``sigma_z``) and ``x_0 = (b_0 +
b_0^dagger)/sqrt(2)``.  ``chain_terms`` returns the one- and two-site
Hamiltonians consumed by :func:`moment.mps.tebd_step`; ``hamiltonian_sparse``
builds the same operator for the exact-diagonalisation reference.
"""
import numpy as np
import scipy.sparse as sps
from functools import reduce

from moment.mps import local_ops


__all__ = ["chain_terms", "hamiltonian_sparse", "ed_state", "ed_expectation"]


def chain_terms(eps, t, norm: float, nmax: int, Hs, S):
    """One- and two-site terms of the chain in the MPS site ordering."""
    eps = np.asarray(eps, dtype = np.float64)
    t = np.asarray(t, dtype = np.float64)
    Hs = np.asarray(Hs, dtype = np.complex128)
    S = np.asarray(S, dtype = np.complex128)
    b, bd, n, x = local_ops(nmax)
    N = eps.size
    bonds = [(0, np.kron(S, norm * x))]           # system - chain site 0
    for k in range(1, N):
        hop = t[k - 1] * (np.kron(bd, b) + np.kron(b, bd))
        bonds.append((k, hop))                    # chain k-1 - chain k
    sites = [(0, Hs)] + [(k + 1, eps[k] * n) for k in range(N)]
    return bonds, sites


def _kron_site(op, k, N, d_sys, d):
    mats = [np.eye(d_sys)] + [np.eye(d)] * N
    mats[k + 1] = op
    return reduce(np.kron, mats)


def _kron_two(opL, opR, k, N, d_sys, d):
    """``opL`` on chain site k and ``opR`` on chain site k+1."""
    mats = [np.eye(d_sys)] + [np.eye(d)] * N
    mats[k + 1] = opL
    mats[k + 2] = opR
    return reduce(np.kron, mats)


def hamiltonian_sparse(eps, t, norm: float, nmax: int, Hs, S):
    """Sparse full Hamiltonian for the ED reference (MPS site ordering)."""
    eps = np.asarray(eps, dtype = np.float64)
    t = np.asarray(t, dtype = np.float64)
    Hs = np.asarray(Hs, dtype = np.complex128)
    S = np.asarray(S, dtype = np.complex128)
    b, bd, n, x = local_ops(nmax)
    N = eps.size
    d = nmax + 1
    dim = 2 * d ** N
    H = sps.csr_matrix((dim, dim), dtype = np.complex128)
    H += sps.csr_matrix(np.kron(Hs, np.eye(d ** N)))
    H += sps.csr_matrix(np.kron(S, np.kron(norm * x, np.eye(d ** (N - 1)))))
    for k in range(N):
        H += sps.csr_matrix(eps[k] * _kron_site(n, k, N, 2, d))
    for k in range(N - 1):
        H += sps.csr_matrix(t[k] * _kron_two(bd, b, k, N, 2, d))
        H += sps.csr_matrix(t[k] * _kron_two(b, bd, k, N, 2, d))
    return H.tocsr()


def ed_state(H, psi0, t):
    """Exact ``exp(-i H t) psi0`` (sparse exponential action)."""
    from scipy.sparse.linalg import expm_multiply
    return expm_multiply(-1j * H * t, psi0)


def ed_expectation(H, psi0, t, op, site, nmax: int, N: int):
    """Exact site-local expectation ``<psi(t)| op |psi(t)>``."""
    psi = ed_state(H, psi0, t)
    if site == 0:
        O = np.kron(op, np.eye((nmax + 1) ** N))
    else:
        O = _kron_site(op, site - 1, N, 2, nmax + 1)
    return complex(np.vdot(psi, O @ psi) / np.vdot(psi, psi))


# %%
