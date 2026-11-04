# %%
"""Hilbert-Schmidt metric for the truncated bath-string basis (continuum).

The bare bath-string basis is not orthonormal, so cutting it at total order
``K`` is an *oblique* projection: the compressed generator is not skew, and the
Cayley iteration amplifies the spurious modes with ``Re lambda > 0``.  This
module builds the Gaussian-dressed overlap

    f_alpha = O_alpha P_alpha(q, p) rho_B,
    S_{alpha beta} = <f_alpha, f_beta> = <P_alpha^dagger P_beta>_{2 beta},
    D_{alpha beta} = <f_alpha, L f_beta>,

with the *full* generated term set of ``L f_beta`` (out-of-basis strings
included).  ``D`` is anti-Hermitian and the compressed generator
``B = S^{-1} D`` is skew with respect to ``S``: ``B^dagger S + S B = 0``.  The
Cayley solve then preserves ``b^dagger S b``, which is the stability property
the bare truncation lacks.

The overlaps are ordered Gaussian expectations: the product of two monomials is
evaluated as a hafnian of the *ordered* two-point functions
(``<Q Q> = <P P> = eta(n_a+n_b)``, ``<Q_i P_j> = +i theta/2`` for ``i < j`` and
``-i theta/2`` for ``P`` before ``Q``).  The row monomial is daggered, i.e. its
mode order is reversed, which is what makes ``S`` Hermitian.  The Gram is
verified against Fock-space traces for a single oscillator; everything is
continuum (the library kernels, no bath discretization).

Status (research prototype, negative result).  ``S`` is Hermitian positive
definite and the Gram is exact (checked against Fock-space traces for a single
oscillator).  The assembled ``D`` is anti-Hermitian only to ~3e-3 (relative)
and ``B`` S-skew to ~1e-5 at ``K=3``, improving as ``K`` grows, but the real
obstacle is the conditioning of the collective-monomial Gram:

    K = 4: cond(S) = 3.3e8     K = 5: 4.9e12     K = 6: 7.4e16

so ``S^{-1/2} D S^{-1/2}`` destroys the anti-Hermiticity (relative defect 0.46
at K=4, 1.0 at K=6) and the Cayley norm is not conserved.  The compact
collective basis is therefore not usable in double precision beyond
``K ~ 5``; reaching the reference scenario (``K = 16-25``) would need
high-precision arithmetic and an explicitly orthonormal representation, i.e.
the same conditioning wall as the moment-to-resolvent route (Hankel condition
~1e19).  The chain/tensor-network route is the viable one.
"""
import time
from functools import lru_cache
from typing import Callable, Dict, List, Tuple

import numpy as np
import mpmath as mp

from qutils import ohmic_J
from moment.block_sp.bath_basis import BathStringBasis, key_to_poly
from moment.block_sp.apply_iLv_blocks import apply_iLv_structured


__all__ = [
    "kernels",
    "ordered_overlap",
    "build_metric",
    "metric_cayley",
]


# 1. the continuum kernels (theta is temperature independent)
def kernels(lam: float, wC: float, beta: float, nmax: int = 40):
    """``theta(n)`` and ``eta(n)`` of the Ohmic bath at inverse temperature ``beta``.

    ``theta(n) = (2/pi) int J w^n`` and
    ``eta(n) = (1/pi) int J w^n coth(beta w / 2)``, matching
    :func:`moment.memory.memory_cache` with ``rescale = 1``.  Pass
    ``beta = 2 * beta_physical`` for the metric.
    """
    dps = mp.mp.dps

    def _J(w):
        return mp.pi * lam / wC * w * mp.e ** (-w / wC)

    @lru_cache(maxsize = None)
    def theta(n: int, fa: int = 0, fb: int = 0) -> float:
        with mp.workdps(dps):
            return float(mp.quad(lambda w: 2 / mp.pi * _J(w) * w ** n,
                                 [0, mp.inf]))

    @lru_cache(maxsize = None)
    def eta(n: int, fa: int = 0, fb: int = 0) -> float:
        with mp.workdps(dps):
            return float(mp.quad(
                lambda w: (1 / mp.pi * _J(w) * w ** n
                           / mp.tanh(beta * w / 2)), [0, mp.inf]))

    return theta, eta


# 2. ordered Gaussian overlap of two bath strings
def _key_modes(key) -> List[Tuple[int, int, int]]:
    """Modes of a key in operator order (positions then momenta)."""
    return ([(1, n, fam) for (n, fam) in key[0]]
            + [(-1, n, fam) for (n, fam) in key[1]])


def _hafnian_ordered(C: np.ndarray) -> complex:
    """Hafnian over the upper triangle (pairs ``i < j``) of a general matrix."""
    m = C.shape[0]
    if m == 0:
        return 1.0 + 0.0j
    if m % 2:
        return 0.0 + 0.0j
    memo: Dict[Tuple[int, ...], complex] = {}

    def rec(rem):
        if not rem:
            return 1.0 + 0.0j
        if rem in memo:
            return memo[rem]
        i = rem[0]
        total = 0.0 + 0.0j
        for k in range(1, len(rem)):
            j = rem[k]
            total += C[i, j] * rec(rem[1:k] + rem[k + 1:])
        memo[rem] = total
        return total

    return rec(tuple(range(m)))


def ordered_overlap(key_a, key_b, theta, eta) -> complex:
    """``<P_a^dagger P_b>``: the row monomial is daggered (order reversed)."""
    modes = list(reversed(_key_modes(key_a))) + _key_modes(key_b)
    m = len(modes)
    if m % 2:
        return 0.0 + 0.0j
    C = np.zeros((m, m), dtype = np.complex128)
    for i in range(m):
        si, ni, fi = modes[i]
        for j in range(i + 1, m):
            sj, nj, fj = modes[j]
            if si == sj:
                C[i, j] = eta(ni + nj, fi, fj)
            else:
                C[i, j] = 0.5j * si * theta(ni + nj, fi, fj)
    return _hafl(C)


def _hafl(C):
    return _hafnian_ordered(C)


# 3. metric operators
def build_metric(K: int, Hs, V, poly_coeffs, theta, eta,
                 quantum: bool = True, verbose: bool = False):
    """Build ``S``, ``D`` and the compressed generator ``B = S^{-1}D``.

    ``theta``/``eta`` are the kernels of :func:`kernels`; ``eta`` must be the
    *2 beta* one.  Returns a dict with ``S``, ``D``, ``B`` (dense, shape
    ``(nblocks*m, nblocks*m)`` with ``m = d*d``), the basis, and the timings.
    """
    Hs = np.asarray(Hs, dtype = np.complex128)
    V = np.asarray(V, dtype = np.complex128)
    Ns = Hs.shape[0]
    m = Ns * Ns
    Hsp = Hs + poly_coeffs[-1] * V
    apply_fn = lambda key: apply_iLv_structured(
        key_to_poly(key), poly_coeffs, theta, quantum = quantum)

    t0 = time.perf_counter()
    basis = BathStringBasis(K, K, apply_fn = apply_fn)
    keys = list(basis.keys)
    nb = len(keys)

    # generate the full term set once, keeping the out-of-basis keys
    terms = {}
    gen = {}
    for b, key in enumerate(keys):
        out = apply_fn(key)
        terms[b] = out
        for (akey, _A, _B) in out:
            gen.setdefault(akey, len(gen))
    gen_keys = list(gen.keys())
    gidx = gen
    n_gen = len(gen_keys)
    t_basis = time.perf_counter()

    # overlaps of every basis row with every generated column
    O = np.zeros((nb, n_gen), dtype = np.complex128)
    for i, ka in enumerate(keys):
        for j, kb in enumerate(gen_keys):
            O[i, j] = ordered_overlap(ka, kb, theta, eta)
    t_overlap = time.perf_counter()

    # S (bath Gram, Hermitian) and D (full-overlap generator, anti-Hermitian)
    bidx = np.array([gidx[k] for k in keys], dtype = int)
    S_bath = O[:, bidx]
    I_m = np.eye(m, dtype = np.complex128)
    S = np.kron(S_bath, I_m)

    kron = {}
    for A in ("I", "Hs", "V"):
        for B in ("I", "Hs", "V"):
            opA = {"I": np.eye(Ns), "Hs": Hs, "V": V}[A]
            opB = {"I": np.eye(Ns), "Hs": Hs, "V": V}[B]
            kron[(A, B)] = np.kron(opB.T, opA).reshape(m, m)

    D = np.zeros((nb * m, nb * m), dtype = np.complex128)
    for b in range(nb):
        for (akey, A, B), c in terms[b].items():
            g = gidx[akey]
            weights = c * O[:, g]
            nz = np.nonzero(weights)[0]
            if nz.size == 0:
                continue
            blk = kron[(A, B)]
            for a in nz:
                D[a * m:(a + 1) * m, b * m:(b + 1) * m] += weights[a] * blk
    t_assembly = time.perf_counter()

    Bmat = np.linalg.solve(S, D)
    t_solve = time.perf_counter()

    scale_D = max(float(np.max(np.abs(D))), 1e-300)
    scale_B = max(float(np.max(np.abs(Bmat))), 1e-300)
    scale_S = max(float(np.max(np.abs(S))), 1e-300)
    invariants = {
        "S_herm":     float(np.max(np.abs(S - S.conj().T))) / scale_S,
        "S_min_eig":  float(np.linalg.eigvalsh((S + S.conj().T) / 2).min()),
        "D_antiherm": float(np.max(np.abs(D + D.conj().T))) / scale_D,
        "B_skew":     float(np.max(np.abs(Bmat.conj().T @ S + S @ Bmat)))
                      / (scale_B * scale_S),
    }

    return {"S": S, "D": D, "B": Bmat, "invariants": invariants,
            "basis": basis, "keys": keys,
            "gen_keys": gen_keys, "rank": nb, "m": m, "dim": nb * m,
            "n_terms": sum(len(t) for t in terms.values()),
            "timing": {"basis": t_basis - t0, "overlap": t_overlap - t_basis,
                       "assembly": t_assembly - t_overlap,
                       "solve": t_solve - t_assembly,
                       "total": t_solve - t0}}


def metric_cayley(B, S, b0, gamma: float, N: int):
    """Cayley moments in the metric projection and the norm-conservation test."""
    B = np.asarray(B, dtype = np.complex128)
    dim = B.shape[0]
    A = B - gamma * np.eye(dim)
    norm0 = float(np.real(np.vdot(b0, S @ b0)))
    mu = []
    state = b0.astype(np.complex128).copy()
    defect = 0.0
    for _ in range(N):
        state = np.linalg.solve(A, (B + gamma * np.eye(dim)) @ state)
        mu.append(complex(np.vdot(b0, state)))
        defect = max(defect, abs(float(np.real(np.vdot(state, S @ state)))
                                 - norm0) / norm0)
    return np.array(mu), {"norm_defect": defect}


# %%
