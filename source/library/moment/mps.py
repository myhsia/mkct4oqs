# %%
"""Minimal MPS and TEBD for a nearest-neighbour chain (research prototype).

The star-to-chain mapping (:mod:`moment.chain`) turns the multi-mode bath into a
one-dimensional chain with nearest-neighbour hopping and a single boundary
coupling to the system.  That is the structure a tensor-network time step
exploits: the state lives on ``N + 1`` sites (the spin first, then the chain),
and a second-order Trotter decomposition of ``exp(-i H dt)`` is a product of
one- and two-site gates.  Truncating the MPS bond dimension after each gate is
what replaces the per-mode total-degree cutoff: the number of retained
multi-phonon configurations is set by ``chi`` rather than by an order.

This module contains only the tensor kernel (MPS, canonical form, SVD
compression, real- and imaginary-time TEBD).  It is validated against exact
diagonalisation of the same finite chain; the thermal (purified) initial state
and the Cayley integrator are the next layers.
"""
import numpy as np


__all__ = ["MPS", "tebd_step", "local_ops"]


class MPS:
    """Open-boundary MPS: ``A[i]`` has shape ``(chi_left, d_i, chi_right)``."""

    def __init__(self, tensors, dims):
        self.A = list(tensors)
        self.dims = list(dims)
        self._check()

    def _check(self):
        A = self.A
        if len(A) != len(self.dims):
            raise ValueError("one tensor per site is required.")
        for i, (a, d) in enumerate(zip(A, self.dims)):
            if a.shape[1] != d:
                raise ValueError(f"site {i}: local dim {a.shape[1]} != {d}.")
            if i and A[i - 1].shape[2] != a.shape[0]:
                raise ValueError(f"bond {i} is inconsistent.")
        if A[0].shape[0] != 1 or A[-1].shape[2] != 1:
            raise ValueError("open boundary conditions: the outer bonds are 1.")

    # -- construction ------------------------------------------------------
    @classmethod
    def product(cls, local_states):
        """Product state from one local vector per site."""
        tensors = [np.asarray(v, dtype = np.complex128).reshape(1, -1, 1)
                   for v in local_states]
        return cls(tensors, [v.size for v in local_states])

    @classmethod
    def from_vector(cls, vec, dims, chi = None, cutoff = 1e-14):
        """Exact (or truncated) MPS of a dense state vector."""
        dims = list(dims)
        if int(np.prod(dims)) != vec.size:
            raise ValueError("vector size does not match the local dimensions.")
        psi = np.asarray(vec, dtype = np.complex128).reshape(dims)
        tensors = []
        bond_l = 1
        rest = psi
        for i, d in enumerate(dims[:-1]):
            rest = rest.reshape(bond_l * d, -1)
            u, s, vh = np.linalg.svd(rest, full_matrices = False)
            keep = s > cutoff
            if chi is not None:
                keep[max(chi, 1):] = False
            u, s, vh = u[:, keep], s[keep], vh[keep]
            tensors.append(u.reshape(bond_l, d, -1))
            rest = s[:, None] * vh
            bond_l = u.shape[1]
        tensors.append(rest.reshape(bond_l, dims[-1], 1))
        return cls(tensors, dims)

    # -- access ------------------------------------------------------------
    def to_vector(self):
        v = self.A[0]
        for a in self.A[1:]:
            v = np.tensordot(v, a, axes = ([v.ndim - 1], [0]))
        return v.reshape(-1)

    def norm(self):
        return float(np.sqrt(self.norm2()))

    def norm2(self):
        L = np.ones((1, 1), dtype = np.complex128)
        for a in self.A:
            L = np.einsum('ab,asc,bsd->cd', L, a, a.conj())
        return float(np.real(L[0, 0]))

    def scale(self, c):
        self.A[0] = self.A[0] * c
        return self

    def normalize(self):
        n = self.norm()
        if n > 0:
            self.scale(1.0 / n)
        return self

    def overlap(self, other):
        """``<self|other>`` (bond dimensions may differ)."""
        L = np.ones((1, 1), dtype = np.complex128)
        for a, b in zip(self.A, other.A):
            L = np.einsum('ab,asc,bsd->cd', L, a, b.conj())
        return complex(L[0, 0])

    def overlap_one(self, other, op, i):
        """``<self| op_i |other>``."""
        op = np.asarray(op, dtype = np.complex128)
        n = len(self.A)
        L = np.ones((1, 1), dtype = np.complex128)
        for k in range(i):
            L = np.einsum('ab,asc,bsd->cd', L, self.A[k], other.A[k].conj())
        R = np.ones((1, 1), dtype = np.complex128)
        for k in range(n - 1, i, -1):
            R = np.einsum('asc,bsd,cd->ab', self.A[k], other.A[k].conj(), R)
        return complex(np.einsum('ab,asc,st,btd,cd->', L, self.A[i], op,
                                 other.A[i].conj(), R))

    def bond_dims(self):
        return [a.shape[0] for a in self.A[1:]] + [1]

    # -- canonicalisation and compression ---------------------------------
    def canonicalize_right(self, chi = None, cutoff = 0.0):
        """Sweep to right-canonical form (tensor 0 carries the norm)."""
        for i in range(len(self.A) - 1, 0, -1):
            a = self.A[i]
            chi_l, d, chi_r = a.shape
            u, s, vh = np.linalg.svd(a.reshape(chi_l, d * chi_r),
                                    full_matrices = False)
            keep = s > cutoff
            if chi is not None:
                keep[max(chi, 1):] = False
            u, s, vh = u[:, keep], s[keep], vh[keep]
            self.A[i] = vh.reshape(-1, d, chi_r)
            self.A[i - 1] = np.tensordot(self.A[i - 1], u * s,
                                         axes = ([self.A[i - 1].ndim - 1], [0]))
        return self

    def compress(self, chi, cutoff = 0.0):
        """Truncate every bond to at most ``chi`` (right-to-left sweep)."""
        self.canonicalize_right(chi = chi, cutoff = cutoff)
        return self

    # -- gates -------------------------------------------------------------
    def apply_one(self, U, i):
        """Apply ``U`` (d_i x d_i) to site ``i``."""
        self.A[i] = np.tensordot(np.asarray(U, dtype = np.complex128),
                                 self.A[i], axes = ([1], [1])).transpose(1, 0, 2)
        return self

    def apply_two(self, U, i, chi = None, cutoff = 1e-12):
        """Apply ``U`` on sites ``(i, i+1)`` and split with a truncated SVD."""
        a, b = self.A[i], self.A[i + 1]
        d1, d2 = self.dims[i], self.dims[i + 1]
        chi_l, chi_r = a.shape[0], b.shape[2]
        theta = np.tensordot(a, b, axes = ([a.ndim - 1], [0]))
        theta = theta.reshape(chi_l, d1 * d2, chi_r)
        theta = np.einsum('ij,ajb->aib',
                          np.asarray(U, dtype = np.complex128), theta)
        theta = theta.reshape(chi_l * d1, d2 * chi_r)
        u, s, vh = np.linalg.svd(theta, full_matrices = False)
        keep = s > cutoff
        if chi is not None:
            keep[max(chi, 1):] = False
        u, s, vh = u[:, keep], s[keep], vh[keep]
        self.A[i] = u.reshape(chi_l, d1, -1)
        self.A[i + 1] = (np.diag(s) @ vh).reshape(-1, d2, chi_r)
        return self

    def expectation_one(self, op, i):
        """``<psi| op_i |psi> / <psi|psi>`` by a transfer-matrix contraction."""
        op = np.asarray(op, dtype = np.complex128)
        n = len(self.A)
        L = np.ones((1, 1), dtype = np.complex128)
        for k in range(i):
            a = self.A[k]
            L = np.einsum('ab,asc,bsd->cd', L, a, a.conj())
        R = np.ones((1, 1), dtype = np.complex128)
        for k in range(n - 1, i, -1):
            a = self.A[k]
            R = np.einsum('asc,bsd,cd->ab', a, a.conj(), R)
        a = self.A[i]
        num = np.einsum('ab,asc,st,btd,cd->', L, a, op, a.conj(), R)
        den = np.einsum('ab,asc,bsd,cd->', L, a, a.conj(), R)
        return complex(num / den)


# 2. Trotter step
def tebd_step(mps, bonds, sites, dt, chi, cutoff = 1e-12):
    """One second-order (Strang) Trotter step of ``exp(-i H dt)``.

    ``bonds`` is a list of ``(bond, h)`` with the two-site Hamiltonian
    ``h`` (a ``(d_i d_j) x (d_i d_j)`` matrix), ``sites`` a list of
    ``(site, h)`` for the one-site terms.  The pattern is
    ``half(odd) half(even) site half(even) half(odd)``.  A complex ``dt``
    gives imaginary-time evolution (``dt = -1j * tau``).
    """
    from scipy.linalg import expm

    even = [(i, h) for i, h in bonds if i % 2 == 0]
    odd = [(i, h) for i, h in bonds if i % 2 == 1]

    def apply(group, scale):
        for i, h in group:
            mps.apply_two(expm(-1j * h * dt * scale), i, chi = chi,
                          cutoff = cutoff)

    apply(odd, 0.5)
    apply(even, 0.5)
    for i, h in sites:
        mps.apply_one(expm(-1j * h * dt), i)
    apply(even, 0.5)
    apply(odd, 0.5)
    return mps


def local_ops(nmax: int):
    """Truncated bosonic operators ``(b, b^dag, n, x)`` on ``nmax + 1`` states."""
    d = nmax + 1
    b = np.diag(np.sqrt(np.arange(1, d)), 1).astype(np.complex128)
    bd = b.T
    n = np.diag(np.arange(d)).astype(np.complex128)
    return b, bd, n, (b + bd) / np.sqrt(2.0)


# %%
