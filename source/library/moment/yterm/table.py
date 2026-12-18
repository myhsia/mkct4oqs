# %%
"""One-mode moment tables and the ``J``-integral kernels of the quartic bath.

The bath is separable and its equilibrium state factorizes, so the continuum
average of a product of bath operators that the ``Y`` algebra produces is a sum
over *mode assignments*: each surviving assignment is one exact single-mode
expectation weighted by ``c_k^2``, i.e. ``(2/pi) int J(w) ... dw``.  This module
supplies the two ingredients of that rule.

Primitive moments
-----------------
``T[(A, B)] = <q^A p^B>`` in the equilibrium of one quartic oscillator

    H(w) = w (p^2 + q^2)/2 + lam w q^4/4 ,

in the dimensionless convention of ``qutils`` (``<q^2> = coth(beta w/2)/2`` at
``lam = 0``).  Quantum: the exact Gibbs state in a truncated Fock space
(:class:`NodeTable`).  Classical (``quantum=False``): the canonical phase-space
average at temperature ``beta`` (:class:`ClassicalTable`; ``<q^2> =
1/(beta w)`` at ``lam = 0``), where ``p`` is Gaussian and ``q`` a one-dimensional
quartic integral.  Every ordered monomial string the engine meets is normally
ordered first (:func:`merge`), so the table is needed only for the plain
``q^A p^B``.

Kernels
-------
``kernel(m, monos) = (2/pi) int_0^inf J(w) w^m <monos>_w dw`` for an ordered
tuple of monomials ``((a1, b1), (a2, b2), ...)``, i.e. the exact single-mode
moment of ``q^a1 p^b1 q^a2 p^b2 ...`` against the spectral density.  The integral
is a Gauss-Legendre rule on ``[0, w_max]``; its node count and band are checked
by ``check_y.py`` against a doubled rule, never assumed.

Infrared behaviour: at small ``w`` the integrand is
``w^(1+m-(A+B)/2) beta^(-(A+B)/2)`` and the algebra keeps ``A+B <= 2 + 2m``
(measured: ``a+b <= 1 + 2m`` for a single factor), so the exponent stays
non-negative and ``J(w) ~ w`` makes the marginal case integrable.
"""
import numpy as np

from moment.yterm.algebra import merge

# %%


def fock_operators(omega, nlevels):
    """Harmonic ``q, p, H_0`` of frequency ``omega`` in the dimensionless form."""
    idx = np.arange(1, nlevels)
    q = np.zeros((nlevels, nlevels))
    p = np.zeros((nlevels, nlevels), dtype = complex)
    q[idx - 1, idx] = np.sqrt(idx) / np.sqrt(2.0)
    q[idx, idx - 1] = np.sqrt(idx) / np.sqrt(2.0)
    p[idx - 1, idx] = -1.0j * np.sqrt(idx) / np.sqrt(2.0)
    p[idx, idx - 1] = 1.0j * np.sqrt(idx) / np.sqrt(2.0)
    number = np.diag(np.arange(nlevels, dtype = float))
    return q, p, omega * (number + 0.5 * np.eye(nlevels))


def _q_mul(x):
    """``x @ q`` for the tridiagonal ``q`` of :func:`fock_operators`."""
    out = np.zeros_like(x)
    idx = np.arange(1, x.shape[1])
    out[:, idx] += x[:, idx - 1] * np.sqrt(idx) / np.sqrt(2.0)
    out[:, :-1] += x[:, 1:] * np.sqrt(idx) / np.sqrt(2.0)
    return out


def _p_mul(x):
    """``x @ p`` for the tridiagonal ``p`` of :func:`fock_operators`."""
    out = np.zeros_like(x)
    idx = np.arange(1, x.shape[1])
    out[:, idx] -= 1.0j * x[:, idx - 1] * np.sqrt(idx) / np.sqrt(2.0)
    out[:, :-1] += 1.0j * x[:, 1:] * np.sqrt(idx) / np.sqrt(2.0)
    return out


def mode_table(omega, lam, beta, amax, bmax = None, nlevels = 200):
    """Primitive ``<q^A p^B>`` of the quartic equilibrium at one frequency.

    Keys ``(A, B)`` with ``A <= amax``, ``B <= bmax`` (default ``amax``).  The
    state is the exact Gibbs state of the quartic ``H(w)``, in the
    Hartree-renormalised Fock basis of :class:`NodeTable`, so the table is exact
    in ``lam`` up to the truncation.
    """
    bmax = amax if bmax is None else bmax
    kappa = 1.0 + 3.0 * lam * 0.5 / np.tanh(beta * omega / 2.0) if lam else 1.0
    qs, ps = kappa ** -0.25, kappa ** 0.25
    y, py = _basis_ops(nlevels)
    rho = _equilibrium(y, py, omega, lam, beta, kappa)

    table = {}
    ya = np.eye(nlevels, dtype = complex)
    for a in range(amax + 1):
        x = ya
        table[(a, 0)] = complex(np.trace(rho @ x)) * qs ** a
        for b in range(1, bmax + 1):
            x = _p_mul(x)
            table[(a, b)] = complex(np.trace(rho @ x)) * qs ** a * ps ** b
        ya = _q_mul(ya)
    return table


def wick_table(omega, beta, amax, bmax = None):
    """``<q^A p^B>`` of the harmonic equilibrium (``lam = 0``), analytically."""
    bmax = amax if bmax is None else bmax
    sq = 0.5 / np.tanh(beta * omega / 2.0)
    table = {}
    for a in range(amax + 1):
        for b in range(bmax + 1):
            table[(a, b)] = _hafnian(a, b, sq) if (a + b) % 2 == 0 else 0.0j
    return table


def _hafnian(a, b, sq):
    """``<q^a p^b>`` of the harmonic equilibrium by the pair recursion."""
    from functools import lru_cache

    @lru_cache(maxsize = None)
    def rec(aa, bb):
        if aa == 0 and bb == 0:
            return 1.0 + 0.0j
        total = 0.0j
        if aa >= 1:
            if aa >= 2:
                total += (aa - 1) * sq * rec(aa - 2, bb)
            if bb >= 1:
                total += bb * 0.5j * rec(aa - 1, bb - 1)
        elif bb >= 2:
            total += (bb - 1) * sq * rec(aa, bb - 2)
        return total

    return rec(a, b)


class NodeTable:
    """Lazily built ``<q^A p^B>`` of one frequency's quartic equilibrium.

    Entries are computed on demand and memoised, so a deep-infrared node pays
    only for the low monomials the moment kernel asks for.

    **Basis.** The Fock space is that of the *Hartree-renormalised* frequency
    ``w_b = w sqrt(kappa)`` with ``kappa = 1 + 3 lam <q^2>_0``, i.e. the
    manuscript's own zero-order shift, used **as a basis and nothing else**: the
    Hamiltonian diagonalised is still the exact quartic one,
    ``H = w (p^2 + q^2)/2 + lam w q^4/4``.  The substitution ``q = y/kappa^(1/4)``,
    ``p = kappa^(1/4) p_y`` leaves the algebra unchanged and shrinks the thermal
    occupation from ``~1/(beta w)`` to ``~1/(beta w_b)``.  Measured need at
    ``beta w = 0.005``: **3000 levels** in the bare basis for ``<q^2>`` to 5e-6
    against **190** in the renormalised one -- without this the deep-infrared
    nodes biased ``eta_0`` by 1e-2.
    """

    def __init__(self, omega, lam, beta, nlevels):
        self.omega = omega
        self.beta = beta
        self.lam = lam
        self.levels = nlevels
        if lam == 0.0:
            # the harmonic limit is analytic: nothing to diagonalise
            self.vals = {}
            return
        kappa = 1.0 + 3.0 * lam * 0.5 / np.tanh(beta * omega / 2.0)
        self.qscale = kappa ** -0.25
        self.pscale = kappa ** 0.25
        self.q, self.p = _basis_ops(nlevels)
        self.rho = _equilibrium(self.q, self.p, omega, lam, beta, kappa)
        self.rows = {0: [np.eye(nlevels, dtype = complex)]}
        self.vals = {}

    def _row(self, a):
        if a not in self.rows:
            self.rows[a] = [_q_mul(self._row(a - 1)[0])]
        return self.rows[a]

    def __getitem__(self, key):
        a, b = key
        got = self.vals.get(key)
        if got is not None:
            return got
        if self.lam == 0.0:
            # the harmonic equilibrium is analytic: no Fock space is needed, and
            # the deep-infrared nodes (where a *truncated* state cannot hold the
            # thermal spread) are then exact
            got = _hafnian(a, b, 0.5 / np.tanh(self.beta * self.omega / 2.0))
            self.vals[key] = got
            return got
        row = self._row(a)
        while len(row) <= b:
            row.append(_p_mul(row[-1]))
        got = complex(np.trace(self.rho @ row[b]))
        got *= self.qscale ** a * self.pscale ** b
        self.vals[key] = got
        return got


def _basis_ops(nlevels):
    """The dimensionless ``y, p_y`` of one Fock space (the frequency cancels)."""
    q, p, _ = fock_operators(1.0, nlevels)
    return q, p


def _equilibrium(y, py, omega, lam, beta, kappa):
    """Gibbs state of the exact quartic Hamiltonian in the renormalised basis."""
    h = omega * (np.sqrt(kappa) * (py @ py) + (y @ y) / np.sqrt(kappa)) / 2.0 \
        + lam * omega * (y @ y @ y @ y) / (4.0 * kappa)
    e, v = np.linalg.eigh(h)
    rho = (v * np.exp(-beta * e)) @ v.T
    return rho / np.trace(rho)


class ClassicalTable:
    """Lazily built phase-space ``<q^A p^B>`` of one classical quartic oscillator.

    Equilibrium averages over ``exp(-beta H(w))`` with
    ``H(w) = w(p^2+q^2)/2 + lam w q^4/4``.  The two variables factorize:
    ``p`` is Gaussian with variance ``1/(beta w)`` and ``q`` carries the quartic
    weight ``exp(-x (q^2/2 + lam q^4/4))``, ``x = beta w``.  Both factors are
    even, so a moment vanishes unless ``A`` and ``B`` are both even.  ``q`` is a
    one-dimensional Gauss-Legendre integral on ``[0, qmax]``; at ``lam = 0``
    the moments are analytic, ``<q^{2m}> = <p^{2m}> = (2m-1)!! / (beta w)^m``.
    """

    def __init__(self, omega, lam, beta, ng = 256):
        self.omega, self.lam, self.beta = omega, lam, beta
        self.ng = ng
        self.vals = {}
        if lam != 0.0:
            x = beta * omega
            u = (-x / 2.0 + np.sqrt(x * x / 4.0 + x * lam * 45.0)) / (x * lam / 2.0)
            qmax = np.sqrt(u)
            gx, gw = np.polynomial.legendre.leggauss(ng)
            self.q = 0.5 * qmax * (gx + 1.0)
            wgt = 0.5 * qmax * gw
            self.wt = wgt * np.exp(-x * (0.5 * self.q ** 2 + 0.25 * lam * self.q ** 4))
            self.z = np.sum(self.wt)

    def _q_moment(self, k):
        if self.lam == 0.0:
            return _gauss_moment(k, self.beta * self.omega)
        return float(np.sum(self.wt * self.q ** k) / self.z)

    def _p_moment(self, k):
        return _gauss_moment(k, self.beta * self.omega)

    def __getitem__(self, key):
        a, b = key
        got = self.vals.get((a, b))
        if got is not None:
            return got
        if a % 2 or b % 2:
            got = 0.0
        else:
            got = self._q_moment(a) * self._p_moment(b)
        self.vals[(a, b)] = got
        return got


def _gauss_moment(k, x):
    """``<z^k> = (k-1)!! / x^(k/2)`` for an even power of a Gaussian variance ``1/x``."""
    m = k // 2
    val = 1.0
    for i in range(1, m + 1):
        val *= (2 * i - 1) / x
    return val


class BathKernels:
    """``J``-integrated single-mode moments on a composite Gauss-Legendre grid.

    The rule is **composite and adapted to the thermal scale**: the first
    interval is ``[0, 2/beta]`` and the rest double up to ``wmax``, each with
    ``nnodes`` Gauss-Legendre nodes.  Two measured reasons, both in
    ``check_y.py --kernels``: a single rule on ``[0, wmax]`` leaves ``2e-5`` in
    every moment because the Ohmic ``J`` peaks at ``w_C`` while the ``w^m``
    moments peak at ``~ m w_C``; and the Fock space must be **sized per node**
    from the thermal occupation, ``nlevels = 8/(beta w) + 40`` capped at
    ``maxlevels``, because a fixed 200 levels cannot represent the state at
    ``beta w -> 0`` and biased ``eta_0`` by ``7e-3``.
    """

    def __init__(self, jfunc, beta, lam, wmax, nnodes, amax, bmax = None,
                 nlevels = 200, maxlevels = 2400, quantum = True, ng = 256):
        self.beta, self.lam = beta, lam
        self.amax = amax
        self.quantum = quantum
        self.bmax = amax if bmax is None else bmax
        omega, weights = quad_rule(wmax, nnodes, beta)
        self.omega = omega
        self.weight = 2.0 / np.pi * weights * np.asarray(jfunc(omega),
                                                         dtype = float)
        # levels from the *renormalised* occupation: the state at beta w -> 0 is
        # a stiff quartic well whose spread the bare basis over-resolves.  At
        # ``lam = 0`` the table is analytic (:class:`NodeTable`), so no Fock
        # space is built and the level count is irrelevant.
        if not quantum:
            self.levels = [ng] * len(omega)
            self.capped = 0
            self.tables = [ClassicalTable(w, lam, beta, ng = ng) for w in omega]
        elif lam == 0.0:
            self.levels = [nlevels] * len(omega)
            self.capped = 0
            self.tables = [NodeTable(w, lam, beta, nlevels)
                           for w in omega]
        else:
            self.levels = [min(maxlevels, max(nlevels, _levels(lam, beta, w)))
                           for w in omega]
            self.capped = sum(1 for n in self.levels if n >= maxlevels)
            self.tables = [NodeTable(w, lam, beta, n)
                           for w, n in zip(omega, self.levels)]
        self.cache = {}

    def kernel(self, m, monos):
        """``(2/pi) int J w^m <monos> dw``, an ordered monomial tuple."""
        key = (int(m), tuple(monos))
        got = self.cache.get(key)
        if got is not None:
            return got
        norm = merge(tuple(monos), quantum = self.quantum)
        for a, b in norm:
            if a > self.amax or b > self.bmax:
                raise ValueError(
                    f"monomial ({a},{b}) outside the table "
                    f"({self.amax},{self.bmax}); raise amax")
        total = 0.0
        for wt, tab in zip(self.weight * self.omega ** int(m), self.tables):
            if wt == 0.0:
                continue
            total += wt * sum(c * tab[(a, b)] for (a, b), c in norm.items())
        got = complex(total)
        self.cache[key] = got
        return got


def _levels(lam, beta, omega):
    """Fock levels for one node, from its *renormalised* thermal occupation."""
    kappa = 1.0 + 3.0 * lam * 0.5 / np.tanh(beta * omega / 2.0) if lam else 1.0
    w_b = omega * np.sqrt(kappa)
    x = beta * w_b
    if x > 50.0:
        return 60
    return int(8.0 / (np.expm1(x)) + 40)


def quad_rule(wmax, nnodes, beta):
    """Nodes and weights of the composite rule of :class:`BathKernels`.

    The first interval is ``[0, 2/beta]`` — the thermal scale, which is where
    the equilibrium state is expensive — and the rest double up to ``wmax``,
    which carries the ``w^m`` moments' peak at ``~ m w_C``.
    """
    first = min(2.0 / beta, wmax / 8.0) if beta > 0 else wmax / 8.0
    edges = [0.0, first]
    while edges[-1] < wmax:
        edges.append(min(2.0 * edges[-1], wmax))
    gx, gw = np.polynomial.legendre.leggauss(nnodes)
    omegas, weights = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        omegas.append(0.5 * (hi - lo) * gx + 0.5 * (hi + lo))
        weights.append(0.5 * (hi - lo) * gw)
    return np.concatenate(omegas), np.concatenate(weights)
