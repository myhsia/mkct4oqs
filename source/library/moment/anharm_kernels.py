# %%
"""Exact single-mode moments of the quartic oscillator, and the pair kernels.

The Gaussian/Hartree closure replaces the cubic residual by its linear
projection, which is why it can only ever produce an effective frequency.  The
residual hierarchy keeps the cubic operator and pairs *factors* by their mode
index instead: every bath factor is

    F = sum_j c_j omega_j^n f(q_j, p_j),

with ``f`` a monomial in the (normal ordered) coordinates of one mode, and the
average of a product of factors is the Hafnian over the pair kernels

    K_fg(n) = sum_j c_j^2 omega_j^{2n} <f g>_j
            = (2/pi) int_0^inf d omega J(omega) omega^n mu_fg(beta omega),

where ``mu_fg`` is the *single-mode* thermal average in the quartic equilibrium

    H_j = (omega_j/2)(p_j^2 + q_j^2) + (omega_j a^2/4) q_j^4.

This module owns ``mu``.  It is exact in ``a`` — no expansion — so the only
approximation left is the continuum one: in the limit of a dense bath, a term in
which three factors share one mode index carries ``sum_j c_j^3 ~ sqrt(d omega)``
against the paired ``sum_j c_j^2 ~ J d omega``, so only pairwise matching
survives and a factor may be paired once.  That is the central-limit statement
the residual hierarchy rests on, and it is the same ``d omega -> 0`` limit the
harmonic method already assumes.

Conventions, checked by ``check_anharm.py --kernels``:

- ``q = (b + b^dag)/sqrt 2``, ``p = -i (b - b^dag)/sqrt 2``, so ``[q, p] = i``
  and ``(omega/2)(p^2 + q^2) = omega (N + 1/2)``: ``<q^2> = <p^2> = (1/2)*coth``.
- ``mu`` depends on ``omega`` only through ``x = beta*omega``, because
  ``H/omega = (N + 1/2) + (a^2/4)q^4`` depends on the state alone and the
  thermal weights are ``exp(-x * e_n)``.  One eigendecomposition per ``a^2``
  therefore serves the whole ``omega`` integral.
- a monomial is the tuple ``(a, b)`` of ``q^a p^b``, the normal order the
  moment algebra produces; ``<q p> = i/2`` is complex, so ``mu`` is complex.
"""
import functools
import warnings
from math import factorial

import mpmath as mp
import numpy as np
from scipy.integrate import quad

from qutils import ohmic_J

#: Fock basis size of the primary trace.  Measured (``check_anharm.py
#: --kernels``): converged to 1e-9 for ``beta*omega >= 0.2`` for every ``a <= 0.8``.
NFOCK = 120

#: A truncated Fock basis cannot hold the thermal population once ``beta*omega``
#: is small: the trace is a ratio of two truncated sums, and at ``x = 0.02`` with
#: 120 levels the coordinate variance is 21 % low.  The schedule enlarges the
#: basis in the infrared, and hands the deep infrared to the classical average,
#: which is exact as ``x -> 0`` (measured against 960 levels: 7e-4 at ``x = 0.02``).
#: ``(x_min, nfock)``, scanned from the largest; ``None`` means classical.
FOCK_SCHEDULE = ((0.25, NFOCK), (0.02, 480), (0.0, None))

# ---------------------------------------------------------------------------
# the single mode
# ---------------------------------------------------------------------------
def _ladder(n):
    """``b``, ``b^dag`` in the truncated Fock basis."""
    b = np.diag(np.sqrt(np.arange(1, n, dtype = float)), 1)
    return b, b.T


def _qp(n):
    """``q`` and ``p`` of the manuscript convention, ``[q, p] = i``."""
    b, bd = _ladder(n)
    return (b + bd) / np.sqrt(2.0), -1j * (b - bd) / np.sqrt(2.0)


def _pow_chain(base, power):
    """``base**power`` (``base`` is dense, so this is a matrix power)."""
    out = np.eye(base.shape[0], dtype = base.dtype)
    for _ in range(power):
        out = out @ base
    return out


class QuarticMode:
    """Thermal averages of one quartic oscillator, quantum or classical.

    Quantum: the Hamiltonian in units of ``omega`` is
    ``h = diag(n) + 1/2 + (a2/4) q^4``; it is diagonalised once, and
    ``moment`` is then a thermal trace over the fixed spectrum.  Powers of
    ``p`` are kept normal ordered on the right, so the operator product of two
    monomials is evaluated exactly (``<q p> = i/2`` and its descendants
    included).

    Classical: ``H/omega = (p^2 + q^2)/2 + (a2/4) q^4`` factorises, so the
    momentum average is Gaussian in closed form and the coordinate one is a
    single adaptive quadrature (the density narrows like ``(4/(x a2))^(1/4)``
    once the quartic term dominates, which a fixed Gauss rule cannot follow).
    """

    def __init__(self, a2: float, quantum: bool = True, nfock: int = NFOCK):
        self.a2 = float(a2)
        self.quantum = bool(quantum)
        self.nfock = int(nfock)
        self._op = {}
        self._diag = {}
        if self.quantum:
            self.q, self.p = _qp(self.nfock)
            n = np.diag(np.arange(self.nfock, dtype = float))
            h = n + 0.5 * np.eye(self.nfock) + 0.25 * self.a2 * _pow_chain(self.q, 4)
            h = 0.5 * (h + h.conj().T)
            e, u = np.linalg.eigh(h)
            self.e = e - e[0]          # energies in units of omega, ground at 0
            self.u = u

    # -- quantum ----------------------------------------------------------
    def _operator(self, f):
        """``q^a p^b`` in the eigenbasis (a dense matrix), cached per monomial."""
        if f not in self._op:
            a, b = f
            op = _pow_chain(self.q, a) @ _pow_chain(self.p, b)
            self._op[f] = self.u.conj().T @ op @ self.u
        return self._op[f]

    def _diagonal(self, f, g):
        """``diag(O_f O_g)``, the only part of the product a trace needs."""
        if (f, g) not in self._diag:
            self._diag[(f, g)] = np.diag(self._operator(f) @ self._operator(g))
        return self._diag[(f, g)]

    def _quantum_moment(self, x, f, g):
        d = self._diagonal(f, g)
        w = np.exp(-x * self.e)
        z = w.sum()
        return complex(np.dot(w, d) / z)

    # -- classical --------------------------------------------------------
    def _classical_q(self, x, power):
        """``<q^power>`` of the classical quartic mode at ``beta*omega = x``.

        The density is ``exp(-x q^2/2 - x a2 q^4/4)``: Gaussian with width
        ``1/sqrt(x)`` or quartic with width ``(4/(x a2))^(1/4)``, whichever is
        narrower.  Rescaling ``q = u L`` by that width keeps the quadrature
        integrand ``O(1)`` in both regimes — the reason a fixed Gauss rule
        fails, and the reason the deep infrared must not be evaluated as an
        integral of a flat density (it overflows).
        """
        if power % 2:
            return 0.0
        x = float(x)
        if self.a2 == 0.0:
            return float((1.0 / x) ** (power / 2) *
                         _double_factorial(power - 1))
        length = min(1.0 / np.sqrt(x), (4.0 / (x * self.a2)) ** 0.25)
        alpha = 0.5 * x * length ** 2
        gamma = 0.25 * x * self.a2 * length ** 4
        f = lambda u: u ** power * np.exp(-(alpha * u * u + gamma * u ** 4))
        z = lambda u: np.exp(-(alpha * u * u + gamma * u ** 4))
        with warnings.catch_warnings():
            # the extreme infrared hits scipy's roundoff extrapolation warning
            # while still returning the rescaled value
            warnings.simplefilter("ignore")
            num = quad(f, 0.0, np.inf, limit = 200)[0]
            den = quad(z, 0.0, np.inf, limit = 200)[0]
        return float(length ** power * num / den)

    def _classical_moment(self, x, f, g):
        a, b = f
        c, d = g
        q = self._classical_q(x, a + c)
        if q == 0.0:
            return 0.0 + 0.0j
        k = b + d
        p = (1.0 / x) ** (k / 2) * _double_factorial(k - 1) if k % 2 == 0 else 0.0
        return complex(q * p)

    # -- public -----------------------------------------------------------
    def moment(self, x: float, f, g) -> complex:
        """``<f g>`` of this mode at inverse temperature ``x = beta*omega``.

        ``f`` and ``g`` are monomials ``(a, b)`` meaning ``q^a p^b``; the
        average is of the operator product ``f * g``.
        """
        if x <= 0.0:
            raise ValueError("the thermal average needs beta*omega > 0")
        x = float(x)
        if self.quantum:
            return self._quantum_moment(x, f, g)
        return self._classical_moment(x, f, g)

    # -- the checks the module promises -----------------------------------
    def variance(self, x: float):
        """``(<q^2>, <p^2>)`` at ``x``; unequal once ``a^2 > 0``."""
        return (self.moment(x, (2, 0), (0, 0)).real,
                self.moment(x, (0, 2), (0, 0)).real)


def _double_factorial(k: int) -> float:
    """``k!!`` for even ``k >= 0`` (``(-1)!! = 1``)."""
    if k < 0:
        return 1.0
    out = 1.0
    for v in range(k, 0, -2):
        out *= v
    return out


@functools.lru_cache(maxsize = None)
def oscillator(a2: float, quantum: bool = True, nfock: int = NFOCK) -> QuarticMode:
    """The (cached) single-mode object; the eigenproblem is solved once per a^2."""
    return QuarticMode(a2, quantum = quantum, nfock = nfock)


def _fock_size(x: float):
    """The basis size the schedule picks at ``beta*omega = x`` (``None``: classical)."""
    for x_min, nfock in FOCK_SCHEDULE:
        if x >= x_min:
            return nfock
    return None


def _gaussian_monomial(A, B, s):
    """``<q^A p^B>`` of the thermal oscillator — the Wick sum, all q left.

    ``sum_k C(A,k) C(B,k) k! <q p>^k s^((A+B-2k)/2) (A-k-1)!! (B-k-1)!!``,
    with ``<q p> = i/2`` and the factorials only for even remainders.  The
    normal-ordered formula alone would return 0 for ``<q p>`` and ``s^2`` for
    ``<q^2 p^2>``; the crossed contractions are what the engine needs
    (``<q^2 p^2> = s^2 - 1/2``, measured).
    """
    total = 0.0 + 0.0j
    for k in range(min(A, B) + 1):
        if (A - k) % 2 or (B - k) % 2:
            continue
        # C(A,k) C(B,k) k! = (A!/(A-k)!) (B!/(B-k)!) / k!
        total += (factorial_c(A, k) * factorial_c(B, k) / factorial(k)
                  * (0.5j) ** k
                  * _double_factorial(A - k - 1) * _double_factorial(B - k - 1)
                  * s ** ((A + B - 2 * k) // 2))
    return total


def _gaussian_moment(f, g, s):
    """``<f g>`` of the harmonic oscillator at variance ``s`` — exact, any ``x``.

    A truncated Fock trace cannot hold the thermal population at small
    ``beta*omega`` (at ``x = 0.02`` with 120 levels the variance is 21 % low), so
    the harmonic case keeps its closed form: normal-order ``f g`` and use
    :func:`_gaussian_monomial`.
    """
    from moment.anharm_mode import _mul_mono   # local: anharm_mode imports this module
    return sum(c * _gaussian_monomial(a, b, s)
               for (a, b), c in _mul_mono(f, g).items())


def factorial_c(n, k):
    """``n! / (n-k)!``."""
    out = 1
    for i in range(k):
        out *= (n - i)
    return out


def moment(a2: float, x: float, f, g, quantum: bool = True,
           nfock: int = None) -> complex:
    """``<f g>`` of one quartic mode at ``x = beta*omega``.

    ``quantum`` selects the statistics; ``nfock`` overrides the basis schedule
    (the checks use that to certify the schedule against a much larger basis).
    The harmonic case is closed form, and the deep infrared of the quartic one
    uses the classical average, where the quartic density confines the mode.
    """
    if not quantum:
        return oscillator(a2, quantum = False).moment(x, f, g)
    if a2 == 0.0:
        return _gaussian_moment(f, g, 0.5 / np.tanh(float(x) / 2.0))
    n = nfock if nfock is not None else _fock_size(float(x))
    if n is None:
        return oscillator(a2, quantum = False).moment(x, f, g)
    return oscillator(a2, nfock = n).moment(x, f, g)


# ---------------------------------------------------------------------------
# the pair kernels
# ---------------------------------------------------------------------------
def _J(w, lambd, wC, rescale, quadratic):
    """Spectral density in the rescaled units of the moment convention."""
    j = ohmic_J(w, lambd, wC)
    return j / rescale ** 2 if quadratic else j


@functools.lru_cache(maxsize = None)
def kernel(n: int, f, g, a2, beta, quantum = True, lambd = 0.0, wC = 1.0,
           rescale = 1.0, quadratic = False, dps = 31) -> complex:
    """``(2/pi) int_0^inf d omega J(omega) omega^n <f g>_(beta*omega)``.

    With ``a2 = 0`` this reproduces the harmonic kernels of ``moment.memory``:
    ``(1,0)x(1,0)`` is ``eta(n)`` and ``(1,0)x(0,1)`` is ``i theta(n) / 2``.
    The real and imaginary parts are integrated separately, because ``mu`` is
    complex as soon as the normal ordering matters.
    """
    def integrand(w):
        if w == 0:
            return 0.0            # J(0) = 0; the average is singular there
        return (2 / mp.pi * _J(w, lambd, wC, rescale, quadratic) * w ** n
                * moment(a2, beta * w, f, g, quantum = quantum))

    with mp.workdps(dps):
        re = mp.quad(lambda w: mp.re(integrand(w)), [0, mp.inf])
        im = mp.quad(lambda w: mp.im(integrand(w)), [0, mp.inf])
    return complex(float(re), float(im))


# %%
