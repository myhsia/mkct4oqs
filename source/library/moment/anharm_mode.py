# %%
"""Monomial factors and the single-mode algebra of the residual hierarchy.

The residual hierarchy keeps the quartic force instead of projecting it away.
A bath factor is one mode-resolved monomial,

    F = sum_j c_j omega_j^n q_j^a p_j^b   (normal ordered, q before p),

so a term is an **ordered product of factors**, and the bath Liouvillian acts
on one factor at a time (it is a derivation, and the single-mode Hamiltonians
commute):

    i L_B (F_1 ... F_m) = sum_k F_1 ... (i[H_k, F_k]) ... F_m ,

with ``H_k = (omega_k/2)(p_k^2 + q_k^2) + (omega_k a^2/4) q_k^4``.  Because
every term of ``H_k`` scales as ``omega_k``, one application raises the factor's
power of ``omega`` by exactly one and changes nothing else: the whole hierarchy
carries ``n`` and the monomial, and no effective frequency ever appears.

A thermal average of a product of factors is the sum over *perfect matchings* of
the factors, each matched pair contributing the single-mode kernel of
:mod:`moment.anharm_kernels`,

    <F_i F_j> = sum_k c_k^2 omega_k^{n_i+n_j} <f_i f_j>_k
              = (2/pi) int J(omega) omega^{n_i+n_j} mu_{f_i f_j}(beta omega) d omega ,

with ``mu`` evaluated in the order the pair appears.  In the continuum this is
exact: a term in which three factors share one mode index is
``sum_k c_k^3 ~ sqrt(d omega)`` against the paired ``sum_k c_k^2 ~ J d omega``,
and a factor left unmatched is one such ``c^1`` sum.  That is the only
approximation the residual hierarchy makes, and it is the *same* ``d omega -> 0``
limit the harmonic method already assumes.

``check_anharm.py --algebra`` certifies the single-mode action against an exact
Fock-space commutator (quantum) and an independent sympy Poisson bracket
(classical); ``--pairing`` certifies the matching against full Gaussian Wick
contraction of the same factors.
"""
import time
from dataclasses import dataclass

import numpy as np
from math import factorial

from moment.anharm_kernels import kernel, oscillator
from moment.anharm_kernels import moment as pair_moment

#: A normal-ordered monomial ``q^a p^b`` times ``omega^n``.
@dataclass(frozen = True, slots = True)
class Factor:
    n: int
    a: int
    b: int

    def __str__(self):
        return f"q{self.a}p{self.b}@{self.n}"

    @property
    def degree(self) -> int:
        return self.a + self.b


def factor_key(factors):
    """The basis key of a term: the ordered tuple of factors."""
    return tuple(factors)


# ---------------------------------------------------------------------------
# polynomials in q, p: a dict {(a, b): coefficient}, always normal ordered
# ---------------------------------------------------------------------------
def _mul_mono(m1, m2):
    """``q^a1 p^b1 q^a2 p^b2`` in normal order.

    ``p^b q^a = sum_k (-i)^k k! C(b,k) C(a,k) q^(a-k) p^(b-k)``, so the whole
    product is a finite sum of normal-ordered monomials.
    """
    a1, b1 = m1
    a2, b2 = m2
    out = {}
    for k in range(min(a2, b1) + 1):
        coeff = (-1j) ** k * factorial(k) * _binom(b1, k) * _binom(a2, k)
        key = (a1 + a2 - k, b1 + b2 - k)
        out[key] = out.get(key, 0.0) + coeff
    return {k: v for k, v in out.items() if v != 0}


def _binom(n, k):
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


def _mul_poly(p, q):
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            for m, c in _mul_mono(m1, m2).items():
                out[m] = out.get(m, 0.0) + c1 * c2 * c
    return {k: v for k, v in out.items() if v != 0}


def _add_poly(p, q, sign = 1.0):
    out = dict(p)
    for m, c in q.items():
        out[m] = out.get(m, 0.0) + sign * c
    return {k: v for k, v in out.items() if v != 0}


def _mul_poly_comm(p, q):
    """The *commutative* product — the classical one, where q and p are numbers.

    Using :func:`_mul_poly` here would insert the quantum commutator terms and
    produce a bracket that is neither the Poisson bracket nor the commutator.
    """
    out = {}
    for (a1, b1), c1 in p.items():
        for (a2, b2), c2 in q.items():
            key = (a1 + a2, b1 + b2)
            out[key] = out.get(key, 0.0) + c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def _comm_poly(p, q):
    return _add_poly(_mul_poly(p, q), _mul_poly(q, p), -1.0)


#: ``H/omega`` of one mode, as a normal-ordered polynomial: ``(p^2+q^2)/2 + (a2/4)q^4``
def _h_poly(a2: float):
    return {(0, 2): 0.5, (2, 0): 0.5, (4, 0): 0.25 * a2}


# ---------------------------------------------------------------------------
# the single-mode bath Liouvillian, in units of omega
# ---------------------------------------------------------------------------
def iLB_monomial(a: int, b: int, a2: float, quantum: bool = True):
    """``i H/omega`` acting on ``q^a p^b``: ``{(a', b'): coefficient}``.

    ``H/omega = (p^2+q^2)/2 + (a2/4)q^4`` is the single-mode Hamiltonian in
    units of its frequency, so the caller raises ``omega^n`` by one.  The
    quantum action is the commutator, the classical one the Poisson bracket
    ``{., H/omega}`` -- which is what makes ``q -> +p`` and
    ``p -> -q - a^2 q^3`` in both branches.
    """
    mono = {(a, b): 1.0}
    if quantum:
        out = {}
        for m, c in _comm_poly(_h_poly(a2), mono).items():
            out[m] = out.get(m, 0.0) + 1j * c
        return {k: v for k, v in out.items() if v != 0}
    # classical: {f, h} = f_q h_p - f_p h_q, a commutative product throughout
    out = {}
    h_p = {(0, 1): 1.0}
    h_q = {(1, 0): 1.0, (3, 0): a2}
    f_q = {(max(a - 1, 0), b): float(a)} if a else {}
    f_p = {(a, max(b - 1, 0)): float(b)} if b else {}
    for m, c in _add_poly(_mul_poly_comm(f_q, h_p),
                          _mul_poly_comm(f_p, h_q), -1.0).items():
        out[m] = out.get(m, 0.0) + c
    return {k: v for k, v in out.items() if v != 0}


def iLB_factor(factor: Factor, a2: float, quantum: bool = True):
    """The bath Liouvillian on one factor: ``[(coeff, Factor), ...]``."""
    return [(coeff, Factor(factor.n + 1, a, b))
            for (a, b), coeff in iLB_monomial(factor.a, factor.b, a2,
                                              quantum = quantum).items()]


def iLB_term(factors, a2: float, quantum: bool = True):
    """One application to a term: the Leibniz sum over its factors.

    Each factor is replaced in place, so the caller receives
    ``(coeff, new_factors)`` pairs with the order preserved.
    """
    out = []
    for k, factor in enumerate(factors):
        for coeff, new in iLB_factor(factor, a2, quantum = quantum):
            out.append((coeff, factors[:k] + (new,) + factors[k + 1:]))
    return out


# ---------------------------------------------------------------------------
# the interaction: multiplying by the coupling factor q (U(q) = alpha q)
# ---------------------------------------------------------------------------
def multiply_factors(left, right):
    """The ordered product ``left * right`` of two factor tuples."""
    return tuple(left) + tuple(right)


# ---------------------------------------------------------------------------
# the moment recursion
# ---------------------------------------------------------------------------
def _poly_terms(poly_coeffs):
    """``[(alpha, n), ...]`` of ``U(q) = sum_n alpha_n q^n``, as the drivers build it."""
    a_n = poly_coeffs[:-1]
    order_list = list(reversed(range(1, len(a_n) + 1)))
    return [(a, n) for a, n in zip(a_n, order_list) if a != 0]


def _interaction(n):
    """The coupling factor ``q^n`` as a tuple of factors."""
    return tuple(Factor(0, 1, 0) for _ in range(n))


def apply_L(factors, a2, quantum, poly_terms, frozen = ()):
    """One application of ``iL`` to one term, written as ``(factors, frozen)``.

    Yields ``(factors, frozen, A, B, coeff)`` meaning ``G -> coeff * A @ G @ B``.
    The bath part is the Leibniz sum of the single-mode action.

    The interaction is the one place the branches differ.  Quantum is
    ``i[V,.]U``, which inserts the coupling factor on one side.  Classical is
    ``i[V,.]U - V{.,U}``: the first term does the same, and the second contracts
    ``U'(q)`` with **one** existing factor, ``{U, F} = alpha n sum_j c_j^2
    omega_j^n dF/dp``, removing that factor and leaving a frozen one.  The frozen
    factor is already index-contracted, so it averages alone -- which is exactly
    the ``theta_{n_k}`` factor of the harmonic classical generator.
    """
    out = []
    out.append((factors, frozen, "Hs", "I", 1j))
    out.append((factors, frozen, "I", "Hs", -1j))
    for coeff, new in iLB_term(factors, a2, quantum = quantum):
        out.append((new, frozen, "I", "I", coeff))
    factors, frozen = tuple(factors), tuple(frozen)
    for alpha, n in poly_terms:
        if quantum:
            out.append((_interaction(n) + factors, frozen, "V", "I", 1j * alpha))
            out.append((factors + _interaction(n), frozen, "I", "V", -1j * alpha))
            continue
        out.append((_interaction(n) + factors, frozen, "V", "I", 1j * alpha))
        out.append((factors + _interaction(n), frozen, "I", "V", -1j * alpha))
        for i, fi in enumerate(factors):
            if fi.b == 0:
                continue          # {q, q^a} = 0
            rest = factors[:i] + factors[i + 1:]
            deriv = (Factor(fi.n, fi.a, fi.b - 1),)
            out.append((_interaction(n - 1) + rest if n > 1 else rest,
                        frozen + deriv, "V", "I", -alpha * n * fi.b))
    return out


def anharm_moments(Nmax, Hs, V, A, sigma_0, anharmon, beta, quantum = True,
                   poly_coeffs = None, lambd = 0.0, wC = 1.0, rescale = 1.0,
                   quadratic = False, max_factors = None, kernel_a2 = None,
                   timing = None, max_degree = None):
    """``[Omega_1, ..., Omega_Nmax]`` of the residual hierarchy.

    Both projections, the same convention as ``block_moments``: a ``(N, d, d)``
    ``A`` gives the ``(d, d)`` matrix moments, a single ``(d, d)`` ``A`` the
    scalar ones projected with ``w = vec_C(A sigma_0)``.

    A deliberately plain implementation — a dict of ``(factors, frozen, G)`` and
    one on-the-fly application per order — because the point of this stage is
    that the *algebra* is right, not that it is fast.  ``max_factors`` truncates
    the number of bath factors per term (exact when it exceeds the moment order,
    since one application can insert at most one).

    ``kernel_a2`` overrides the quartic coefficient of the *reference state* the
    kernels are averaged in, independently of the Liouvillian: ``kernel_a2 = 0``
    is a Gaussian reference with the exact quartic dynamics.  Two coefficients
    are therefore in play — the dynamics and the state — and mixing them up is
    the pitfall this module has already been bitten by.
    """
    if kernel_a2 is None:
        kernel_a2 = anharmon ** 2
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]
    Hs = np.asarray(Hs, dtype = np.complex128)
    V = np.asarray(V, dtype = np.complex128)
    A = np.asarray(A)
    scalar = A.ndim == 2
    dim = 1 if scalar else A.shape[0]
    # the constant part of U(q) is absorbed into the system Hamiltonian
    Hs = Hs + poly_coeffs[-1] * V
    poly_terms = _poly_terms(poly_coeffs)
    labels = {"I": np.eye(Hs.shape[0], dtype = np.complex128), "Hs": Hs, "V": V}
    conjA = A.conj()
    if scalar:
        # carry a one-deep stack so the same einsum applies to both projections
        target = ((A @ np.asarray(sigma_0)).T)[None]
        start = A.astype(np.complex128)[None]
    else:
        target = None
        start = A.astype(np.complex128)

    # the bath expectation of a term does not depend on the order it appears in,
    # so it is computed once per distinct key (the matching sum is not cached
    # inside ``average`` -- the kernels are, the enumeration is not)
    _ev_cache = {}

    def _ev(key):
        if key not in _ev_cache:
            _ev_cache[key] = average(
                key[0], kernel_a2, beta, quantum = quantum, lambd = lambd,
                wC = wC, rescale = rescale, quadratic = quadratic,
                frozen = key[1])
        return _ev_cache[key]

    t_cpu, t_wall = time.process_time(), time.perf_counter()
    # ``blocks[j]`` is the operator ``A_j`` itself: the engine's vec/block
    # convention cancels a transpose pair, and carrying the raw ``A_j`` is what
    # reproduces it (carrying ``A_j^T`` transposes every moment)
    X = {((), ()): start}
    moments = []
    for _order in range(1, Nmax + 1):
        newX = {}
        for (factors, frozen), block in X.items():
            if max_factors is not None and len(factors) > max_factors:
                continue
            # iLB_monomial takes the *squared* quartic coefficient
            for new, new_fr, left, right, coeff in apply_L(
                    factors, anharmon ** 2, quantum, poly_terms, frozen):
                if max_factors is not None and len(new) > max_factors:
                    continue
                if max_degree is not None and any(
                        f.a + f.b > max_degree for f in new):
                    continue
                val = coeff * np.einsum("ad,jdq,qe->jae", labels[left], block,
                                        labels[right])
                key = (new, new_fr)
                newX[key] = newX[key] + val if key in newX else val
        X = {k: v for k, v in newX.items() if np.any(v)}
        if scalar:
            value = 0.0 + 0.0j
            for (factors, frozen), block in X.items():
                ev = _ev((factors, frozen))
                if ev != 0:
                    value += ev * np.sum(block * target)
            moments.append(complex(value))
        else:
            omega = np.zeros((dim, dim), dtype = np.complex128)
            for (factors, frozen), block in X.items():
                ev = _ev((factors, frozen))
                if ev != 0:
                    omega += ev * np.einsum("jdq,idq->ji", block, conjA)
            moments.append(omega)
        if timing is not None:
            timing.append((_order, time.process_time() - t_cpu,
                           time.perf_counter() - t_wall))
    return moments


# ---------------------------------------------------------------------------
# the thermal average: the perfect matchings of the ordered factor tuple
# ---------------------------------------------------------------------------
def matchings(items):
    """Every perfect matching of the ordered list, as pairs ``(i, j)``, i < j."""
    if not items:
        yield []
        return
    first = items[0]
    for k in range(1, len(items)):
        pair = (first, items[k])
        rest = items[1:k] + items[k + 1:]
        for tail in matchings(rest):
            yield [pair] + tail


def average(factors, a2, beta, quantum = True, lambd = 0.0, wC = 1.0,
            rescale = 1.0, quadratic = False, frozen = ()):
    """``<prod factors>``: the sum over perfect matchings.

    An odd number of factors has no matching and therefore averages to zero at
    leading order in the continuum -- which is the same statement as the
    Gaussian parity rule the harmonic engine uses.
    """
    n = len(factors)
    if n % 2:
        return 0.0 + 0.0j
    # a frozen factor has already spent its index contraction: the classical
    # interaction {U, F} lands on a single mode (weight c_j^2), so it is a
    # c-number sum and needs no partner
    pre = 1.0 + 0.0j
    for f in frozen:
        pre *= kernel(f.n, (f.a, f.b), (0, 0), a2, beta, quantum = quantum,
                      lambd = lambd, wC = wC, rescale = rescale,
                      quadratic = quadratic)
    if n == 0:
        return pre
    total = 0.0 + 0.0j
    for pairs in matchings(list(range(n))):
        term = pre
        for i, j in pairs:
            fi, fj = factors[i], factors[j]
            term *= kernel(fi.n + fj.n, (fi.a, fi.b), (fj.a, fj.b), a2, beta,
                           quantum = quantum, lambd = lambd, wC = wC,
                           rescale = rescale, quadratic = quadratic)
        total += term
    return total


#

# ---------------------------------------------------------------------------
# the discrete reference: the same algebra with explicit mode indices
# ---------------------------------------------------------------------------
def _insert_mode(entries, j, mono, coeff, left = False):
    """Put ``mono = q^a p^b`` at mode ``j``: ``[(entries, coeff), ...]``.

    Two monomials at the same mode do not commute, so the product expands into
    *several terms* -- the commutator terms that the collective representation
    folds into the pair kernel.  Keeping them, each as its own key, is what makes
    this the exact reference; returning them as extra entries of one key would
    break the "one monomial per mode" invariant.
    """
    for k, mm in entries:
        if k != j:
            continue
        out = []
        for (a2, b2), c2 in _mul_mono(mono if left else mm,
                                      mm if left else mono).items():
            key = tuple((kk, (a2, b2) if kk == j else mm2)
                        for kk, mm2 in entries)
            out.append((key, coeff * c2))
        return out
    return [(tuple(list(entries) + [(j, mono)]), coeff)]


def discrete_moments(Nmax, omega, c, Hs, V, A, anharmon, beta, quantum = True,
                     poly_coeffs = None, max_entries = None):
    """``[Omega_1, ..., Omega_Nmax]`` of an explicit bath of exact quartic modes.

    The **exact** reference for the continuum truncation: every bath polynomial
    is a product of monomials at *distinct* modes, the Liouvillian acts
    monotonically on each, and the average factorises over modes because they
    are independent.  No pairing is assumed anywhere -- when two factors land on
    the same mode their commutator is expanded instead.  ``omega``/``c`` come
    from ``qutils.ohmic_modes``, so ``sum_j c_j^2 f(w_j) -> (2/pi) int J f``.
    """
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]
    if not quantum:
        raise NotImplementedError("the classical interaction is not implemented")
    omega = np.asarray(omega, dtype = float)
    c = np.asarray(c, dtype = float)
    Hs = np.asarray(Hs, dtype = np.complex128)
    V = np.asarray(V, dtype = np.complex128)
    A = np.asarray(A)
    dim = A.shape[0]
    Hs = Hs + poly_coeffs[-1] * V
    poly_terms = _poly_terms(poly_coeffs)
    labels = {"I": np.eye(Hs.shape[0], dtype = np.complex128), "Hs": Hs, "V": V}
    conjA = A.conj()
    a2 = anharmon ** 2
    if max_entries is None:
        max_entries = Nmax

    cache = {}

    def mode_ev(j, mono):
        key = (j, mono)
        if key not in cache:
            cache[key] = pair_moment(a2, beta * omega[j], mono, (0, 0))
        return cache[key]

    def step(block, left, right, val, key, newX):
        if max_entries is not None and len(key) > max_entries:
            return
        v = val * np.einsum("ad,jdq,qe->jae", labels[left], block, labels[right])
        if key in newX:
            newX[key] += v
        else:
            newX[key] = v

    X = {(): A.astype(np.complex128)}
    moments = []
    for _order in range(1, Nmax + 1):
        newX = {}
        for entries, block in X.items():
            step(block, "Hs", "I", 1j, tuple(entries), newX)
            step(block, "I", "Hs", -1j, tuple(entries), newX)
            for k, mono in entries:
                for mono2, coeff in iLB_monomial(mono[0], mono[1], a2).items():
                    key = tuple((kk, mono2 if kk == k else mm)
                                for kk, mm in entries)
                    step(block, "I", "I", coeff * omega[k], key, newX)
            for alpha, n in poly_terms:
                for j in range(len(omega)):
                    for side, val, lflag in (("V", 1j, True), ("I", -1j, False)):
                        state = [(tuple(entries), val * alpha * c[j])]
                        for _ in range(n):
                            state = [(k2, c2)
                                     for k1, c1 in state
                                     for k2, c2 in _insert_mode(
                                         k1, j, (1, 0), c1, left = lflag)]
                        for key, coeff in state:
                            other = "I" if side == "V" else "V"
                            step(block, side, other, coeff, key, newX)
        X = {k: v for k, v in newX.items() if np.any(v)}
        omega_n = np.zeros((dim, dim), dtype = np.complex128)
        for entries, block in X.items():
            ev = 1.0 + 0.0j
            for k, mono in entries:
                ev *= mode_ev(k, mono)
                if ev == 0:
                    break
            if ev != 0:
                omega_n += ev * np.einsum("jdq,idq->ji", block, conjA)
        moments.append(omega_n)
    return moments

#

# ---------------------------------------------------------------------------
# the same hierarchy, assembled as a sparse matrix
# ---------------------------------------------------------------------------
def anharm_moments_sparse(Nmax, Hs, V, A, sigma_0, anharmon, beta,
                          quantum = True, poly_coeffs = None, lambd = 0.0,
                          wC = 1.0, rescale = 1.0, quadratic = False,
                          max_factors = None, kernel_a2 = None, timing = None,
                          njobs = 1, innermax = 1, max_degree = None):
    """``anharm_moments`` with the transitions assembled once into a CSR matrix.

    The dict version applies the Liouvillian on the fly every order, which is
    what makes it a faithful reference and hopeless as a regenerator: at 25
    moments a single case did not finish in 12 h on a node.  This path reuses
    the block engine -- ``BathStringBasis`` for the reachable keys (the key shape
    ``(factors, frozen)`` already matches ``((), ())`` and ``key_order`` already
    counts factors) and ``BlockLiouvillian`` for the assembly -- so one matvec
    replaces the whole Python transition loop.  The truncation is unchanged: a
    term is kept while it has at most ``max_factors`` factors, which is exact
    for the moments because one application adds at most one.

    ``check_anharm.py --residual`` runs both and compares.
    """
    from moment.block_sp.bath_basis import BathStringBasis
    from moment.block_sp.block_L import BlockLiouvillian

    if kernel_a2 is None:
        kernel_a2 = anharmon ** 2
    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0]
    if max_factors is None:
        max_factors = Nmax
    Hs = np.asarray(Hs, dtype = np.complex128)
    V = np.asarray(V, dtype = np.complex128)
    A = np.asarray(A)
    scalar = A.ndim == 2
    dim = 1 if scalar else A.shape[0]
    Hs = Hs + poly_coeffs[-1] * V
    poly_terms = _poly_terms(poly_coeffs)
    labels = {"I": np.eye(Hs.shape[0], dtype = np.complex128), "Hs": Hs, "V": V}
    conjA = A.conj()
    t_cpu, t_wall = time.process_time(), time.perf_counter()

    def apply_key(key):
        factors, frozen = key
        out = {}
        # iLB_monomial takes the *squared* quartic coefficient
        for new, new_fr, left, right, coeff in apply_L(
                factors, anharmon ** 2, quantum, poly_terms, frozen):
            if len(new) > max_factors:
                continue
            if max_degree is not None and any(
                    f.a + f.b > max_degree for f in new):
                continue
            k = ((new, new_fr), left, right)
            out[k] = out.get(k, 0.0) + coeff
        return {k: v for k, v in out.items() if v != 0}

    cache = {}
    basis = BathStringBasis(max_factors, Nmax, apply_fn = apply_key,
                            cache = cache, pbar = None, njobs = njobs,
                            innermax = innermax)
    missing = [k for k in basis.keys if k not in cache]
    for k in missing:
        cache[k] = apply_key(k)

    triples = []
    for key in basis.keys:
        b = basis.index_of(key)
        for (akey, left, right), coeff in cache[key].items():
            a = basis.index_of(akey, default = -1)
            if a == -1:
                continue
            triples.append((a, b, left, right, complex(coeff)))
    L = BlockLiouvillian(basis, triples, labels)
    L_csr = L.to_sparse()
    L.triples = []

    nb, m = len(basis), Hs.shape[0] ** 2
    i_empty = basis.index_of(((), ()))
    ev = np.zeros(nb, dtype = np.complex128)
    for i, key in enumerate(basis.keys):
        ev[i] = average(key[0], kernel_a2, beta, quantum = quantum,
                        lambd = lambd, wC = wC, rescale = rescale,
                        quadratic = quadratic, frozen = key[1])

    if scalar:
        target = (A @ np.asarray(sigma_0)).reshape(-1, order = "C")
        denominator = np.trace(A @ A @ np.asarray(sigma_0))
        x = np.zeros(nb * m, dtype = np.complex128)
        x[i_empty * m:(i_empty + 1) * m] = A.astype(np.complex128).reshape(
            -1, order = "F")
        moments = []
        for _order in range(1, Nmax + 1):
            x = L_csr @ x
            moments.append(complex(np.dot(ev, x.reshape(nb, m) @ target)
                                   / denominator))
            if timing is not None:
                timing.append((_order, time.process_time() - t_cpu,
                               time.perf_counter() - t_wall))
        return moments

    X = np.zeros((nb * m, dim), dtype = np.complex128)
    X[i_empty * m:(i_empty + 1) * m] = A.transpose(0, 2, 1).reshape(m, dim)
    moments = []
    for _order in range(1, Nmax + 1):
        X = L_csr @ X
        blocks = np.stack([L.vec_to_blocks(X[:, j]) for j in range(dim)], axis = 1)
        Y = np.einsum("b,bjdq->jdq", ev, blocks)
        moments.append(np.einsum("jdq,idq->ji", Y, conjA))
        if timing is not None:
            timing.append((_order, time.process_time() - t_cpu,
                           time.perf_counter() - t_wall))
    return moments

# %%
