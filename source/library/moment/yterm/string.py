# %%
"""Bath strings of ``Y`` factors, their Liouvillian action and their average.

A bath operator the moment hierarchy produces is a product of *factors*, each one
single sum over the modes,

    F = sum_j c_j^p w_j^m q_j^a p_j^b      represented as (p, m, a, b),

with ``p`` in ``{1, 2}``: ``p = 1`` for a factor descending from one
system-bath vertex, ``p = 2`` for one produced by ``[x, .]``, which collapses the
two sums into one.  Strings are kept in **canonical (sorted) order**
(:mod:`moment.yterm.order`), the normal form from commuting factors through each
other.

The bath average is fixed by the *continuum pairing rule*, not by Wick's theorem:
the equilibrium state factorizes over the modes, so a product of factors averages
to a sum over mode assignments, and in the continuum only assignments giving
every mode exactly two couplings survive.  Hence

    <F_1 ... F_n> = sum over perfect matchings of the p=1 factors
                    prod over pairs   kernel(m_i + m_j, [(a_i,b_i), (a_j,b_j)])
                    prod over p=2     kernel(m_i, [(a_i,b_i)])

each ``kernel`` being one exact single-mode expectation integrated against
``J`` (:class:`moment.yterm.table.BathKernels`).  The pair kernel is *ordered*;
sorting makes equal factors contiguous, which is what lets the matching group
them and multiply by their count.

Terms with ``p >= 3`` and an odd number of ``p = 1`` factors contribute zero in
the continuum (``REJECTED.md`` section 22).  Both are dropped at the projection,
and :class:`StringMoments` counts them so the size of the discarded continuum
correction is a reported number rather than an assumption.
"""
import numpy as np

from moment.yterm.algebra import comm_x, iL0, iL1
from moment.yterm.order import place

# %%

#: one factor of ``x`` itself: ``(p, m, a, b)``
X_FACTOR = (1, 0, 1, 0)


def pack(string):
    """Pack a canonical string into one ``bytes`` (4 bytes per factor).

    The ``terms`` dict carries one entry per reachable string -- 3.7e6 of them
    at order 25 -- and a tuple of tuples costs about 1 kB each against 33 + 4L
    bytes here: the difference is the peak memory of the production order.
    """
    out = bytearray()
    for p, m, a, b in string:
        out += bytes((p, m, a, b))
    return bytes(out)


def unpack(key):
    """Inverse of :func:`pack`."""
    return tuple((key[i], key[i + 1], key[i + 2], key[i + 3])
                 for i in range(0, len(key), 4))


def apply_bath(string, lam, quantum = True):
    """``iL_B`` of a string: ``(coeff, left, right, new_factor)`` per term.

    ``left``/``right`` are the sorted halves around the acted-on factor, so the
    caller places ``new_factor`` where the old one stood
    (:func:`order.place`) -- inserting from the front would add a commutator to
    a factor that was already in order.  ``quantum=False`` uses the Poisson
    rules (the descendant commutator terms are absent, the coefficients real).
    """
    for i, factor in enumerate(string):
        for coeff, new in (iL0(factor, quantum)
                           + iL1(factor, lam, quantum)):
            yield coeff, string[:i], string[i + 1:], new


def apply_int(string, quantum = True):
    """The two ``iL_int`` branches as ``(coeff, left, right, new_factor)``.

    Quantum: ``i[V x, op B] = i[V, op] (x B) + i op V [x, B]``.
    Classical: ``i[V,A]U - V{U,A}`` gives ``i[V, op] (x B) - V op {x, B}``:
    the first branch prepends ``x`` (``coeff = None`` marks that branch), the
    second replaces one factor by its Poisson bracket with ``x`` (``comm_x``);
    the caller attaches the system factor with the matching sign and side.
    """
    yield None, (), string, X_FACTOR
    for i, factor in enumerate(string):
        for coeff, new in comm_x(factor, quantum):
            yield coeff, string[:i], string[i + 1:], new


class StringMoments:
    """The moment skeleton of one run: strings keyed, system operators summed.

    ``kernels`` is a :class:`moment.yterm.table.BathKernels`; ``Hs``, ``V`` are
    the system matrices.  A term is ``string (packed) -> op``, where ``op`` is a
    ``(d, d)`` matrix (scalar projection) or a ``(N, d, d)`` array of basis
    operators (matrix projection).  Because the bath action does not touch
    ``op``, terms sharing a string are combined by summing ``op``, exactly as in
    the symbolic engine.
    """

    def __init__(self, kernels, Hs, V, quantum = True):
        self.kernels = kernels
        self.quantum = quantum
        self.Hs = np.asarray(Hs, dtype = complex)
        self.V = np.asarray(V, dtype = complex)
        self.match_cache = {}
        self.dropped_terms = 0     # strings outside the continuum pairing rule
        self.dropped_odd = 0       # of those, an odd number of couplings

    # ---------------- bath average ----------------
    def expectation(self, string):
        """Average of one string; zero outside the continuum pairing rule."""
        if not string:
            return 1.0
        if any(f[0] not in (1, 2) for f in string):
            self.dropped_terms += 1
            return 0.0
        p1 = tuple(f for f in string if f[0] == 1)
        p2 = [f for f in string if f[0] == 2]
        if len(p1) % 2:
            self.dropped_terms += 1
            self.dropped_odd += 1
            return 0.0
        total = 1.0
        for f in p2:
            total *= self.kernels.kernel(f[1], [(f[2], f[3])])
        return total * self._match(p1)

    def _match(self, state):
        """Sum over perfect matchings of a canonical tuple of ``p = 1`` factors.

        The strings are sorted, so equal factors are adjacent and choosing any
        of them leaves the same remaining sequence: the matching may group them
        and multiply by their count.  (On *unsorted* strings that grouping is
        wrong -- ``[B, A, C]`` against ``[A, B, C]`` -- which is why every string
        is sorted first; :mod:`moment.yterm.order`.)
        """
        if not state:
            return 1.0
        got = self.match_cache.get(state)
        if got is not None:
            return got
        head, rest = state[0], state[1:]
        total = 0.0
        i = 0
        while i < len(rest):
            other = rest[i]
            j = i
            while j < len(rest) and rest[j] == other:
                j += 1
            kern = self.kernels.kernel(head[1] + other[1],
                                       [(head[2], head[3]), (other[2], other[3])])
            if kern != 0.0:
                total += (j - i) * kern * self._match(rest[:i] + rest[i + 1:])
            i = j
        self.match_cache[state] = total
        return total

    # ---------------- Liouvillian action ----------------
    def _comm(self, a, op):
        """``[a, op]`` for a scalar ``op`` or a stack of basis operators."""
        if op.ndim == 2:
            return a @ op - op @ a
        return np.einsum("ij,ajk->aik", a, op) - np.einsum("aij,jk->aik", op, a)

    def _right(self, op, a):
        """``op @ a`` for a scalar ``op`` or a stack of basis operators."""
        if op.ndim == 2:
            return op @ a
        return np.einsum("aij,jk->aik", op, a)

    def _left(self, a, op):
        """``a @ op`` for a scalar ``op`` or a stack of basis operators."""
        if op.ndim == 2:
            return a @ op
        return np.einsum("ij,ajk->aik", a, op)

    @staticmethod
    def _add(terms, string, op):
        key = pack(string)
        if key in terms:
            terms[key] = terms[key] + op
        else:
            terms[key] = op.copy()

    def apply(self, terms, lam):
        """One ``iL`` on ``{packed string: op}``, kept in canonical order."""
        new = {}
        for key, op in terms.items():
            string = unpack(key)
            # i[H_s, op]
            self._add(new, string, 1.0j * self._comm(self.Hs, op))
            # i[H_B, string]: the Y rules already are i[H_B, .]
            for coeff, left, right, factor in apply_bath(string, lam,
                                                         self.quantum):
                for c2, nstr in place(factor, left, right, self.quantum):
                    self._add(new, nstr, coeff * c2 * op)
            # i[H_int, op x]
            for coeff, left, right, factor in apply_int(string, self.quantum):
                if coeff is None:
                    new_op = 1.0j * self._comm(self.V, op)
                elif self.quantum:
                    # i op V [x, B], with [x, B] = i * coeff * new factor
                    new_op = 1.0j * coeff * self._right(op, self.V)
                else:
                    # - V op {x, B}, with {x, B} = coeff * new factor
                    new_op = -coeff * self._left(self.V, op)
                for c2, nstr in place(factor, left, right, self.quantum):
                    self._add(new, nstr, c2 * new_op)
        return new

    # ---------------- projection ----------------
    def project(self, terms, A, sigma_0):
        """Sum ``op`` against the observable and weight by the bath average."""
        A = np.asarray(A, dtype = complex)
        projection = "scalar" if A.ndim == 2 else "matrix"
        if projection == "scalar":
            denominator = np.trace(A @ A.conj().T @ np.asarray(sigma_0))
            out = 0.0 + 0.0j
            for key, op in terms.items():
                ev = self.expectation(unpack(key))
                if ev == 0.0:
                    continue
                out += ev * np.trace(op @ A.conj().T @ np.asarray(sigma_0))
            return out / denominator
        out = np.zeros((A.shape[0], A.shape[0]), dtype = complex)
        for key, op in terms.items():
            ev = self.expectation(unpack(key))
            if ev == 0.0:
                continue
            out += ev * np.einsum("jab,iab->ji", op, np.conj(A))
        return out
