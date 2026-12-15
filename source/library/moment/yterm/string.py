# %%
"""Bath strings of ``Y`` factors, their Liouvillian action and their average.

A bath operator the moment hierarchy produces is an ordered product of *factors*,
each one single sum over the modes,

    F = sum_j c_j^p w_j^m q_j^a p_j^b      represented as (p, m, a, b),

with ``p`` in ``{1, 2}``: ``p = 1`` for a factor descending from one
system-bath vertex, ``p = 2`` for one produced by ``[x, .]``, which collapses the
two sums into one.  The bath average is fixed by the *continuum pairing rule*,
not by Wick's theorem: the equilibrium state factorizes over the modes, so a
product of factors averages to a sum over mode assignments, and in the continuum
only assignments giving every mode exactly two couplings survive.  Hence

    <F_1 ... F_n> = sum over perfect matchings of the p=1 factors
                    prod over pairs   kernel(m_i + m_j, [(a_i,b_i), (a_j,b_j)])
                    prod over p=2     kernel(m_i, [(a_i,b_i)])

each ``kernel`` being one exact single-mode expectation integrated against
``J`` (:class:`moment.yterm.table.BathKernels`).  A pair's kernel is *ordered* —
``<q^a p^b q^a' p^b'>`` is not the transpose of ``<q^a' p^b' q^a p^b>`` — so the
two factors go in the order they occupy in the string.

Terms with ``p >= 3`` and an odd number of ``p = 1`` factors contribute zero in
the continuum (``REJECTED.md`` section 22): ``sum_k c_k^p f(w_k)`` diverges as
``sqrt(N)`` for ``p = 1`` and dies as ``1/N`` for ``p = 4``.  Both are dropped at
the projection, and :class:`StringMoments` counts them so the size of the
discarded continuum correction is a reported number rather than an assumption.
"""
import numpy as np

from moment.yterm.algebra import comm_x, iL0, iL1

# %%

#: one factor of ``x`` itself: ``(p, m, a, b)``
X_FACTOR = (1, 0, 1, 0)


def apply_bath(string, lam):
    """``iL_B`` of a string: the derivation, one factor at a time."""
    out = []
    for i, factor in enumerate(string):
        for coeff, new in iL0(factor) + iL1(factor, lam):
            out.append((coeff, string[:i] + (new,) + string[i + 1:]))
    return out


def apply_int(string):
    """The two bath strings ``iL_int`` produces, with their coefficients.

    ``i[V x, op B] = i[V, op] (x B) + i op V [x, B]``, so one string prepends
    ``x`` and the other replaces a factor by its commutator with ``x``; the
    coefficient returned here is the branch's bath-side factor, and the caller
    attaches the matching system factor (``i[V, op]`` or ``i op V``).
    """
    out = [(None, (X_FACTOR,) + string)]
    for i, factor in enumerate(string):
        for coeff, new in comm_x(factor):
            out.append((coeff, string[:i] + (new,) + string[i + 1:]))
    return out


class StringMoments:
    """The moment skeleton of one run: strings keyed, system operators summed.

    ``kernels`` is a :class:`moment.yterm.table.BathKernels`; ``Hs``, ``V`` are
    the system matrices.  A term is ``string -> op``, where ``op`` is a ``(d, d)``
    matrix (scalar projection) or a ``(N, d, d)`` array of basis operators (matrix
    projection).  Because the bath action does not touch ``op``, terms sharing a
    string are combined by summing ``op``, exactly as in the symbolic engine.
    """

    def __init__(self, kernels, Hs, V):
        self.kernels = kernels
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
        """Sum over perfect matchings of an ordered tuple of ``p = 1`` factors.

        The recursion pairs the *first* factor with every later position and
        recurses on the remaining sequence.  Grouping equal factors and
        multiplying by their count is **not** valid here: two copies of one type
        at different positions leave different remaining *orders* (``[B,A,C]``
        against ``[A,B,C]``), and the pair kernel is order sensitive.  Memoising
        on the remaining sequence keeps that exact.
        """
        if not state:
            return 1.0
        got = self.match_cache.get(state)
        if got is not None:
            return got
        head, rest = state[0], state[1:]
        total = 0.0
        for j, other in enumerate(rest):
            kern = self.kernels.kernel(head[1] + other[1],
                                       [(head[2], head[3]), (other[2], other[3])])
            if kern == 0.0:
                continue
            total += kern * self._match(rest[:j] + rest[j + 1:])
        self.match_cache[state] = total
        return total

    # ---------------- Liouvillian action ----------------
    def apply(self, terms, lam):
        """One ``iL`` on ``{string: op}``."""
        new = {}
        for string, op in terms.items():
            # i[H_s, op]
            self._add(new, string, 1.0j * self._comm(self.Hs, op))
            # i[H_B, string]: the Y rules already are i[H_B, .]
            for coeff, nstr in apply_bath(string, lam):
                self._add(new, nstr, coeff * op)
            # i[H_int, op x]
            for coeff, nstr in apply_int(string):
                if coeff is None:
                    new_op = 1.0j * self._comm(self.V, op)
                else:
                    new_op = 1.0j * coeff * self._right(op, self.V)
                self._add(new, nstr, new_op)
        return new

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

    @staticmethod
    def _add(terms, string, op):
        if string in terms:
            terms[string] = terms[string] + op
        else:
            terms[string] = op.copy()

    # ---------------- projection ----------------
    def project(self, terms, A, sigma_0):
        """Sum ``op`` against the observable and weight by the bath average."""
        A = np.asarray(A, dtype = complex)
        projection = "scalar" if A.ndim == 2 else "matrix"
        if projection == "scalar":
            denominator = np.trace(A @ A.conj().T @ np.asarray(sigma_0))
            out = 0.0 + 0.0j
            for string, op in terms.items():
                ev = self.expectation(string)
                if ev == 0.0:
                    continue
                out += ev * np.trace(op @ A.conj().T @ np.asarray(sigma_0))
            return out / denominator
        out = np.zeros((A.shape[0], A.shape[0]), dtype = complex)
        for string, op in terms.items():
            ev = self.expectation(string)
            if ev == 0.0:
                continue
            out += ev * np.einsum("jab,iab->ji", op, np.conj(A))
        return out
