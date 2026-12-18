# %%
"""Canonical (sorted) bath strings: normal ordering with the commutator terms.

A string of ``Y`` factors is a product of single sums, and different *orders* of
the same factors are different operators — ``q p`` against ``p q``.  Keeping the
order is correct (the pair kernel is ordered) but the number of reachable
strings then grows x2.15 (``a = 0``) to x2.5 (``a > 0``) per moment order, which
caps the engine at ``N ~ 15``.

Sorting each string by :func:`moment.yterm.algebra.factor_key` fixes both
problems, because the commutator of two factors is again one factor:

    F_1 F_2 = F_2 F_1 + [F_1, F_2] ,   [F_1, F_2] = one sum with c^(p_1 + p_2) .

So an out-of-order adjacent pair is swapped and the commutator is inserted as a
``p = 2`` factor at its canonical place; every swap reduces the inversion count
of the swapped term and the commutator shortens the string, so the rewrite
terminates.  The result is unique: the normally-ordered products of single sums
are independent operators (they carry distinct mode-index patterns), so the
sorted decomposition of a given string is its normal form.

With equal factors contiguous, the average may group them and multiply by their
count again — the grouping that the *ordered* representation made wrong
(``[B,A,C]`` against ``[A,B,C]``), and which the position recursion had to give
up (10 % at ``Omega_5``).

**Why the placement is position aware.**  The action replaces one factor or
inserts one at position 0, so the string is sorted *except* at that position.
:func:`place` bubbles the new factor left through the small keys and right
through the large ones from where it stands.  Inserting it "from the front"
instead would add a commutator for a factor that was already in order:
``x^2`` under ``iL_0`` on its second factor is ``x p`` (no commutator), while
front insertion gives ``x p + [p, x]`` and doubles the commutator — measured as a
``1.7e-2`` error at order 4 of the one-mode operator check.
"""
from functools import lru_cache

from moment.yterm.algebra import commutator, factor_key

# %%


def _combine(pairs):
    out = {}
    for coeff, string in pairs:
        out[string] = out.get(string, 0.0) + coeff
    return tuple((c, s) for s, c in sorted(out.items()) if c != 0.0)


@lru_cache(maxsize = 1 << 20)
def place(factor, left, right, quantum = True):
    """Canonical form of ``left * factor * right`` for sorted ``left``/``right``.

    Returns ``((coeff, sorted_string), ...)``: the swapped factor plus the
    commutators the swap generates, each inserted canonically into the sorted
    remainder.  Classically (``quantum=False``) the bath functions commute, so
    sorting is free: no commutator terms are generated.
    """
    if not quantum:
        return ((1.0, tuple(sorted(left + (factor,) + right,
                                  key = factor_key))),)
    if left and factor_key(left[-1]) > factor_key(factor):
        prev, lrest = left[-1], left[:-1]
        out = [(c, s) for c, s in place(factor, lrest, (prev,) + right)]
        for c1, new in commutator(prev, factor):
            for c2, s in _insert_left(new, lrest + right):
                out.append((c1 * c2, s))
        return _combine(out)
    if right and factor_key(factor) > factor_key(right[0]):
        nxt, rrest = right[0], right[1:]
        out = [(c, s) for c, s in place(factor, left + (nxt,), rrest)]
        for c1, new in commutator(factor, nxt):
            for c2, s in _insert_left(new, left + rrest):
                out.append((c1 * c2, s))
        return _combine(out)
    return ((1.0, left + (factor,) + right),)


def _insert_left(factor, rest, quantum = True):
    """Insert a factor at the front of a sorted string (bubbles it right)."""
    return place(factor, (), rest, quantum)


@lru_cache(maxsize = None)
def canonical(string, quantum = True):
    """Sorted normal form of an arbitrary string: ``((coeff, sorted_string), ...)``."""
    if not quantum:
        return ((1.0, tuple(sorted(string, key = factor_key))),)
    if not string:
        return ((1.0, ()),)
    head, rest = string[0], string[1:]
    out = []
    for c0, sorted_rest in canonical(rest):
        for c1, s in _insert_left(head, sorted_rest):
            out.append((c0 * c1, s))
    return _combine(out)
