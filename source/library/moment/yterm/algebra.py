# %%
"""The quartic bath in the single-oscillator (``Y``) basis: the exact algebra.

Every term the two bath Liouvillians generate from the collective coordinate
``x = sum_j c_j q_j`` is one sum over the modes with **one** coupling constant,

    Y_m^{a,b} = sum_j c_j w_j^m q_j^a p_j^b ,

so the whole moment algebra closes on ``(m, a, b)`` instead of multiplying
bath strings.  That is what makes the quartic bath tractable: the string basis
of ``moment/block_sp`` grows ``x2.36`` per order (``REJECTED.md`` section 21)
because the quartic vertex is a *sum*, while a ``Y`` term stays a single sum.

Conventions
-----------
``iL A = i [H, A]`` (Heisenberg, so ``dA/dt = iL A``), ``hbar = 1``, and the
bath is the dimensionless form used by ``qutils``,

    H_B = sum_j w_j (p_j^2 + q_j^2)/2 + lam * sum_j w_j q_j^4/4 ,
    [q_j, p_j] = i ,   <q_j^2>_0 = coth(beta w_j / 2) / 2 .

The two Liouvillians, ``iL_0 = i[H_B^{(2)}, .]`` and ``iL_1 = i[H_B^{(4)}, .]``,
act on one ``Y`` term as (derived from McCoy, verified against the explicit
Fock-space commutator to ``1e-13`` for every monomial with ``a+b <= 6``):


    iL_0 Y_m^{a,b} =   a      Y_{m+1}^{a-1,b+1}
                     - i a(a-1)/2     Y_{m+1}^{a-2,b}
                     - b      Y_{m+1}^{a+1,b-1}
                     + i b(b-1)/2     Y_{m+1}^{a,b-2}

    iL_1 Y_m^{a,b} = - lam b            Y_{m+1}^{a+3,b-1}
                     + 3i lam b(b-1)/2  Y_{m+1}^{a+2,b-2}
                     + lam b(b-1)(b-2)  Y_{m+1}^{a+1,b-3}
                     - 6i lam C(b,4)    Y_{m+1}^{a,b-4}

Both branches raise ``m`` by one, so ``(iL)^n x`` carries ``m = n`` exactly.

Coupling bookkeeping
--------------------
A term also carries ``p``, the power of the coupling constant it bears: ``p=1``
for a factor descending from one system-bath vertex, ``p=2`` for one produced by
``[x, .]`` (which collapses the two sums into one).  In the continuum limit

    sum_k c_k^p f(w_k) = (2/pi) int J(w) f(w) dw   only for p = 2,

``p=1`` diverges as the mode density (measured: ``sum c_k f`` grows
``~sqrt(N)``) and ``p>=3`` vanishes (``sum c_k^4 f ~ 1/N``).  So an odd power of
the coupling has no continuum limit and no term may carry one at the end of a
moment; see ``REJECTED.md`` section 22.
"""
from math import comb, factorial

# %%


def iL0(factor, quantum = True):
    """``iL_0`` of one ``Y`` factor: ``(p, m, a, b) -> [(coeff, factor), ...]``.

    Classical (``quantum=False``): the Poisson bracket ``{Y, H_0}`` keeps only
    the two classical transport terms (the descendant terms are quantum
    commutators and vanish), with real coefficients.
    """
    p, m, a, b = factor
    out = []
    if a >= 1:
        out.append((a, (p, m + 1, a - 1, b + 1)))
    if a >= 2 and quantum:
        out.append((-0.5j * a * (a - 1), (p, m + 1, a - 2, b)))
    if b >= 1:
        out.append((-b, (p, m + 1, a + 1, b - 1)))
    if b >= 2 and quantum:
        out.append((0.5j * b * (b - 1), (p, m + 1, a, b - 2)))
    return out


def iL1(factor, lam, quantum = True):
    """``iL_1`` of one ``Y`` factor; empty for ``lam = 0``.

    Classical (``quantum=False``): ``{Y, H_1}`` with
    ``H_1 = (lam/4) sum_j w_j q_j^4`` keeps only the single real term
    ``-lam b Y_{m+1}^{a+3,b-1}``.
    """
    p, m, a, b = factor
    if lam == 0.0:
        return []
    out = []
    if b >= 1:
        out.append((-lam * b, (p, m + 1, a + 3, b - 1)))
    if quantum:
        if b >= 2:
            out.append((1.5j * lam * b * (b - 1), (p, m + 1, a + 2, b - 2)))
        if b >= 3:
            out.append((lam * b * (b - 1) * (b - 2), (p, m + 1, a + 1, b - 3)))
        if b >= 4:
            out.append((-6.0j * lam * comb(b, 4), (p, m + 1, a, b - 4)))
    return out


def comm_x(factor, quantum = True):
    """``[x, Y]`` (quantum) or ``{x, Y}`` (classical) of one factor.

    The two sums collapse, so ``p -> p + 1``:

        [x, Y_m^{a,b}] = i b sum_k c_k^2 w_k^m q_k^a p_k^{b-1}   (quantum),
        {x, Y_m^{a,b}} =   b sum_k c_k^2 w_k^m q_k^a p_k^{b-1}   (classical).

    A ``p=2`` factor is already a single mode, so no further collapse is
    possible (``p=3`` is dropped downstream).
    """
    p, m, a, b = factor
    if b == 0:
        return []
    return [((1.0j if quantum else 1.0) * b, (p + 1, m, a, b - 1))]


def y_chain(lam, n_max):
    """``(iL)^n x`` for ``n = 0 .. n_max``, one dict ``{(m, a, b): coeff}`` each.

    ``x = Y_0^{1,0}``; every term of order ``n`` carries ``m = n``, which is the
    structural fact that lets a moment be read as a single ``J`` integral.
    """
    terms = {(0, 1, 0): 1.0}
    history = [dict(terms)]
    for _ in range(n_max):
        new = {}
        for (m, a, b), c in terms.items():
            for coeff, (_, ma, aa, bb) in (iL0((1, m, a, b))
                                           + iL1((1, m, a, b), lam)):
                new[(ma, aa, bb)] = new.get((ma, aa, bb), 0.0) + c * coeff
        terms = {k: v for k, v in new.items() if v != 0.0}
        history.append(terms)
    return history


def merge(monos, quantum = True):
    """Normal-order an ordered monomial product onto ``(A, B)`` coefficients.

    ``monos`` is a tuple of ``(a, b)`` meaning ``q^a p^b`` in that order.  Uses
    ``p^B q^a = sum_s C(B,s) C(a,s) s! (-i)^s q^(a-s) p^(B-s)``, so the result is
    independent of the state and of ``w``.  Verified against the explicit matrix
    products in ``check_y.py``.  Classical (``quantum=False``): the phase-space
    variables commute, so the exponents simply add.
    """
    if not quantum:
        return {(sum(a for a, _ in monos), sum(b for _, b in monos)): 1.0}
    out = {(0, 0): 1.0}
    for a, b in monos:
        new = {}
        for (aa, bb), c in out.items():
            for s in range(min(bb, a) + 1):
                coef = comb(bb, s) * comb(a, s) * factorial(s) * (-1.0j) ** s
                key = (aa + a - s, bb + b - s)
                new[key] = new.get(key, 0.0) + c * coef
        out = new
    return out


def factor_key(factor):
    """Total order on ``Y`` factors: q-carrying before p-carrying, then labels.

    A canonical (sorted) string makes equal factors contiguous, which is what
    lets the average group them and multiply by their count: two copies at
    different positions would otherwise leave different remaining *orders*.
    Putting every factor with a q-part before every factor with a p-part is the
    bosonic normal order, so a surviving pair is always ``<q^a p^b q^c p^d>`` in
    that order.
    """
    _, m, a, b = factor
    return (b > 0, m, a, b)


def commutator(f1, f2):
    """``[F_1, F_2]`` collapsed onto the same mode: one sum with ``p1 + p2``.

    ``[sum_j c_j^p1 w_j^m1 M1, sum_k c_k^p2 w_k^m2 M2]`` keeps only ``j = k``,
    so the result is a sum over ``(A, B)`` of single factors carrying the
    product of the weights.  Terms with ``p1 + p2 > 2`` have no continuum limit
    and are dropped (``p`` never decreases, so this is exact in the continuum).
    """
    p1, m1, a1, b1 = f1
    p2, m2, a2, b2 = f2
    if p1 + p2 > 2:
        return []
    pos = merge(((a1, b1), (a2, b2)))
    neg = merge(((a2, b2), (a1, b1)))
    out = []
    for A, B in pos.keys() | neg.keys():
        c = pos.get((A, B), 0.0) - neg.get((A, B), 0.0)
        if c != 0.0:
            out.append((complex(c), (p1 + p2, m1 + m2, A, B)))
    return out
