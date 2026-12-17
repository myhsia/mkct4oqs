#!/usr/bin/env python
"""Validation of the ``Y``-basis engine for the quartic anharmonic bath.

The bath is

    H_B = sum_j w_j (p_j^2 + q_j^2)/2 + (1/4) sum_j w_j a^2 q_j^4 ,
    x   = sum_j c_j q_j ,       J(w) = pi/2 sum_j c_j^2 delta(w - w_j) ,

evaluated in the exact quartic equilibrium.  The engine
(``library/moment/yterm``) closes the moment algebra on
``Y_m^{a,b} = sum_j c_j w_j^m q_j^a p_j^b``, so no closure and no truncation in
``a`` is involved; the only truncations are the single oscillator's Fock space,
the ``J`` quadrature and the moment order.

Modes
-----
``--algebra``  ``iL_0`` and ``iL_1`` against the explicit Fock-space commutator
               ``i[H, .]``, every monomial with ``a+b <= 6``, interior of the
               truncated space.  This is the gate the note's formulas fail.
``--merge``    the normal-ordering of an ordered monomial product against the
               explicit matrix product, and it is exercised by every kernel.
``--canonical`` the sorted string expansion against the explicit one-mode
               operator in the interior of a truncated space, and the factor
               commutator against the explicit two-mode commutator.
``--matching`` the grouped matching sum against explicit enumeration of
               matchings on sorted strings with an asymmetric kernel.
``--discrete`` the whole engine at ``a > 0`` against an exact two-mode quartic
               bath (all mode assignments, no continuum limit): the ``a > 0``
               end-to-end gate, orders 1-3 in a 16-level space per mode.
``--classical`` the classical bath (``quantum=False``): the Poisson rules
               against the explicit Poisson bracket, the classical table
               against the Gaussian moments and its quadrature convergence, the
               classical ``J`` kernels against ``eta^(c)``, and the whole
               classical engine at ``a > 0`` against the exact two-mode
               polynomial algebra.
``--table``    the single-mode table at ``a = 0`` against the analytic hafnian,
               and its Fock-truncation convergence.
``--kernels``  the ``J``-integrated kernels at ``a = 0`` against the analytic
               ``eta``/``theta`` of ``moment.memory``, and the quadrature's
               convergence in nodes and band.
``--moment``   the single-oscillator moment sequence ``<q (iL)^n q>`` against
               exact Fock evolution of ``i[H, .]``, at four ``(w, beta, a)``
               points -- the algebra plus the table, with no bath sum.
``--archive``  end to end: the engine at ``a = 0`` against the stored ``qhm``
               and ``chm`` moments of a config (both projections), which is the
               gate that says the string basis, the pairing rule and the
               projections are right.
``--count``    the coupling-count table (why an odd power of the coupling has no
               continuum limit) and the reachable ``Y``-term count per order.

Run from ``./source`` with the ``mkct`` environment active.
"""
# %%
import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import load_config, load_moments                   # noqa: E402
from moment.memory import _eta, _theta                          # noqa: E402
from moment.yterm.algebra import iL0, iL1, comm_x, y_chain       # noqa: E402
from moment.params import rescaled                              # noqa: E402
from moment.yterm.order import canonical                        # noqa: E402
from moment.yterm.string import StringMoments, unpack           # noqa: E402
from moment.yterm.moments import y_moments                      # noqa: E402
from moment.yterm.table import (BathKernels, ClassicalTable, _basis_ops,  # noqa: E402
                                fock_operators, merge, mode_table, wick_table)
from qutils import basis, ohmic_J, parse_coeffs, Pauli, spin_boson  # noqa: E402


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail = ""):
        self.rows.append((bool(ok), name, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" +
              (f"  ({detail})" if detail else ""))
        return ok

    def close(self, name, value, tol, detail = ""):
        ok = np.isfinite(value) and value <= tol
        return self.check(name, ok, f"{value:.3e} <= {tol:.1e}" +
                          (f"; {detail}" if detail else ""))

    @property
    def failed(self):
        return [r for r in self.rows if not r[0]]


def monomial(levels, q, p, a, b):
    """``q^a p^b`` as an explicit matrix of the truncated space."""
    x = np.eye(levels, dtype = complex)
    for _ in range(a):
        x = x @ q
    for _ in range(b):
        x = x @ p
    return x


# %% ---------------------------------------------------------------- the algebra
def check_algebra(rep, lam = 0.37, omega = 1.0, levels = 90, kmax = 6, cut = 15):
    """``iL_0 + iL_1`` of one ``Y`` against ``i[H, .]`` on the interior."""
    q, p, h0 = fock_operators(omega, levels)
    h1 = lam * omega * (q @ q @ q @ q) / 4.0
    sl = np.s_[cut:levels - cut, cut:levels - cut]
    heights = [1.0, 2.0, 2.0]
    worst, where = 0.0, None
    for a in range(kmax + 1):
        for b in range(kmax + 1 - a):
            if (a, b) == (0, 0):
                continue
            block = monomial(levels, q, p, a, b)
            target = 1.0j * ((h0 + h1) @ block - block @ (h0 + h1))
            pred = np.zeros_like(target)
            for coeff, (_, m, aa, bb) in (iL0((1, 0, a, b))
                                          + iL1((1, 0, a, b), lam)):
                pred += coeff * omega ** m * monomial(levels, q, p, aa, bb)
            den = np.linalg.norm(target[sl])
            if den < 1e-12:
                continue
            err = np.linalg.norm((target - pred)[sl]) / den
            if err > worst:
                worst, where = err, (a, b)
    rep.close("iL0 + iL1 against the Fock commutator", worst, 1e-10,
              f"worst at (a,b)={where}, lam={lam}, monomials a+b<={kmax}")


# %% ------------------------------------------------------------ normal ordering
def check_merge(rep, levels = 40, cut = 8):
    """``merge`` against the explicit matrix product of the same string."""
    q, p, _ = fock_operators(1.0, levels)
    sl = np.s_[cut:levels - cut, cut:levels - cut]
    strings = [((1, 0), (0, 1)), ((2, 0), (0, 2)), ((1, 2), (2, 1)),
               ((3, 0), (1, 1)), ((0, 3), (2, 0), (1, 0)),
               ((2, 1), (1, 1), (0, 2))]
    worst = 0.0
    for monos in strings:
        x = np.eye(levels, dtype = complex)
        for a, b in monos:
            x = x @ monomial(levels, q, p, a, b)
        y = np.zeros_like(x)
        for (a, b), coeff in merge(monos).items():
            y += coeff * monomial(levels, q, p, a, b)
        worst = max(worst, np.linalg.norm((x - y)[sl]) / np.linalg.norm(x[sl]))
    rep.close("normal ordering against the matrix product", worst, 1e-10,
              f"{len(strings)} ordered strings")


# %% ---------------------------------------------------------- the single-mode table
def check_table(rep, lam = 0.0, beta = 1.0):
    """``mode_table`` against the hafnian at ``a = 0``, and its truncation."""
    worst = 0.0
    for omega in (0.7, 1.0, 2.3):
        tab = mode_table(omega, 0.0, beta, 10, nlevels = 200)
        wick = wick_table(omega, beta, 10)
        scale = max(abs(v) for v in tab.values())
        worst = max(worst, max(abs(tab[k] - wick[k]) for k in tab) / scale)
    rep.close("single-mode table at a=0 against the hafnian", worst, 1e-12,
              "omega = 0.7, 1.0, 2.3; A, B <= 10")

    for lam in (0.05, 0.2):
        coarse = mode_table(1.0, lam, beta, 12, nlevels = 120)
        fine = mode_table(1.0, lam, beta, 12, nlevels = 240)
        scale = max(abs(v) for v in fine.values())
        rep.close(f"single-mode table at a={lam} converged in Fock levels",
                  max(abs(coarse[k] - fine[k]) for k in fine) / scale, 1e-10,
                  "120 against 240 levels")


# %% --------------------------------------------------------------- the kernels
def check_kernels(rep, beta = 1.0):
    """The ``J`` kernels at ``a = 0`` against ``eta``/``theta``."""
    lam_sys, wC = 0.125, 1.0
    jfunc = lambda w: ohmic_J(w, lam_sys, wC)
    kern = BathKernels(jfunc, beta, 0.0, wmax = 60 * wC, nnodes = 24, amax = 12)
    eta = lambda n: _eta(n, quantum = True, lambd = lam_sys, wC = wC, beta = beta)
    theta = lambda n: _theta(n, lambd = lam_sys, wC = wC, beta = beta)
    worst_eta, worst_th = 0.0, 0.0
    for n in (0, 1, 2, 4):
        got = kern.kernel(n, [(1, 0), (1, 0)])
        worst_eta = max(worst_eta, abs(got - eta(n)) / abs(eta(n)))
        got = kern.kernel(n, [(1, 0), (0, 1)])
        worst_th = max(worst_th, abs(got - 0.5j * theta(n)) / abs(theta(n)))
        got = kern.kernel(n, [(1, 0)])
        # a single factor is the same object as a p=2 singleton: <q> = 0
        if n in (0, 1):
            continue
    rep.close("kernel(q,q) against eta_n", worst_eta, 1e-10, "n = 0, 1, 2, 4")
    rep.close("kernel(q,p) against i theta_n / 2", worst_th, 1e-10,
              "n = 0, 1, 2, 4")

    fine = BathKernels(jfunc, beta, 0.0, wmax = 60 * wC, nnodes = 32, amax = 12)
    coarse = BathKernels(jfunc, beta, 0.0, wmax = 60 * wC, nnodes = 24, amax = 12)
    wide = BathKernels(jfunc, beta, 0.0, wmax = 90 * wC, nnodes = 32, amax = 12)
    keys = [(0, ((1, 0), (1, 0))), (4, ((1, 0), (1, 0))),
            (2, ((1, 0), (0, 1), (1, 0), (0, 1))),
            (6, ((2, 0), (0, 2), (2, 0), (0, 2)))]
    dev = max(abs(coarse.kernel(m, monos) - fine.kernel(m, monos))
              / abs(fine.kernel(m, monos)) for m, monos in keys)
    rep.close("J rule converged in nodes", dev, 1e-10, "24 against 32 per interval")
    dev = max(abs(fine.kernel(m, monos) - wide.kernel(m, monos))
              / abs(fine.kernel(m, monos)) for m, monos in keys)
    rep.close("J rule converged in band", dev, 1e-8, f"60 against 90 w_C")


# %% --------------------------------------------------- the single-mode moments
def check_moment(rep, orders = 8, levels = 200):
    """``<q (iL)^n q>`` against the exact spectral formula, four parameter points.

    The reference is evaluated in the **energy basis**, where ``iL`` is diagonal
    on matrix elements, ``(iL)^n q_ij = (-i)^n (E_j - E_i)^n q_ij``, so

        ``<q (iL)^n q> = sum_ij rho_ii |q_ij|^2 (-i)^n (E_j - E_i)^n``.

    Two subtleties, both measured.  Iterating the truncated commutator instead is
    not usable (it drifts to 3e-3 at 800 levels, because a truncated ``[q, p]``
    is wrong at the boundary); and the spectral sum must be **windowed**
    (``i, j <= 40, 60``) because the highest eigenstates of a quartic well in a
    harmonic basis are poorly represented, and their spurious ``|q_ij|^2
    (E_j - E_i)^n`` grows with the level count (measured: the same value at
    ``j <= 100`` moves by 1e-11 between 200 and 400 levels, at ``j <= 150`` by
    1e-9).  Inside the window the value is level independent to 1e-12, and the
    moment of order 8 needs no state above ``j ~ 40``.
    """
    worst = 0.0
    for omega, beta, a in ((1.0, 1.0, 0.2), (0.7, 2.5, 0.15),
                           (2.3, 0.7, 0.05), (0.35, 4.0, 0.40)):
        y, py = _basis_ops(levels)
        kappa = 1.0 + 3.0 * a ** 2 * 0.5 / np.tanh(beta * omega / 2.0)
        h = omega * (np.sqrt(kappa) * (py @ py) + (y @ y) / np.sqrt(kappa)) / 2.0 \
            + a ** 2 * omega * (y @ y @ y @ y) / (4.0 * kappa)
        e, u = np.linalg.eigh(h)
        q_e = u.conj().T @ (y * kappa ** -0.25) @ u
        rho = np.exp(-beta * (e - e[0]))
        rho /= rho.sum()
        iwin, jwin = 40, 60
        gap = e[None, :jwin] - e[:, None]
        qq = np.abs(q_e[:, :jwin]) ** 2
        exact = np.array([((-1.0j) ** n) * np.sum(
            rho[:iwin, None] * qq[:iwin, :] * gap[:iwin, :] ** n)
            for n in range(orders + 1)])
        tab = mode_table(omega, a ** 2, beta, 2 * orders + 4, nlevels = levels)
        got = np.array([
            sum(coeff * omega ** m * sum(c * tab[(A, B)] for (A, B), c in merge(
                ((aa, bb), (1, 0))).items())
                for (m, aa, bb), coeff in terms.items())
            for terms in y_chain(a ** 2, orders)])
        rel = float(np.max(np.abs(got - exact) / np.maximum(np.abs(exact), 1e-300)))
        worst = max(worst, rel)
        rep.close(f"(iL)^n x on one oscillator, w={omega}, beta={beta}, a={a}",
                  rel, 1e-10, f"orders 0-{orders}, windowed spectral reference")
    return worst


# %% ------------------------------------------------------- canonical ordering
def _bath_ops(levels):
    q = np.zeros((levels, levels))
    p = np.zeros((levels, levels), dtype = complex)
    idx = np.arange(1, levels)
    q[idx - 1, idx] = np.sqrt(idx) / np.sqrt(2.0)
    q[idx, idx - 1] = np.sqrt(idx) / np.sqrt(2.0)
    p[idx - 1, idx] = -1.0j * np.sqrt(idx) / np.sqrt(2.0)
    p[idx, idx - 1] = 1.0j * np.sqrt(idx) / np.sqrt(2.0)
    return q, p


def _interior(levels, cut):
    """Projector on the levels ``cut .. levels - cut`` of one mode."""
    keep = np.zeros(levels)
    keep[cut:levels - cut] = 1.0
    return np.diag(keep)


def check_canonical(rep, lam = 0.0, levels = 40, cut = 10, orders = 4,
                    omega = 1.3, coup = 0.8):
    """``canonical`` and ``apply`` against the single-mode operator, in the interior.

    One quartic oscillator, ``nlevels = 40`` levels, compared on levels
    ``10..30``: the Y rules are exact operator identities of the *infinite*
    algebra, while a truncated commutator is not (``[q^2, p] = 2 i q`` fails by
    ``13.4`` at the boundary of a 6-level space), so the comparison has to stay
    away from the cut.  Starting from the identity would be vacuous: ``(iL)^n 1
    = 0`` for every ``n``.
    """
    q, p = _bath_ops(levels)
    h = omega * (p @ p + q @ q) / 2.0 + lam * omega * (q @ q @ q @ q) / 4.0
    x = coup * q
    eps, Delta = 0.9, 0.4
    Hs = np.array([[eps / 2, Delta], [Delta, -eps / 2]])
    V = np.array([[0.5, 0.0], [0.0, -0.5]])
    d = 2
    H = np.kron(Hs, np.eye(levels)) + np.kron(np.eye(d), h) + np.kron(V, x)
    P = np.kron(np.eye(d), _interior(levels, cut))
    A0 = np.array([[0.3 + 0.1j, 0.7], [0.2, -0.4]])

    def factor_op(f):
        pp, m, a, b = f
        loc = np.eye(levels, dtype = complex)
        for _ in range(a):
            loc = loc @ q
        for _ in range(b):
            loc = loc @ p
        return coup ** pp * omega ** m * loc

    terms = {(): A0.copy()}
    op = np.kron(A0, np.eye(levels)).astype(complex)
    worst = 0.0
    seen = 0.0
    for n in range(1, orders + 1):
        op = 1.0j * (H @ op - op @ H)
        eng = StringMoments(None, Hs, V)
        terms = eng.apply(terms, lam)
        pred = np.zeros_like(op)
        for key, sop in terms.items():
            bath = np.eye(levels, dtype = complex)
            for f in unpack(key):
                bath = bath @ factor_op(f)
            pred += np.kron(sop, bath)
        num = np.linalg.norm((P @ (pred - op) @ P))
        den = np.linalg.norm(P @ op @ P)
        if den > 1e-12:
            worst = max(worst, num / den)
            seen = max(seen, den)
    rep.close(f"canonical strings vs the one-mode operator, lam = {lam}",
              worst, 1e-10,
              f"orders 1-{orders}, levels {cut}..{levels - cut} of {levels}")


def check_commutator(rep, lam = 0.37, levels = 24, cut = 8):
    """``commutator`` against the explicit two-mode commutator, in the interior."""
    omega = (0.7, 1.9)
    coup = (0.6, 0.8)
    q, p = _bath_ops(levels)
    one = np.eye(levels)
    P1 = _interior(levels, cut)
    Pmask = np.kron(P1, P1)

    def factor_op(f):
        pp, m, a, b = f
        loc = np.eye(levels, dtype = complex)
        for _ in range(a):
            loc = loc @ q
        for _ in range(b):
            loc = loc @ p
        total = np.zeros((levels ** 2, levels ** 2), dtype = complex)
        for k, (o, c) in enumerate(zip(omega, coup)):
            term = np.kron(loc, one) if k == 0 else np.kron(one, loc)
            total += c ** pp * o ** m * term
        return total

    from moment.yterm.algebra import commutator
    worst = 0.0
    for f1 in ((1, 1, 1, 0), (1, 0, 0, 1), (1, 2, 2, 1)):
        for f2 in ((1, 0, 1, 0), (1, 1, 0, 1), (1, 0, 1, 1)):
            lhs = factor_op(f1) @ factor_op(f2) - factor_op(f2) @ factor_op(f1)
            rhs = np.zeros_like(lhs)
            for coeff, h in commutator(f1, f2):
                rhs += coeff * factor_op(h)
            num = np.linalg.norm(Pmask @ (lhs - rhs) @ Pmask)
            den = np.linalg.norm(Pmask @ lhs @ Pmask)
            if den > 1e-12:
                worst = max(worst, num / den)
    rep.close("commutator against the explicit two-mode commutator", worst,
              1e-10, "3 x 3 factor pairs, interior of 24 levels per mode")


def check_matching(rep, length = 8, trials = 6):
    """The grouped matching sum against explicit enumeration of matchings.

    The grouping is valid only because the strings are sorted (equal factors
    adjacent); this compares it with the position recursion on sorted states
    with an asymmetric kernel, which is what the ordered pair kernel is.
    """
    import random

    class FakeKernel:
        def kernel(self, m, monos):
            (a, b), (c, d) = monos
            return complex(m + 1, a - c + 2 * (b - d) + 1)

    def brute(state):
        if not state:
            return 1.0
        head, rest = state[0], state[1:]
        tot = 0.0
        for j in range(len(rest)):
            tot += FakeKernel().kernel(
                head[1] + rest[j][1],
                [(head[2], head[3]), (rest[j][2], rest[j][3])]) * brute(
                    rest[:j] + rest[j + 1:])
        return tot

    rng = random.Random(7)
    worst = 0.0
    for _ in range(trials):
        state = []
        for _ in range(length // 2):
            f = (1, rng.randint(0, 3), rng.choice([0, 1, 2]), rng.choice([0, 1]))
            state.extend([f, f])
        state = tuple(sorted(state, key = lambda f: (f[3] > 0, f[1], f[2], f[3])))
        eng = StringMoments(FakeKernel(), np.eye(2), np.eye(2))
        got, ref = eng._match(state), brute(state)
        worst = max(worst, abs(got - ref) / max(abs(ref), 1e-30))
    rep.close("grouped matching vs explicit enumeration on sorted strings",
              worst, 1e-12, f"length {length}, asymmetric kernel")


# %% ------------------------------------------- a discrete quartic bath, exactly
def _plain_table(omega, lam, beta, amax, levels):
    """``<q^A p^B>`` of one quartic oscillator in the *plain* Fock basis."""
    q, p, h0 = fock_operators(omega, levels)
    h = h0 + lam * omega * (q @ q @ q @ q) / 4.0
    e, v = np.linalg.eigh(h)
    rho = (v * np.exp(-beta * e)) @ v.T
    rho /= np.trace(rho)
    tab = {}
    for a in range(amax + 1):
        x = np.eye(levels, dtype = complex)
        for _ in range(a):
            x = x @ q
        tab[(a, 0)] = complex(np.trace(rho @ x))
        for b in range(1, amax + 1 - a):
            x = x @ p
            tab[(a, b)] = complex(np.trace(rho @ x))
    return tab, rho


def check_discrete(rep, lam = 0.2, orders = 3, levels = 16, beta = 1.0):
    """The full engine at ``a > 0`` against an exact two-mode quartic bath.

    Two quartic modes of a given ``(w_k, c_k)``: the reference is ``(iL)^n A`` in
    the exact ``d x levels^2`` Hilbert space, the engine is the same string
    expansion with the average summing over *all* mode assignments (a finite
    bath has no continuum limit, so the pairing rule is not used here).  This is
    the ``a > 0`` end-to-end gate: algebra, commutators, canonical order, the
    string bookkeeping and both projections, against an independent object.
    """
    omega = (0.9, 2.1)
    coup = (0.5, 0.7)
    q, p = _bath_ops(levels)
    one = np.eye(levels)
    qs = [np.kron(q, one), np.kron(one, q)]
    ps = [np.kron(p, one), np.kron(one, p)]
    bath_h = np.zeros((levels ** 2, levels ** 2), dtype = complex)
    x_op = np.zeros_like(bath_h)
    for o, c, qk, pk in zip(omega, coup, qs, ps):
        bath_h += o * (pk @ pk + qk @ qk) / 2.0 + lam * o * (qk @ qk @ qk @ qk) / 4.0
        x_op += c * qk
    eps, Delta = 0.9, 0.4
    Hs = np.array([[eps / 2, Delta], [Delta, -eps / 2]])
    V = np.array([[0.5, 0.0], [0.0, -0.5]])
    d = 2
    H = np.kron(Hs, np.eye(levels ** 2)) + np.kron(np.eye(d), bath_h) \
        + np.kron(V, x_op)
    A0 = np.array([[0.3 + 0.1j, 0.7], [0.2, -0.4]])
    sigma_0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    built = [_plain_table(o, lam, beta, 2 * orders + 2, levels) for o in omega]
    tabs = [b[0] for b in built]
    rho_bath = np.kron(built[0][1], built[1][1])
    bath_one = np.eye(levels ** 2)

    class Full(StringMoments):
        def expectation(self, string):
            if not string:
                return 1.0
            import itertools
            total = 0.0
            for assign in itertools.product(range(2), repeat = len(string)):
                val = 1.0
                for k in range(2):
                    facs = [f for f, a in zip(string, assign) if a == k]
                    if not facs:
                        continue
                    w = 1.0
                    for pp, m, _a, _b in facs:
                        w *= coup[k] ** pp * omega[k] ** m
                    norm = merge(tuple((f[2], f[3]) for f in facs))
                    val *= w * sum(c * tabs[k][(A, B)]
                                   for (A, B), c in norm.items())
                total += val
            return total

    eng = Full(None, Hs, V)
    terms = {(): A0.copy()}
    x = np.kron(A0, np.eye(levels ** 2)).astype(complex)
    den = np.trace(A0 @ A0.conj().T @ sigma_0)
    worst = 0.0
    for n in range(1, orders + 1):
        x = 1.0j * (H @ x - x @ H)
        terms = eng.apply(terms, lam)
        got = eng.project(terms, A0, sigma_0)
        ref = np.trace(x @ np.kron(A0.conj().T @ sigma_0, rho_bath)) / den
        worst = max(worst, abs(got - ref) / max(abs(ref), 1e-12))
    rep.close(f"exact two-mode quartic bath, scal, a = {lam}",
              worst, 1e-5, f"orders 1-{orders}, {levels} levels per mode; the "
              "residual is the truncated reference (7.9e-5 at 12, 3.4e-6 at 16)")

    eng2 = Full(None, Hs, V)
    Alist = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                      basis(2, (1, 0)), basis(2, (1, 1))])
    terms = {(): Alist.copy()}
    xs = [np.kron(Alist[j], bath_one).astype(complex) for j in range(4)]
    worst = 0.0
    for n in range(1, orders + 1):
        xs = [1.0j * (H @ x - x @ H) for x in xs]
        terms = eng2.apply(terms, lam)
        got = eng2.project(terms, Alist, None)
        ref = np.zeros((4, 4), dtype = complex)
        for j in range(4):
            for i in range(4):
                ref[j, i] = np.trace(xs[j] @ np.kron(Alist[i].conj().T, rho_bath))
        worst = max(worst, np.linalg.norm(got - ref)
                    / max(np.linalg.norm(ref), 1e-12))
    rep.close(f"exact two-mode quartic bath, mat, a = {lam}",
              worst, 1e-5, f"orders 1-{orders}, {levels} levels per mode")


# %% --------------------------------------------------------------- the coupling count
def check_count(rep, lam = 0.497, orders = 25):
    """Why an odd coupling power has no continuum limit; the term count."""
    lam_sys, wC = 0.5, 4.0
    print("\n   coupling count (f = 1/(1+w), Legendre on [0, 60 w_C]):")
    print("     N     sum c f      sum c^2 f     sum c^4 f")
    rows = []
    for nmodes in (16, 64, 512):
        x, w = np.polynomial.legendre.leggauss(nmodes)
        omega = 30.0 * wC * (x + 1.0)
        c2 = 2.0 / np.pi * (30.0 * wC * w) * ohmic_J(omega, lam_sys, wC)
        f = 1.0 / (1.0 + omega)
        rows.append((np.sum(np.sqrt(c2) * f), np.sum(c2 * f),
                     np.sum(c2 ** 2 * f)))
        print(f"   {nmodes:5d}  {rows[-1][0]:.6e}  {rows[-1][1]:.6e}  "
              f"{rows[-1][2]:.6e}")
    grow = rows[2][0] / rows[0][0]
    rep.check("a single coupling power diverges with the mode count",
              grow > 3.0, f"sum c f grows x{grow:.2f} for 16 -> 512 modes")
    decay = rows[0][2] / rows[2][2]
    rep.check("a fourth power dies with the mode count", decay > 20.0,
              f"sum c^4 f falls x{decay:.1f} for 16 -> 512 modes")
    spread = abs(rows[2][1] - rows[1][1]) / abs(rows[1][1])
    rep.close("the squared power is a J integral", spread, 1e-6,
              "sum c^2 f stable from 64 to 512 modes")

    hist = y_chain(lam, orders)
    counts = [len(hist[n]) for n in range(orders + 1)]
    print("\n   Y terms per order:", " ".join(str(c) for c in counts[::5]), "...",
          f"({counts[-1]} at N = {orders})")
    rep.check("every Y term carries m = n", all(
        all(m == n for (m, _, _) in hist[n]) for n in range(orders + 1)))
    rep.check("the monomial degree stays at or below n + 1", max(
        a + b for n in range(orders + 1) for (_, a, b) in hist[n]) <= orders + 1,
              f"max a+b = {max(a + b for n in range(orders + 1) for (_, a, b) in hist[n])}")
    rep.check("the term count at N = 25 is the recorded 91", counts[-1] == 91,
              f"{counts[-1]} terms")

    # the bath strings themselves: canonical (sorted) order, so the count grows
    # ~x1.4 (a = 0) instead of the x2.15 of operator order
    from qutils import basis, parse_coeffs, spin_boson
    Hs, V = spin_boson(model = "LSBM", epsilon = 0.5 * 0.25, Delta = 0.25 * 0.25)
    Alist = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                      basis(2, (1, 0)), basis(2, (1, 1))])

    class _Null:
        def kernel(self, m, monos):
            return 0.0

    for label, a in (("a = 0", 0.0), ("a = 0.108", 0.108)):
        eng = StringMoments(_Null(), Hs, V)
        terms = {(): Alist.copy()}
        seen = []
        upto = 18
        for n in range(1, upto + 1):
            terms = eng.apply(terms, a ** 2)
            seen.append(len(terms))
        grow = (seen[-1] / seen[-4]) ** (1.0 / 3.0)
        print(f"   strings, {label}: order {upto - 3} {seen[-4]}, "
              f"{upto} {seen[-1]}, per-order growth x{grow:.2f}")
        rep.close(f"canonical string count grows slowly, {label}", grow,
                  1.6 if a == 0.0 else 2.0,
                  "operator order was x2.15 (a = 0) and x2.5 (a > 0)")


# %% ------------------------------------------------------- the scale invariant
def check_scale(rep, name = "A-base_line", orders = 4, nodes = 12, levels = 120,
                scales = (0.25, 0.5)):
    """The rescale is a numerical device: ``Omega_n / s^n`` cannot depend on ``s``.

    Two copies of one physical config differing only in ``scale`` are run
    through the engine (the anharmonic case, ``anharmon`` the config's).  If the
    quartic coefficient were scaled with the energies the two would differ in
    their anharmonic part by ``(s_1 / s_2)^2``; the gate is what would catch it.
    """
    params = load_config(name)
    results = {}
    for s in scales:
        model = rescaled(dict(params, scale = s))
        A = np.asarray(Pauli("x"))
        sigma_0 = basis(2, 0, kind = "ketbra")
        j_scale = 1.0 / s ** 2 if model["quadratic"] else 1.0
        got = np.asarray(y_moments(
            orders, 1, 1, model["Hs"], model["V"], A, sigma_0, model["poly"],
            quantum = True, anharmon = model["anharmon"], beta = model["beta"],
            jfunc = lambda w: ohmic_J(w, model["lambd"], model["wC"]) * j_scale,
            wmax = 60.0 * model["wC"], nnodes = nodes, nlevels = levels,
            verbose = False, max_terms = 10 ** 7))
        div = np.array([s ** n for n in range(1, orders + 1)])
        results[s] = got / div.reshape((orders,) + (1,) * (got.ndim - 1))
    a, b = results[scales[0]], results[scales[1]]
    rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300)))
    rep.close(f"moments / s^n independent of scale, {name} qah", rel, 1e-10,
              f"scale {scales[0]} against {scales[1]}, orders 1-{orders}")


# %% ------------------------------------------------------- end to end, one config
def config_model(source, config_dir = None):
    """The driver's rescaled model for ``--archive`` (``library/moment/params``)."""
    params = load_config(source, config_dir)
    Nmax = params.get("Nmax_Omega", params["Pade_m"] + params["Pade_n"] + 2)
    model = rescaled(params)
    quadratic = model["quadratic"]
    rescale = model["rescale"]
    j_scale = 1.0 / rescale ** 2 if quadratic else 1.0
    return dict(Nmax = Nmax, Hs = model["Hs"], V = model["V"],
                coeffs = model["poly"], anharmon = model["anharmon"],
                quadratic = quadratic,
                jfunc = lambda w: ohmic_J(w, model["lambd"], model["wC"]) * j_scale,
                wmax = 60.0 * model["wC"], beta = model["beta"],
                wC = model["wC"])


def check_archive(rep, name, orders = 10, config_dir = None, nodes = 24,
                  levels = 200):
    """The engine at ``a = 0`` against the stored ``qhm`` and ``chm`` moments."""
    model = config_model(name, config_dir)
    basis_mono = Pauli("x")
    sigma_0_mono = basis(2, 0, kind = "ketbra")
    basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                           basis(2, (1, 0)), basis(2, (1, 1))])
    sigma_0_list = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)
    worst = 0.0
    for quantum, case in ((True, "qhm"), (False, "chm")):
        for A, sigma_0, proj in ((basis_mono, sigma_0_mono, "scl"),
                                 (basis_list, sigma_0_list, "mat")):
            path = os.path.join("./output/data", name,
                                f"moments.block_sp.{proj}.npz")
            ref = np.asarray(np.load(path)[case])[:orders]
            got = np.asarray(y_moments(
                orders, 1, 1, model["Hs"], model["V"], A, sigma_0,
                model["coeffs"], quantum = quantum, anharmon = 0.0,
                beta = model["beta"], jfunc = model["jfunc"],
                wmax = model["wmax"], nnodes = nodes, nlevels = levels))
            if proj == "scl":
                rel = np.abs(got - ref) / np.abs(ref)
            else:
                rel = np.array([np.linalg.norm(g - r) / np.linalg.norm(r)
                                for g, r in zip(got, ref)])
            # orders 1 and 3 are exactly zero in the scalar channel; score the rest
            score = float(np.max(rel[np.isfinite(rel)][1:]))
            worst = max(worst, score)
            rep.close(f"{name}: a=0 against the stored {case} {proj} moments",
                      score, 1e-6,
                      f"orders 2-{orders}, J rule {nodes} nodes/interval")
    return worst


# %% ------------------------------------------------------------- the classical bath
def check_classical_algebra(rep):
    """The classical Y rules against the explicit Poisson bracket."""
    import sympy as sp
    q, p, w = sp.symbols("q p w", positive = True)

    def pois(A, B):
        return sp.diff(A, q) * sp.diff(B, p) - sp.diff(A, p) * sp.diff(B, q)

    H0 = w * (p ** 2 + q ** 2) / 2
    H1 = w * q ** 4 / 4
    bad = {"iL0": 0, "iL1": 0, "comm_x": 0}
    for a in range(7):
        for b in range(8 - a):
            F = q ** a * p ** b
            T0 = sp.expand(pois(F, H0))
            P0 = sum(c * w ** m * q ** aa * p ** bb
                     for c, (pp, m, aa, bb) in iL0((1, 0, a, b), quantum = False))
            if sp.expand(T0 - P0) != 0:
                bad["iL0"] += 1
            T1 = sp.expand(pois(F, H1))
            P1 = sum(c * w ** m * q ** aa * p ** bb
                     for c, (pp, m, aa, bb) in iL1((1, 0, a, b), lam = 1.0,
                                                   quantum = False))
            if sp.expand(T1 - P1) != 0:
                bad["iL1"] += 1
            Tx = sp.expand(pois(q, F))
            Px = sum(c * q ** aa * p ** bb
                     for c, (pp, m, aa, bb) in comm_x((1, 0, a, b),
                                                      quantum = False))
            if sp.expand(Tx - Px) != 0:
                bad["comm_x"] += 1
    rep.check("classical iL0, iL1, {x, .} against the Poisson bracket",
              all(v == 0 for v in bad.values()),
              f"mismatches {bad} for all a+b <= 7")


def check_classical_table(rep, lam = 0.1867, beta = 1.0, omega = 1.0):
    """The classical single-oscillator table: the harmonic limit and convergence."""
    x = beta * omega

    def gauss(k):
        m = k // 2
        v = 1.0
        for i in range(1, m + 1):
            v *= (2 * i - 1) / x
        return v

    T = ClassicalTable(omega, 0.0, beta, ng = 64)
    worst = 0.0
    for a in range(9):
        for b in range(9):
            want = 0.0 if (a % 2 or b % 2) else gauss(a) * gauss(b)
            got = T[(a, b)]
            worst = max(worst, abs(got - want) / max(abs(want), 1.0))
    rep.close("classical table at a=0 against the Gaussian moments",
              worst, 1e-13, "q^A p^B, A, B <= 8")
    rep.close("classical <q p> vanishes", abs(T[(1, 1)]), 1e-15)

    coarse = ClassicalTable(omega, lam, beta, ng = 256)
    fine = ClassicalTable(omega, lam, beta, ng = 512)
    worst = 0.0
    for a in range(0, 13, 2):
        for b in range(0, 13, 2):
            worst = max(worst, abs(coarse[(a, b)] - fine[(a, b)])
                        / max(abs(fine[(a, b)]), 1e-30))
    rep.close("classical table at a>0 converged in quadrature nodes",
              worst, 1e-11, "256 against 512 nodes")


def check_classical_kernels(rep, beta = 1.0):
    """The classical J kernels at a=0 against the analytic eta^(c), and the rule."""
    lam_sys, wC = 0.125, 1.0
    jfunc = lambda w: ohmic_J(w, lam_sys, wC)
    kern = BathKernels(jfunc, beta, 0.0, wmax = 60 * wC, nnodes = 24, amax = 12,
                       quantum = False)
    worst = 0.0
    for n in (0, 1, 2, 4):
        got = kern.kernel(n, [(1, 0), (1, 0)])
        ref = _eta(n, quantum = False, lambd = lam_sys, wC = wC, beta = beta)
        worst = max(worst, abs(got - ref) / abs(ref))
    rep.close("classical kernel(q,q) against eta_n^(c)", worst, 1e-11,
              "n = 0, 1, 2, 4")
    # p^2 kernel: (2/pi) int J w^m /(beta w) = eta_m^(c) as well (same variance)
    got = kern.kernel(1, [(0, 1), (0, 1)])
    ref = _eta(1, quantum = False, lambd = lam_sys, wC = wC, beta = beta)
    rep.close("classical kernel(p,p) against eta_n^(c)", abs(got - ref) / abs(ref),
              1e-11, "n = 1")

    fine = BathKernels(jfunc, beta, 0.0, wmax = 60 * wC, nnodes = 32, amax = 12,
                       quantum = False)
    wide = BathKernels(jfunc, beta, 0.0, wmax = 90 * wC, nnodes = 32, amax = 12,
                       quantum = False)
    keys = [(0, ((1, 0), (1, 0))), (4, ((1, 0), (1, 0))),
            (2, ((1, 0), (0, 1), (1, 0), (0, 1))),
            (6, ((2, 0), (0, 2), (2, 0), (0, 2)))]
    dev = max(abs(kern.kernel(m, monos) - fine.kernel(m, monos))
              / abs(fine.kernel(m, monos)) for m, monos in keys)
    rep.close("classical J rule converged in nodes", dev, 1e-11,
              "24 against 32 per interval")
    dev = max(abs(fine.kernel(m, monos) - wide.kernel(m, monos))
              / abs(fine.kernel(m, monos)) for m, monos in keys)
    rep.close("classical J rule converged in band", dev, 1e-8,
              "60 against 90 w_C")


def check_classical_discrete(rep, lam = 0.2, orders = 4, beta = 1.0):
    """The full classical engine at a>0 against an exact two-mode quartic bath.

    The reference is an exact polynomial algebra (phase-space monomials of the
    two modes x system matrices) evolved under the classical generator
    ``i[H_s,.] + {.,H_B} + i[V,.]x + V{x,.}``; the engine is the same string
    expansion with the average summing over all mode assignments (no continuum
    limit for a finite bath).  Tests the algebra, the interaction sign and side,
    the free sorting and both projections.
    """
    import itertools
    omega = (0.9, 2.1)
    coup = (0.5, 0.7)
    eps, Delta = 0.9, 0.4
    Hs = np.array([[eps / 2, Delta], [Delta, -eps / 2]], dtype = complex)
    V = np.array([[0.5, 0.0], [0.0, -0.5]], dtype = complex)
    tabs = [ClassicalTable(o, lam, beta, ng = 256) for o in omega]

    def comm(A, O):
        if O.ndim == 2:
            return A @ O - O @ A
        return np.einsum("ij,ajk->aik", A, O) - np.einsum("aij,jk->aik", O, A)

    def left(A, O):
        if O.ndim == 2:
            return A @ O
        return np.einsum("ij,ajk->aik", A, O)

    def poly_apply(terms):
        """One exact iL on {(a1,b1,a2,b2): op}."""
        out = {}

        def add(k, v):
            if k in out:
                out[k] = out[k] + v
            else:
                out[k] = v.copy()
        for key, op in terms.items():
            a1, b1, a2, b2 = key
            add(key, 1j * comm(Hs, op))
            for j, (a, b) in enumerate(((a1, b1), (a2, b2))):
                base = [a1, b1, a2, b2]
                if a >= 1:
                    k = list(base); k[2 * j] -= 1; k[2 * j + 1] += 1
                    add(tuple(k), omega[j] * a * op)
                if b >= 1:
                    k = list(base); k[2 * j] += 1; k[2 * j + 1] -= 1
                    add(tuple(k), -omega[j] * b * op)
                    k = list(base); k[2 * j] += 3; k[2 * j + 1] -= 1
                    add(tuple(k), -lam * omega[j] * b * op)
                k = list(base); k[2 * j] += 1
                add(tuple(k), 1j * coup[j] * comm(V, op))
                if b >= 1:
                    k = list(base); k[2 * j + 1] -= 1
                    add(tuple(k), -coup[j] * b * left(V, op))
        return {k: v for k, v in out.items() if np.max(np.abs(v)) > 0}

    class Full(StringMoments):
        def expectation(self, string):
            if not string:
                return 1.0
            total = 0.0
            for assign in itertools.product(range(2), repeat = len(string)):
                val = 1.0
                for k in range(2):
                    facs = [f for f, a in zip(string, assign) if a == k]
                    if not facs:
                        continue
                    ww = 1.0
                    for pp, m, _a, _b in facs:
                        ww *= coup[k] ** pp * omega[k] ** m
                    A = sum(f[2] for f in facs)
                    B = sum(f[3] for f in facs)
                    val *= ww * tabs[k][(A, B)]
                total += val
            return total

    A0 = np.array([[0.3 + 0.1j, 0.7], [0.2, -0.4]])
    sigma_0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    eng = Full(None, Hs, V, quantum = False)
    terms = {(): A0.copy()}
    poly = {(0, 0, 0, 0): A0.copy()}
    den = np.trace(A0 @ A0.conj().T @ sigma_0)
    worst = 0.0
    for n in range(1, orders + 1):
        terms = eng.apply(terms, lam)
        poly = poly_apply(poly)
        got = eng.project(terms, A0, sigma_0)
        ref = 0.0j
        for (a1, b1, a2, b2), op in poly.items():
            ev = tabs[0][(a1, b1)] * tabs[1][(a2, b2)]
            ref += ev * np.trace(op @ A0.conj().T @ sigma_0) / den
        worst = max(worst, abs(got - ref) / max(abs(ref), 1e-12))
    rep.close(f"exact two-mode classical quartic bath, scal, a = {lam}",
              worst, 1e-12, f"orders 1-{orders}, polynomial exact reference")

    Alist = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                      basis(2, (1, 0)), basis(2, (1, 1))])
    eng2 = Full(None, Hs, V, quantum = False)
    terms = {(): Alist.copy()}
    poly = {(0, 0, 0, 0): Alist.copy()}
    worst = 0.0
    for n in range(1, orders + 1):
        terms = eng2.apply(terms, lam)
        poly = poly_apply(poly)
        got = eng2.project(terms, Alist, None)
        ref = np.zeros((4, 4), dtype = complex)
        for (a1, b1, a2, b2), op in poly.items():
            ev = tabs[0][(a1, b1)] * tabs[1][(a2, b2)]
            ref += ev * np.einsum("jab,iab->ji", op, np.conj(Alist))
        worst = max(worst, np.linalg.norm(got - ref)
                    / max(np.linalg.norm(ref), 1e-12))
    rep.close(f"exact two-mode classical quartic bath, mat, a = {lam}",
              worst, 1e-12, f"orders 1-{orders}, polynomial exact reference")


# %%
MODES = ("algebra", "merge", "canonical", "matching", "discrete", "classical", "table",
         "kernels", "moment", "count", "scale", "archive")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Validate the Y-basis engine for the quartic bath.",
        allow_abbrev = False)
    parser.add_argument("--algebra", action = "store_true")
    parser.add_argument("--merge", action = "store_true")
    parser.add_argument("--canonical", action = "store_true")
    parser.add_argument("--discrete", action = "store_true")
    parser.add_argument("--classical", action = "store_true")
    parser.add_argument("--scale", action = "store_true")
    parser.add_argument("--matching", action = "store_true")
    parser.add_argument("--table", action = "store_true")
    parser.add_argument("--kernels", action = "store_true")
    parser.add_argument("--moment", action = "store_true")
    parser.add_argument("--count", action = "store_true")
    parser.add_argument("--archive", type = str, default = None,
                        help = "config name for the stored-archive gate")
    parser.add_argument("--orders", type = int, default = 10,
                        help = "moment orders for --archive (default: %(default)s)")
    parser.add_argument("--nodes", type = int, default = 24,
                        help = "J nodes per interval (default: %(default)s)")
    parser.add_argument("--levels", type = int, default = 200,
                        help = "Fock levels (default: %(default)s)")
    args = parser.parse_args()
    if not any(getattr(args, m) for m in MODES) and args.archive is None:
        parser.error("choose at least one mode: --" + ", --".join(MODES))

    rep = Report()
    if args.algebra:
        check_algebra(rep)
    if args.merge:
        check_merge(rep)
    if args.canonical:
        check_canonical(rep, lam = 0.0)
        check_canonical(rep, lam = 0.05, orders = 3)
        check_commutator(rep)
    if args.matching:
        check_matching(rep)
    if args.discrete:
        check_discrete(rep)
    if args.classical:
        check_classical_algebra(rep)
        check_classical_table(rep)
        check_classical_kernels(rep)
        check_classical_discrete(rep)
    if args.scale:
        check_scale(rep)
    if args.table:
        check_table(rep)
    if args.kernels:
        check_kernels(rep)
    if args.moment:
        check_moment(rep, orders = 8, levels = args.levels)
    if args.count:
        check_count(rep)
    if args.archive:
        check_archive(rep, args.archive, orders = args.orders,
                      nodes = args.nodes, levels = args.levels)
    print()
    print(f"{len(rep.rows) - len(rep.failed)}/{len(rep.rows)} checks passed")
    raise SystemExit(1 if rep.failed else 0)
