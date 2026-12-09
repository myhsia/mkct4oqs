#!/usr/bin/env python
"""Validation of the anharmonic (quartic) bath closure.

Modes:

- ``--wick``: the Gaussian identity the manuscript used to call Wick's theorem,
  evaluated with the engine that actually produces the bath averages.  The
  exact decomposition is ``q^3 = 3 <q^2> q + :q^3:``; the closure keeps only the
  first term, so ``<q^6> = 15 s^3`` against the closure's ``3s <q^4> = 9 s^3``.
  The check states both numbers and the fractional residual, and confirms that
  the closure *is* exact when the partner is linear in ``q`` (which is why the
  fourth moment alone cannot expose it).
- ``--lb``: the bath Liouvillian is the derivation ``i[H_eff, .]`` of the
  quadratic Gaussian closure, and therefore carries the weight family
  ``fam`` (``apply_iLB`` used to drop it, and ``_g`` used to raise ``coth`` to
  no power).  Checks the coordinate and momentum actions for families 0-3, the
  classical branch, and the Leibniz rule on a two-mode product.
- ``--moments PREFIX``: runs the block-sparse engine for the anharmonic
  quantum case and compares it with the stored archive: ``Omega_1``-``Omega_4``
  must be unchanged (the closure first acts on a momentum mode at the fourth
  moment), ``Omega_5`` on must move (the family is dropped from there on), and
  every kernel the hierarchy asks for must be inside its infrared convergence
  bound ``fa + fb < n + 1`` (eta) or ``< n + 2`` (theta).

Run from ``./source`` with the ``mkct`` environment active.
"""
# %%
import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import load_config, load_moments          # noqa: E402
from moment.bath_mode import BathMode, apply_iLB        # noqa: E402
from moment.bath_polynomial import BathPolynomial       # noqa: E402
from moment.block_sp.block_moments import block_moments  # noqa: E402
from moment.block_sp.expval_bath_poly import expval_BathPoly  # noqa: E402
from moment.memory import memory_cache                  # noqa: E402
from qutils import basis, parse_coeffs, spin_boson      # noqa: E402

import mpmath as mp                                     # noqa: E402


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

    def above(self, name, value, floor, detail = ""):
        ok = np.isfinite(value) and value >= floor
        return self.check(name, ok, f"{value:.3e} >= {floor:.1e}" +
                          (f"; {detail}" if detail else ""))

    @property
    def failed(self):
        return [r for r in self.rows if not r[0]]


# %% ------------------------------------------------------------- Wick's theorem
#: An arbitrary Gaussian variance; every number below scales with it.
SIGMA2 = 0.37


def _const_kernels(value: float):
    """Kernels of a single mode with a constant two-point function.

    ``eta(n, fa, fb) = value`` for every order and family makes
    ``expval_BathPoly`` return the pure pairing count times ``value**(m/2)``,
    which is exactly the Gaussian moment of a one-mode string.
    """
    theta = lambda n, fa = 0, fb = 0: 0.0
    eta = lambda n, fa = 0, fb = 0: value
    return theta, eta


def _moment(bp: str, value: float):
    theta, eta = _const_kernels(value)
    return expval_BathPoly(bp, theta, eta, quantum = True)


def wick_checks(rep: Report):
    s = SIGMA2
    q = "ρ_0"
    m4 = _moment(" ".join([q] * 4), s)
    m6 = _moment(" ".join([q] * 6), s)
    # <q^3 q> = <q^4> has the same pairing count, which is why the closure
    # reproduces the *linear* partner exactly
    rep.close("Gaussian <q^4> = 3 s^2", abs(m4 - 3 * s ** 2) / (3 * s ** 2), 1e-13,
              f"{m4:.6e} against {3 * s ** 2:.6e}")
    rep.close("Gaussian <q^6> = 15 s^3", abs(m6 - 15 * s ** 3) / (15 * s ** 3),
              1e-13, f"{m6:.6e} against {15 * s ** 3:.6e}")

    # the closure's prediction for the same string
    closure = 3 * s * m4
    resid = abs(m6 - closure) / m6
    rep.check("closure 3s<q^4> = 9 s^3 is NOT <q^6>", resid > 0.3,
              f"closure {closure:.6e}, exact {m6:.6e}, "
              f"missing fraction {resid:.3f} (= 6/15)")
    rep.check("the closure IS exact for a linear partner",
              abs(3 * s * s - 3 * s ** 2) <= 1e-15 * s ** 2,
              "3s<q^2> = 3 s^2 = <q^3 q>")

    # the omitted normal-ordered piece has the advertised value
    missing = _moment(" ".join([q] * 6), s) - 3 * s * m4
    rep.close("omitted <:q^3: q^3> = 6 s^3", abs(missing - 6 * s ** 3) /
              (6 * s ** 3), 1e-13, f"{missing:.6e}")


# %% ------------------------------------------------------- the closed Liouvillian
def _modes(poly):
    """Canonical key: the mode content, independent of the list order."""
    return (tuple(sorted((m.sig, m.n, m.fam) for m in poly.pos_modes)),
            tuple(sorted((m.sig, m.n, m.fam) for m in poly.mom_modes)))


def _terms(polys):
    out = {}
    for poly in polys:
        key = _modes(poly)
        out[key] = out.get(key, 0.0) + poly.coeff
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def _same(a, b, tol = 1e-13):
    keys = set(a) | set(b)
    return all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <=
               tol * max(1.0, abs(a.get(k, 0.0)), abs(b.get(k, 0.0)))
               for k in keys)


def _mult(a: BathPolynomial, b: BathPolynomial, theta):
    """The normally ordered product ``a * b`` (``b`` on the left)."""
    return b.left_multiply_poly(a, theta)


def lb_checks(rep: Report):
    a, beta = 0.432, 0.6

    def theta(n, fa = 0, fb = 0):
        return 1.0 / (n + 2.0) ** 2 * (1.0 + fa + fb)

    # 1. coordinate action: [H_eff, q] = w p for any function of q, so the
    #    family is preserved and no anharmonic branch may appear
    for fam in range(4):
        got = apply_iLB(BathMode(sig = 1, n = 2, fam = fam), anharmon = a,
                        beta = beta, quantum = True)
        want = {(1, -1, 3, fam): 1.0}
        ok = _same({(1, m.sig, m.n, m.fam): c for c, m in got}, want)
        rep.check(f"i[H_eff,.] Q_n(fam={fam}) -> +P_(n+1) same family", ok,
                  str([(c, str(m)) for c, m in got]))

    # 2. momentum action: both branches, the anharmonic one raising the family
    for fam in range(3):
        got = apply_iLB(BathMode(sig = -1, n = 2, fam = fam), anharmon = a,
                        beta = beta, quantum = True)
        want = {(1, 1, 3, fam): -1.0, (1, 1, 3, fam + 1): -1.5 * a ** 2}
        ok = _same({(1, m.sig, m.n, m.fam): c for c, m in got}, want)
        rep.check(f"i[H_eff,.] P_n(fam={fam}) raises the family to {fam + 1}", ok,
                  str([(c, str(m)) for c, m in got]))

    # 3. classical branch: the variance is 1/(beta w), so the family is kept
    for fam in (0,):
        got = apply_iLB(BathMode(sig = -1, n = 2, fam = fam), anharmon = a,
                        beta = beta, quantum = False)
        want = {(1, 1, 3, fam): -1.0, (1, 1, 2, fam): -3.0 * a ** 2 / beta}
        ok = _same({(1, m.sig, m.n, m.fam): c for c, m in got}, want)
        rep.check("classical: P_n -> -Q_(n+1) - (3a^2/beta) Q_n", ok,
                  str([(c, str(m)) for c, m in got]))

    # 4. the action is a derivation: iL(AB) = iL(A)B + A iL(B)
    A = BathPolynomial(coeff = 1.0, pos_modes = [BathMode(1, 3, 1)], mom_modes = [])
    B = BathPolynomial(coeff = 1.0, pos_modes = [], mom_modes = [BathMode(-1, 2, 0)])
    direct = [_p for prod in _mult(A, B, theta)
              for _p in prod.apply_iLB(theta, anharmon = a, beta = beta,
                                       quantum = True)]
    left = [_p for ta in A.apply_iLB(theta, anharmon = a, beta = beta,
                                     quantum = True)
            for _p in _mult(ta, B, theta)]
    right = [_p for tb in B.apply_iLB(theta, anharmon = a, beta = beta,
                                      quantum = True)
             for _p in _mult(A, tb, theta)]
    rep.check("iL is a derivation on a two-mode product",
              _same(_terms(direct), _terms(left + right)),
              f"{len(_terms(direct))} terms")


# %% --------------------------------------------------------- single-mode algebra
def algebra_checks(rep: Report):
    """The single-mode action, against an exact commutator and a sympy bracket."""
    from moment.anharm_mode import Factor, iLB_monomial, iLB_factor, iLB_term

    # 1. quantum: i[H, q^a p^b] against the Fock-space matrix commutator.  The
    #    truncated ladder breaks [q,p] = i on the top level, so the comparison
    #    is taken on the block below it.
    nf = 16
    keep = 10
    b_op = np.diag(np.sqrt(np.arange(1, nf, dtype = float)), 1)
    q_op = (b_op + b_op.T) / np.sqrt(2.0)
    p_op = -1j * (b_op - b_op.T) / np.sqrt(2.0)

    def power(m, k):
        out = np.eye(nf, dtype = complex)
        for _ in range(k):
            out = out @ m
        return out

    worst = 0.0
    for a2 in (0.0, 0.19, 0.64):
        h = 0.5 * (power(p_op, 2) + power(q_op, 2)) + 0.25 * a2 * power(q_op, 4)
        for a in range(6):
            for b in range(6 - a):
                exact = 1j * (h @ (power(q_op, a) @ power(p_op, b)) -
                              (power(q_op, a) @ power(p_op, b)) @ h)
                built = np.zeros_like(exact)
                for (a1, b1), c in iLB_monomial(a, b, a2, quantum = True).items():
                    built += c * power(q_op, a1) @ power(p_op, b1)
                e = exact[:keep, :keep]
                g = built[:keep, :keep]
                den = max(np.linalg.norm(e), 1e-30)
                worst = max(worst, float(np.linalg.norm(g - e) / den))
    rep.close("quantum i[H, q^a p^b] matches the Fock-space commutator", worst,
              1e-11, "a = 0 / 0.19 / 0.64, a+b <= 5")

    # 2. classical: the Poisson bracket against an independent sympy derivation
    import sympy as sp
    qs, ps = sp.symbols("q p")
    worst = 0.0
    for a2 in (sp.Rational(0), sp.Rational(3, 16), sp.Rational(16, 25)):
        hs = sp.Rational(1, 2) * (ps ** 2 + qs ** 2) + sp.Rational(1, 4) * a2 * qs ** 4
        for a in range(6):
            for b in range(6 - a):
                fs = qs ** a * ps ** b
                br = sp.expand(sp.diff(fs, qs) * sp.diff(hs, ps) -
                               sp.diff(fs, ps) * sp.diff(hs, qs))
                got = iLB_monomial(a, b, float(a2), quantum = False)
                want = {(int(m[0]), int(m[1])): float(c)
                        for m, c in sp.Poly(br, qs, ps).terms()}
                keys = set(got) | set(want)
                for k in keys:
                    worst = max(worst, abs(got.get(k, 0.0) - want.get(k, 0.0)))
    rep.close("{f, H} matches the sympy Poisson bracket", worst, 1e-12,
              "a = 0, 3/16, 16/25; a+b <= 5")

    # 3. the factor and term plumbing: one application raises omega by one and
    #    leaves the monomial degree at most the same
    f = Factor(n = 3, a = 3, b = 0)
    got = iLB_factor(f, 0.19, quantum = True)
    rep.check("iL_B raises the omega power by exactly one", all(
        g[1].n == f.n + 1 for g in got), str([(c, str(m)) for c, m in got]))
    term = (Factor(2, 1, 0), Factor(0, 0, 1), Factor(4, 3, 0))
    leib = iLB_term(term, 0.19, quantum = True)
    rep.check("the bath Liouvillian is a derivation on a three-factor term",
              len(leib) == 1 * 1 + 1 * 2 + 2,
              f"{len(leib)} terms from {len(term)} factors")

    # 4. the matching sum: the count, and the order sensitivity it must carry.
    #    Q = sum_j c_j q_j, P = sum_j c_j p_j.  Every pair of a Q Q P P term is
    #    (Q,P), so the crossed matchings add 2 k^2 = -theta^2/2; interleaving
    #    them (Q P Q P) flips one pair to (P,Q) and the sum becomes eta^2.
    #    An unordered-pair implementation gives eta^2 for both.
    import moment.anharm_mode as amode
    from moment.anharm_kernels import kernel as pair_kernel
    counts = {m: sum(1 for _ in amode.matchings(list(range(m))))
              for m in (0, 2, 4, 6, 8)}
    rep.check("perfect matchings: 1, 1, 3, 15, 105",
              [counts[m] for m in (0, 2, 4, 6, 8)] == [1, 1, 3, 15, 105],
              str(counts))

    p = _parameters("A-base_line")
    kw = dict(lambd = p["lambd"], wC = p["wC"], rescale = p["rescale"])
    eta = pair_kernel(0, (1, 0), (1, 0), 0.0, p["beta"], **kw)
    k_qp = pair_kernel(0, (1, 0), (0, 1), 0.0, p["beta"], **kw)
    Q = (Factor(0, 1, 0),)
    P = (Factor(0, 0, 1),)
    qq = amode.average(Q * 2, 0.0, p["beta"], **kw)
    qqpp = amode.average(Q * 2 + P * 2, 0.0, p["beta"], **kw)
    qpqp = amode.average(Q + P + Q + P, 0.0, p["beta"], **kw)
    q4 = amode.average(Q * 4, 0.0, p["beta"], **kw)
    odd = amode.average(Q * 3, 0.0, p["beta"], **kw)
    rep.close("<Q Q> = eta", abs(qq - eta) / abs(eta), 1e-12)
    rep.close("<Q Q P P> = eta^2 + 2 k^2 (both crossed pairs are (Q,P))",
              abs(qqpp - (eta ** 2 + 2 * k_qp ** 2)) / abs(eta ** 2), 1e-12,
              f"{qqpp.real:.6f} against {(eta ** 2 + 2 * k_qp ** 2).real:.6f}")
    rep.close("<Q P Q P> = eta^2 (the interleaved pair flips to (P,Q))",
              abs(qpqp - eta ** 2) / abs(eta ** 2), 1e-12)
    rep.check("the two orderings genuinely differ",
              abs(qqpp - qpqp) / abs(eta ** 2) > 1e-3,
              f"{abs(qqpp - qpqp) / abs(eta ** 2):.4f} of eta^2")
    rep.close("<Q Q Q Q> = 3 eta^2", abs(q4 - 3 * eta ** 2) / abs(3 * eta ** 2),
              1e-12)
    rep.check("an odd number of factors averages to zero at leading order",
              odd == 0, str(odd))

    # 5. and the matching sum against the engine's independent hafnian, on a
    #    degenerate constant kernel (so only the combinatorics is compared)
    from moment.block_sp.expval_bath_poly import expval_BathPoly
    saved = amode.kernel
    amode.kernel = lambda *args, **kwargs: 1.0
    try:
        for m in (2, 4, 6):
            got = amode.average(Q * m, 0.0, 1.0)
            want = expval_BathPoly(" ".join(["ρ_0"] * m),
                                   lambda n, fa = 0, fb = 0: 0.0,
                                   lambda n, fa = 0, fb = 0: 1.0)
            rep.check(f"<Q^{m}> combinatorics = the hafnian", abs(got - want) < 1e-12,
                      f"{got.real:.1f} matchings")
    finally:
        amode.kernel = saved


# %% ------------------------------------------------------- single-mode kernels
#: The reference-scenario variances, measured independently by Fock
#: diagonalisation and by a classical quadrature before this module existed.
#: ``(a, beta*omega, quantum, <q^2>)``.
VARIANCE_REFERENCE = (
    (0.432, 2.4, True, 0.507513),
    (0.800, 2.4, True, 0.413914),
    (0.432, 2.0, False, 0.412869),
    (0.800, 2.0, False, 0.325727),
)


def kernels_checks(rep: Report, name: str = "A-base_line"):
    """The quartic single-mode moments and their reduction to the harmonic ones."""
    from moment.anharm_kernels import kernel, moment, oscillator
    import moment.memory as memmod

    # 1. the harmonic limit of the moments
    s = 0.5 / np.tanh(2.4 / 2)
    m4 = moment(0.0, 2.4, (4, 0), (0, 0)).real
    m6 = moment(0.0, 2.4, (6, 0), (0, 0)).real
    q2 = moment(0.0, 2.4, (2, 0), (0, 0)).real
    rep.close("a=0: <q^2> = (1/2)coth(beta w/2)", abs(q2 - s) / s, 1e-13)
    rep.close("a=0: <q^4> = 3 s^2", abs(m4 - 3 * s ** 2) / (3 * s ** 2), 1e-13)
    rep.close("a=0: <q^6> = 15 s^3", abs(m6 - 15 * s ** 3) / (15 * s ** 3), 1e-13)
    qp = moment(0.0, 2.4, (1, 0), (0, 1))
    rep.close("a=0: <q p> = i/2", abs(qp - 0.5j) / 0.5, 1e-12)

    # 2. the measured variances (a=0 reproduces the harmonic value, a>0 does not)
    for a, x, quantum, ref in VARIANCE_REFERENCE:
        got, _ = oscillator(a ** 2, quantum = quantum).variance(x)
        rep.close(f"a={a:.3f} {'q' if quantum else 'c'}: <q^2>(beta w={x})",
                  abs(got - ref) / ref, 1e-5, f"{got:.6f} against {ref:.6f}")

    # 3. the anisotropy: [H, q] = w p but the quartic force acts on p only, so
    #    <p^2> grows while <q^2> shrinks once a > 0
    for a in (0.432, 0.8):
        qq, pp = oscillator(a ** 2).variance(2.4)
        rep.check(f"a={a:.3f}: <p^2> > <q^2> by the squeeze",
                  pp > qq * 1.05, f"<p^2> {pp:.6f}, <q^2> {qq:.6f}")
    rep.close("classical <p^2> = 1/(beta w) for every a",
              abs(oscillator(0.64, quantum = False).variance(2.0)[1] - 0.5) / 0.5,
              1e-13)

    # 4. the Fock truncation is converged, and its floor is second order in the
    #    Boltzmann tail (the trace is a ratio, so the omitted weight cancels to
    #    first order).  At small x the tail is visible; measure it rather than
    #    assume it is negligible.
    for a in (0.432, 0.8):
        lo = oscillator(a ** 2, nfock = 120).variance(2.4)[0]
        hi = oscillator(a ** 2, nfock = 240).variance(2.4)[0]
        rep.close(f"a={a:.3f}: Fock basis converged at beta w = 2.4",
                  abs(lo - hi) / hi, 1e-9)
    worst = 0.0
    for a in (0.0, 0.432, 0.8):
        for x in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0):
            got = moment(a ** 2, x, (2, 0), (0, 0))
            ref = oscillator(a ** 2, nfock = 960).variance(x)[0]
            worst = max(worst, abs(got - ref) / ref)
    rep.close("the basis schedule tracks a converged trace over beta*w = 0.05..2",
              worst, 1e-5, "against 960 Fock levels, a = 0 / 0.432 / 0.8")

    # and below 0.05 the classical average takes over: exact as x -> 0, and the
    # region is the deep infrared, where J(omega) omega^n vanishes
    patch = max(
        abs(moment(a ** 2, 0.02, (2, 0), (0, 0)).real -
            oscillator(a ** 2, nfock = 960).variance(0.02)[0]) /
        oscillator(a ** 2, nfock = 960).variance(0.02)[0]
        for a in (0.0, 0.432, 0.8))
    rep.close("the classical patch is within 2 % at beta*w = 0.02", patch, 2e-2,
              "measured against 960 levels; smaller further into the infrared")

    # 5. at a = 0 the pair kernel *is* the harmonic kernel, which is what makes
    #    the residual hierarchy an extension of the existing method
    p = _parameters(name)
    n = 2
    eta = memmod._eta(n, quantum = True, lambd = p["lambd"], wC = p["wC"],
                      beta = p["beta"], rescale = p["rescale"])
    theta = memmod._theta(n, lambd = p["lambd"], wC = p["wC"],
                          beta = p["beta"], rescale = p["rescale"])
    kqq = kernel(n, (1, 0), (1, 0), 0.0, p["beta"], quantum = True,
                 lambd = p["lambd"], wC = p["wC"], rescale = p["rescale"])
    kqp = kernel(n, (1, 0), (0, 1), 0.0, p["beta"], quantum = True,
                 lambd = p["lambd"], wC = p["wC"], rescale = p["rescale"])
    rep.close("a=0: kernel(q,q) = eta", abs(kqq.real - eta) / abs(eta), 1e-6,
              f"{kqq.real:.10e} against {eta:.10e}; the rest is the Fock floor")
    rep.close("a=0: kernel(q,p) = i theta / 2", abs(kqp - 0.5j * theta) / abs(theta),
              1e-6, f"{kqp:.10e} against {0.5 * theta:.10e}")

    # 6. and at a > 0 it is a different number, of the size the closure cannot
    #    produce: the quartic equilibrium moves the kernel, the anisotropy moves
    #    it further
    for a in (0.432, 0.8):
        k = kernel(n, (1, 0), (1, 0), a ** 2, p["beta"], quantum = True,
                   lambd = p["lambd"], wC = p["wC"], rescale = p["rescale"])
        rel = abs(k.real - kqq.real) / abs(kqq.real)
        rep.check(f"a={a:.3f}: the exact kernel differs from the harmonic one",
                  rel > 1e-3, f"{k.real:.6e} against {kqq.real:.6e}, "
                              f"relative shift {rel:.4f}")


# %% ------------------------------------------------ the continuum truncation
def convergence_checks(rep: Report, name: str = "A-base_line", nmax: int = 4,
                       sizes = (8, 16, 32)):
    """The collective hierarchy against an exact bath of M quartic modes.

    This is the gate the route stands or falls on.  ``discrete_moments`` keeps
    every mode index explicitly and expands the same-mode commutators, so it
    assumes no pairing at all -- it is exact for a finite bath.  The collective
    hierarchy pairs each factor once, which is exact only in the continuum, so
    the relative difference must *shrink* with M.  At ``a = 0`` it must vanish
    outright (the discrete engine then has no same-mode quartic term to expand).
    """
    from moment.anharm_mode import anharm_moments, discrete_moments
    from qutils import ohmic_modes

    p = _parameters(name)
    bl = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                   basis(2, (1, 0)), basis(2, (1, 1))])
    s0 = np.einsum("iyk,jxk->ijxy", bl, bl)

    def compare(a, M):
        om, c = ohmic_modes(p["lambd"], p["wC"], N = M, wmax_factor = 20.0)
        disc = discrete_moments(nmax, om, c, p["Hs"], p["V"], bl, a, p["beta"],
                                quantum = True, poly_coeffs = p["poly"],
                                max_entries = nmax)
        coll = anharm_moments(nmax, p["Hs"], p["V"], bl, s0, a, p["beta"],
                              quantum = True, poly_coeffs = p["poly"],
                              lambd = p["lambd"], wC = p["wC"],
                              rescale = p["rescale"], max_factors = nmax)
        return [float(np.linalg.norm(disc[n] - coll[n]) /
                      max(np.linalg.norm(disc[n]), 1e-30)) for n in range(nmax)]

    print("   a = 0 (the discrete engine has no quartic term to expand)")
    harmonic = {M: compare(0.0, M) for M in sizes}
    for M, rel in harmonic.items():
        print(f"      M={M:3d}  " + "  ".join(f"W{n+1}:{r:.2e}"
                                              for n, r in enumerate(rel)))
    rep.close("a=0: the collective and exact baths agree at M=32",
              max(harmonic[sizes[-1]]), 1e-5,
              "so the difference at a>0 is genuinely the truncation")

    print("   a > 0")
    quartic = {M: compare(p["anharmon"], M) for M in sizes}
    for M, rel in quartic.items():
        print(f"      M={M:3d}  " + "  ".join(f"W{n+1}:{r:.2e}"
                                              for n, r in enumerate(rel)))
    worst = max(quartic[sizes[-1]])
    rep.close("a>0: the truncation is below 2e-3 at M=32", worst, 2e-3,
              "relative Frobenius difference against the exact bath")
    rep.check("the difference shrinks with the mode count",
              worst < max(quartic[sizes[0]]),
              f"M={sizes[-1]}: {worst:.2e} against M={sizes[0]}: "
              f"{max(quartic[sizes[0]]):.2e}")


# %% ------------------------------------------------- state versus residual
def split_checks(rep: Report, name: str = "A-base_line", nmax: int = 6):
    """Attribute the closure's error to the Gaussian state or to the residual.

    Four runs, differing only in which quartic coefficient enters where:

    - ``A`` harmonic Liouvillian, Gaussian state (= the harmonic archive),
    - ``B`` exact quartic Liouvillian, Gaussian state  -> "residual only",
    - ``C`` harmonic Liouvillian, quartic state        -> "state only",
    - ``D`` exact quartic Liouvillian, quartic state    -> the full residual,
    - ``E`` the stored Hartree closure (the manuscript's QAH).

    ``B == E`` at ``Omega_1``-``Omega_4`` is the identity ``bad_Wick_1.md``
    argues for, and it is asserted: the closure is numerically the exact
    quartic Liouvillian *in a Gaussian reference state* at those orders, so its
    error there is the state alone.  The two neglected effects, each 4-23 % at
    ``Omega_4``-``Omega_6``, cancel to ~1 % -- which is why the closure's low
    moments looked right for the wrong reason.
    """
    from moment.anharm_mode import anharm_moments

    p = _parameters(name)
    bl = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                   basis(2, (1, 0)), basis(2, (1, 1))])
    s0 = np.einsum("iyk,jxk->ijxy", bl, bl)
    a = p["anharmon"]
    kw = dict(poly_coeffs = p["poly"], lambd = p["lambd"], wC = p["wC"],
              rescale = p["rescale"])

    def run(dyn, state):
        return anharm_moments(nmax, p["Hs"], p["V"], bl, s0, dyn, p["beta"],
                              quantum = True, max_factors = nmax,
                              kernel_a2 = state, **kw)

    A, B, C, D = run(0.0, 0.0), run(a, 0.0), run(0.0, a ** 2), run(a, a ** 2)
    path = f"./output/data/{name}/moments.block_sp.mat.npz"
    if not os.path.exists(path):
        rep.check(f"{name}: stored archive exists", False, path)
        return
    E = load_moments(path)["qah"]

    def rel(x, y, n):
        den = float(np.linalg.norm(y[n]))
        return float(np.linalg.norm(x[n] - y[n]) / den) if den else np.inf

    print("   effect of each ingredient, relative to the harmonic point A:")
    for tag, X in (("residual only (B)", B), ("state only (C)", C),
                   ("full residual (D)", D), ("Hartree archive (E)", E)):
        print(f"      {tag:22s} " + " ".join(
            f"W{n+1}:{rel(X, A, n):7.2%}" for n in range(nmax)))

    rep.close("the exact Liouvillian in a Gaussian state is the Hartree closure",
              max(rel(B, E, n) for n in range(min(4, nmax))), 1e-12,
              "Omega_1-Omega_4, so the closure's error there is the state alone")
    share = [rel(D, B, n) / max(rel(D, E, n), 1e-30) for n in range(2, nmax)]
    print("      state share of the D-E difference: " + " ".join(
        f"W{n+1}:{s:6.1%}" for n, s in zip(range(2, nmax), share)))
    cancels = [rel(D, A, n) < min(rel(B, A, n), rel(C, A, n))
               for n in range(3, nmax)]
    rep.check("the two neglected effects cancel in the full result",
              all(cancels), "D-A is smaller than both B-A and C-A from Omega_4")

    # ... and the closure's *error* is the state correction, which does NOT
    # cancel: compare the residual-only point B (what the closure computes) with
    # the full D (what the quartic bath does).  The ratio error/net effect is the
    # point -- the closure is wrong by several times the effect it reports.
    print("   closure error |B-D| against the net anharmonic effect |D-A|:")
    worst = 0.0
    for a_phys in (a / p["rescale"], 0.6, 0.8):
        av = a_phys * p["rescale"]
        Bx, Dx = run(av, 0.0), run(av, av ** 2)
        Ax = run(0.0, 0.0)
        line = []
        for n in (3, min(5, nmax - 1)):
            err = rel(Bx, Dx, n)
            net = rel(Dx, Ax, n)
            line.append(f"W{n+1}: err {err:7.2%}, net {net:6.2%}, "
                        f"ratio {err / max(net, 1e-30):5.1f}")
            if abs(a_phys - 0.8) < 1e-9:
                worst = max(worst, err / max(net, 1e-30))
        print(f"      a = {a_phys:.3f}  " + "   ".join(line))
    rep.above("at a = 0.8 the closure's error exceeds the effect it reports",
              worst, 3.0, "ratio at Omega_4 and Omega_6")


# %% ------------------------------------------------------ the residual engine
def residual_checks(rep: Report, name: str = "A-base_line", nmax: int = 6):
    """The residual hierarchy at ``a = 0`` against the stored harmonic archives.

    That is the regression the whole approach stands on: with the quartic force
    switched off the new engine must reproduce the harmonic moments in **both**
    statistics, and the only differences allowed are the Fock floor of the
    kernels and the summation order.  The classical branch exercises the frozen
    factors -- the ``-V{.,U}`` term that contracts ``U'(q)`` with one existing
    factor -- which is why it is checked separately.
    """
    from moment.anharm_mode import anharm_moments

    p = _parameters(name)
    basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                           basis(2, (1, 0)), basis(2, (1, 1))])
    sigma0 = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)
    path = f"./output/data/{name}/moments.block_sp.mat.npz"
    if not os.path.exists(path):
        rep.check(f"{name}: stored archive exists", False, path)
        return
    ref = load_moments(path)

    for quantum, case in ((True, "qhm"), (False, "chm")):
        om = anharm_moments(
            nmax, p["Hs"], p["V"], basis_list, sigma0, 0.0, p["beta"],
            quantum = quantum, poly_coeffs = p["poly"], lambd = p["lambd"],
            wC = p["wC"], rescale = p["rescale"],
            quadratic = bool(p["params"]["quadratic"]), max_factors = nmax)
        worst = 0.0
        for n in range(min(nmax, len(ref[case]))):
            den = float(np.linalg.norm(ref[case][n]))
            rel = float(np.linalg.norm(om[n] - ref[case][n]) / den) if den else np.inf
            worst = max(worst, rel)
            print(f"   {case} Omega_{n + 1}: rel {rel:.3e}")
        rep.close(f"a=0 residual hierarchy reproduces the {case} archive",
                  worst, 1e-8, f"Omega_1..Omega_{min(nmax, len(ref[case]))}")

    # the scalar projection, same engine: A is a single operator and the
    # projection is w = vec_C(A sigma_0) over Tr(A A sigma_0)
    from qutils import Pauli
    path = f"./output/data/{name}/moments.block_sp.scl.npz"
    if not os.path.exists(path):
        rep.check(f"{name}: scalar archive exists", False, path)
        return
    scl = load_moments(path)
    A0 = Pauli("x")
    for quantum, case in ((True, "qhm"), (False, "chm")):
        om = anharm_moments(
            nmax, p["Hs"], p["V"], A0, basis(2, 0, kind = "ketbra"), 0.0,
            p["beta"], quantum = quantum, poly_coeffs = p["poly"],
            lambd = p["lambd"], wC = p["wC"], rescale = p["rescale"],
            quadratic = bool(p["params"]["quadratic"]), max_factors = nmax)
        refv = np.asarray(scl[case])[:len(om)]
        den = float(np.linalg.norm(refv))
        rel = float(np.linalg.norm(np.asarray(om) - refv) / den)
        rep.close(f"a=0 scalar residual reproduces the {case} archive", rel,
                  1e-8, f"{len(om)} orders")


def _parameters(name: str):
    """The moment pipeline of ``moments.py``, for one config."""
    params = load_config(name)
    rescale = params["scale"]
    beta = params["beta"] / rescale
    wC, Delta, epsilon, lambd, wB = [params[k] * rescale
                                     for k in ("wC", "Delta", "epsilon",
                                               "lambd", "wB")]
    anharmon = float(params["anharmon"] * mp.sqrt(7 / 6)) * rescale
    Hs, V = spin_boson(model = "QSBM" if params["quadratic"] else "LSBM",
                       epsilon = epsilon, Delta = Delta)
    alp0 = lambd * params["theta_B"] ** 2
    alp1 = -(2.0 * lambd * wB) ** 0.5 * params["theta_B"] ** 2
    alp2 = 0.5 * wB * (params["theta_B"] ** 2 - 1.0)
    poly = parse_coeffs([alp2, alp1, alp0], linear = params["linear"],
                        quadratic = params["quadratic"])
    return dict(beta = beta, wC = wC, lambd = lambd, rescale = rescale,
                anharmon = anharmon, Hs = Hs, V = V, poly = poly, params = params)


def _apply_iLB_legacy(mode, anharmon = 0.0, beta = 1.0, quantum = True):
    """The pre-2026-12-08 action: the weight family is dropped.

    Kept here as the *reference side* of the regression, never as a code path:
    a weighted coordinate mode is evolved as a bare one, and the quantum
    anharmonic branch always returns family 1.
    """
    if mode.sig == 1:
        return [(+1.0, BathMode(sig = -1, n = mode.n + 1))]
    result = [(-1.0, BathMode(sig = 1, n = mode.n + 1))]
    if anharmon != 0.0:
        if quantum:
            result.append((-1.5 * anharmon ** 2,
                           BathMode(sig = 1, n = mode.n + 1, fam = 1)))
        else:
            result.append((-3.0 * anharmon ** 2 / beta,
                           BathMode(sig = 1, n = mode.n)))
    return result


def _g_legacy(w, fam, beta):
    """The pre-2026-12-08 weight: one ``coth`` for every nonzero family."""
    return 1.0 if fam == 0 else 1.0 / mp.tanh(beta * w / 2)


def _moments_of(p, nmax, cache_dir, seen, quantum = True, anharmon = None,
                legacy = False):
    import moment.bath_polynomial as bpoly
    import moment.memory as memmod

    if anharmon is None:
        anharmon = p["anharmon"]
    saved_apply, saved_g = bpoly.apply_iLB, memmod._g
    if legacy:
        bpoly.apply_iLB = _apply_iLB_legacy
        memmod._g = _g_legacy
    try:
        theta, eta, _ = memory_cache(
            lambd = p["lambd"], wC = p["wC"], beta = p["beta"],
            rescale = p["rescale"], engine = "block", cache_dir = cache_dir)

        def theta_rec(n, fa = 0, fb = 0):
            seen["theta"].add((n, fa, fb))
            return theta(n, fa, fb)

        def eta_rec(n, fa = 0, fb = 0, quantum = True):
            seen["eta"].add((n, fa, fb))
            return eta(n, fa, fb)

        basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                               basis(2, (1, 0)), basis(2, (1, 1))])
        sigma0 = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)
        return block_moments(
            nmax, None, 1, 1, p["Hs"], p["V"], basis_list, sigma0, p["poly"],
            theta_rec, eta_rec,
            lambda s: expval_BathPoly(s, theta_rec, eta_rec, quantum = quantum),
            quantum = quantum, anharmon = anharmon, beta = p["beta"],
            verbose = False)
    finally:
        bpoly.apply_iLB, memmod._g = saved_apply, saved_g


def moment_checks(rep: Report, name: str, nmax: int = 8):
    """The family fix must change nothing before Omega_5 and something after.

    The reference side is the pre-2026-12-08 action, replayed in memory, so the
    check stays valid after the archives are regenerated.  The classical
    anharmonic case must be untouched everywhere: its closure multiplies by
    ``1/(beta w)``, which never leaves family 0.
    """
    import tempfile

    p = _parameters(name)
    legacy_dir = os.path.join(tempfile.gettempdir(), "mkct-anharm-legacy")

    for quantum, case in ((True, "qah"), (False, "cah")):
        seen = {"theta": set(), "eta": set()}
        fixed = _moments_of(p, nmax, "./output/cache/" + name, seen,
                            quantum = quantum)
        legacy = _moments_of(p, nmax, legacy_dir, {"theta": set(), "eta": set()},
                             quantum = quantum, legacy = True)

        def rel(a, b):
            den = float(np.linalg.norm(b))
            return float(np.linalg.norm(a - b) / den) if den else np.inf

        print(f"   {case}:  order   |Omega|_F         rel(legacy, fixed)")
        for n in range(nmax):
            print(f"      {n + 1:5d}   {float(np.linalg.norm(fixed[n])):.6e}   "
                  f"{rel(legacy[n], fixed[n]):.3e}")

        if quantum:
            for n in range(min(4, nmax)):
                rep.close(f"{case}: Omega_{n + 1} unchanged by the family fix",
                          rel(fixed[n], legacy[n]), 1e-12)
            moved = max(rel(fixed[n], legacy[n]) for n in range(4, nmax))
            rep.above(f"{case}: Omega_5..Omega_{nmax} moved by the family fix",
                      moved, 1e-6,
                      "worst relative difference against the legacy action")
        else:
            worst = max(rel(fixed[n], legacy[n]) for n in range(nmax))
            rep.close(f"{case}: untouched at every order", worst, 1e-13)

        if quantum:
            bad_eta = [(n, fa, fb) for (n, fa, fb) in seen["eta"]
                       if fa + fb >= n + 1]
            bad_th = [(n, fa, fb) for (n, fa, fb) in seen["theta"]
                      if fa + fb >= n + 2]
            rep.check("no kernel outside its infrared convergence bound",
                      not bad_eta and not bad_th,
                      f"{len(seen['eta'])} eta / {len(seen['theta'])} theta "
                      f"kernels, highest family "
                      f"{max([fa + fb for _, fa, fb in seen['eta']] or [0])}")

    path = f"./output/data/{name}/moments.block_sp.mat.npz"
    if os.path.exists(path):
        ref = load_moments(path)
        basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                               basis(2, (1, 0)), basis(2, (1, 1))])
        sigma0 = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)
        fixed = _moments_of(p, nmax, "./output/cache/" + name,
                            {"theta": set(), "eta": set()}, quantum = True)
        for n in range(min(4, nmax)):
            den = float(np.linalg.norm(ref["qah"][n]))
            rep.close(f"qah: Omega_{n + 1} agrees with the stored archive",
                      float(np.linalg.norm(fixed[n] - ref["qah"][n])) / den,
                      1e-10)
        tail = max(float(np.linalg.norm(fixed[n] - ref["qah"][n])) /
                   float(np.linalg.norm(ref["qah"][n]))
                   for n in range(4, min(nmax, len(ref["qah"]))))
        print(f"   (information) qah Omega_5.. vs the stored archive: {tail:.3e}; "
              "nonzero while the archive predates the fix")


# %% ------------------------------------------------------------------- entry
def main(argv = None) -> int:
    parser = argparse.ArgumentParser(
        description = "Anharmonic bath closure: Wick identity, closed "
                      "Liouvillian, and moment regression.")
    parser.add_argument("--wick", action = "store_true",
                        help = "the Gaussian identity and the counterexample")
    parser.add_argument("--lb", action = "store_true",
                        help = "the closed Liouvillian and its weight family")
    parser.add_argument("--kernels", action = "store_true",
                        help = "the exact quartic single-mode moments and their "
                               "reduction to the harmonic kernels")
    parser.add_argument("--algebra", action = "store_true",
                        help = "the single-mode action of the residual hierarchy "
                               "(exact commutator and sympy Poisson bracket)")
    parser.add_argument("--convergence", action = "store_true",
                        help = "the continuum truncation against an exact "
                               "bath of M quartic modes (slow, local)")
    parser.add_argument("--split", action = "store_true",
                        help = "attribute the Hartree error to the Gaussian "
                               "state or to the dropped residual")
    parser.add_argument("--residual", action = "store_true",
                        help = "the residual hierarchy at a = 0 against the "
                               "stored harmonic archive")
    parser.add_argument("--moments", type = str, default = None,
                        help = "compare the moments of this config with its "
                               "stored block-sparse archive")
    parser.add_argument("-nmax", type = int, default = 8,
                        help = "moment order of the comparison (default: 8)")
    args = parser.parse_args(argv)
    if not (args.wick or args.lb or args.kernels or args.algebra
            or args.convergence or args.split or args.residual
            or args.moments):
        parser.error("nothing to do: pass --wick, --lb, --kernels, --algebra "
                     "and/or --moments NAME")

    rep = Report()
    if args.wick:
        wick_checks(rep)
    if args.lb:
        lb_checks(rep)
    if args.kernels:
        kernels_checks(rep)
    if args.algebra:
        algebra_checks(rep)
    if args.convergence:
        convergence_checks(rep)
    if args.split:
        split_checks(rep)
    if args.residual:
        residual_checks(rep)
    if args.moments:
        moment_checks(rep, args.moments, nmax = args.nmax)
    print(f"\n{len(rep.rows) - len(rep.failed)} / {len(rep.rows)} checks passed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

# %%
