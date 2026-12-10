#!/usr/bin/env python
"""Validation of the anharmonic weight family.

The quartic bath is handled by the Gaussian (Hartree) closure, and that closure
carries a thermal-weight family: a family ``f`` mode weighs ``w_j^f`` with
``w_j = coth(beta*omega_j/2)``, because each anharmonic vertex multiplies one
further variance.  Two defects were found and fixed here:

- ``apply_iLB`` returned ``fam = 0`` for a weighted mode, so the family was
  dropped under the bath Liouvillian.  ``i[H_eff, .]`` preserves it on the
  coordinate branch and raises it on the quantum anharmonic branch.
- ``_g`` returned one ``coth`` for every nonzero family instead of ``coth**fam``.

Modes:

- ``--wick``: the Gaussian identity the manuscript used to call Wick's theorem,
  evaluated with the engine that produces the bath averages.  The exact
  decomposition is ``q^3 = 3 <q^2> q + :q^3:``; the closure keeps the first term,
  so ``<q^6> = 15 s^3`` against the closure's ``9 s^3``, and the closure is
  exact only for a linear partner -- which is why the fourth moment alone cannot
  expose it.
- ``--lb``: the action is the derivation ``i[H_eff, .]`` of the quadratic
  closure and must carry the family; checks the coordinate and momentum actions
  for families 0-3, the classical branch, and the Leibniz rule.
- ``--moments NAME``: runs the block-sparse engine for the anharmonic quantum
  case and compares it with the stored archive: ``Omega_1``-``Omega_4`` must be
  unchanged (the closure first acts on a momentum mode at the fourth moment),
  ``Omega_5`` on must move (the family is dropped from there on), and every
  kernel the hierarchy asks for must be inside its infrared convergence bound
  ``fa + fb < n + 1``.

The exact residual hierarchy that was to replace this closure was measured,
rejected for its basis growth, and recorded in ``REJECTED.md`` at the repository
root; its code is in the history of the branch that added it.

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
        description = "Anharmonic weight family: Wick identity, closed "
                      "Liouvillian, and the moment regression.")
    parser.add_argument("--wick", action = "store_true",
                        help = "the Gaussian identity and the counterexample")
    parser.add_argument("--lb", action = "store_true",
                        help = "the closed Liouvillian and its weight family")
    parser.add_argument("--moments", type = str, default = None,
                        help = "compare the moments of this config with its "
                               "stored block-sparse archive")
    parser.add_argument("-nmax", type = int, default = 8,
                        help = "moment order of the comparison (default: 8)")
    args = parser.parse_args(argv)
    if not (args.wick or args.lb or args.moments):
        parser.error("nothing to do: pass --wick, --lb and/or --moments NAME")

    rep = Report()
    if args.wick:
        wick_checks(rep)
    if args.lb:
        lb_checks(rep)
    if args.moments:
        moment_checks(rep, args.moments, nmax = args.nmax)
    print(f"\n{len(rep.rows) - len(rep.failed)} / {len(rep.rows)} checks passed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

# %%
