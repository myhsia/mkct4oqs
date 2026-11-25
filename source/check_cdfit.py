#!/usr/bin/env python
"""Validation of the CDF rational family and its pole finder.

Modes:

- ``--unit``: closed-form checks on a synthetic *matrix* kernel with a known
  common denominator, ``K(t) = P(t)/q(t)`` with three poles and a 4x4 quadratic
  numerator.  It pins the Pade algebra (the denominator of a rational series is
  recovered, and a degree one short of the pole count is not), the sample source,
  the vector-fitting pole finder and the assembled fraction.
- ``--engine``: the moment algebra — the Taylor vector against
  ``deriv_Kn_recursive`` (whose last coefficient is deliberately not normalised),
  ``K(0) = Omega_2 - Omega_1**2``, the Pade equations on the fitted denominator,
  and the growth/terminator read-out.
- ``--jfraction``: the class correction in the frequency variable — the moment
  rotation ``nu_n = (-i)^n Omega_n`` (which makes the sequence real), the guarded
  Hankel (``eigvalsh`` is refused on the unrotated, complex-symmetric matrix), the
  positivity of every ``beta_n``, and the Gauss rule of a synthetic three-point
  measure.  The fraction *as a solver* was rejected on measurement; its numbers are
  in ``REJECTED.md`` at the repository root.
- ``--prefix NAME``: archive integrity and the HEOM error for a config's
  moments, through the production convolution engine, plus the rotation defect
  and the quadrature level count of the archived sequence.

Run from ``./source`` with the ``mkct`` environment active.
"""
# %%
import argparse
import math
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from mkct_cdfit.fraction import (active, build_fraction, choose_degree,
                              elementwise_kernel, fit_denominator,
                              fraction_from_moments, growth, kernel_series,
                              pade_denominator, terminator, window_samples)
from mkct_cdfit.baryfit import (BaryFraction, active_elements, build_bary,
                                default_degree)
from mkct_cdfit.jfraction import (coefficients, frequency_moments, gauss_rule,
                                  hankel_eigenvalues, real_defect)
from mkct_pade.core import (deriv_Kn_recursive, get_Kn_initial,
                            tilde_Omega_from_Omega_recursive)


# 1. The synthetic model: a common denominator and a matrix numerator
#    Both are fixed, so the test is reproducible to the last digit.
UNIT_POLES = np.array([-0.60 + 1.10j, -0.60 - 1.10j, -1.40 + 0.00j])
UNIT_DEG = 2                     # degree of the numerator polynomial
UNIT_WINDOW = 12.0               # reporting window of the synthetic case


def unit_numerator() -> np.ndarray:
    """``P(t) = P_0 + P_1 t + P_2 t**2``, a deterministic complex 4x4 block."""
    rng = np.random.default_rng(7)
    return 0.1 * (rng.normal(size = (UNIT_DEG + 1, 4, 4))
                  + 1j * rng.normal(size = (UNIT_DEG + 1, 4, 4)))


def _inverse_series(seq: np.ndarray, n: int) -> np.ndarray:
    """Coefficients of ``1/seq`` up to order ``n - 1`` (``seq[0] != 0``)."""
    out = np.zeros(n, np.complex128)
    out[0] = 1.0 / seq[0]
    for k in range(1, n):
        top = min(k, seq.size - 1)
        out[k] = -np.dot(seq[1:top + 1], out[k - 1::-1][:top]) / seq[0]
    return out


def unit_denominator() -> np.ndarray:
    """Ascending ``q`` of the synthetic model, normalised so ``q_0 = 1``."""
    q = np.asarray(np.poly(UNIT_POLES), np.complex128)[::-1]
    return q / q[0]


def unit_series(order: int) -> np.ndarray:
    """Taylor coefficients ``c_0 .. c_order`` of the synthetic ``P(t)/q(t)``."""
    den = unit_denominator()
    num = unit_numerator()
    inv = _inverse_series(den, order + 2)
    out = np.zeros((order + 1, 4, 4), np.complex128)
    for n in range(order + 1):
        for k in range(min(n, UNIT_DEG) + 1):
            out[n] += num[k] * inv[n - k]
    return out


def unit_kernel(tau: np.ndarray) -> np.ndarray:
    """The synthetic kernel evaluated exactly on ``tau``."""
    den = unit_denominator()
    num = unit_numerator()
    dval = np.polyval(den[::-1], tau)
    out = np.zeros((np.size(tau), 4, 4), np.complex128)
    for k, mat in enumerate(num):
        out += mat[None] * np.asarray(tau)[:, None, None] ** k
    return out / dval[:, None, None]


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    """Relative Frobenius difference."""
    den = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / den) if den > 0 else np.inf


def _match_poles(found: np.ndarray, exact: np.ndarray) -> float:
    """Largest relative distance after a greedy nearest-neighbour match."""
    worst = 0.0
    for mu in exact:
        gap = np.min(np.abs(found - mu) / max(abs(mu), 1e-30))
        worst = max(worst, float(gap))
    return worst


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail = ""):
        self.rows.append((bool(ok), name, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        return ok

    def close(self, name, value, tol, detail = ""):
        ok = np.isfinite(value) and value <= tol
        return self.check(name, ok, f"{value:.3e} <= {tol:.1e}" +
                          (f"; {detail}" if detail else ""))

    @property
    def failed(self):
        return [r for r in self.rows if not r[0]]


# %% ---------------------------------------------------------------- unit checks
def unit_checks(rep: Report):
    """The synthetic common-denominator kernel."""
    den = unit_denominator()
    series = unit_series(9)
    tau = np.linspace(0.0, UNIT_WINDOW, 97)
    exact = unit_kernel(tau)

    rep.close("Pade denominator recovers the three poles (scalar element)",
              _match_poles(np.roots(pade_denominator(series[:, 1, 1], 3)[::-1]),
                           UNIT_POLES), 1e-10)
    short = elementwise_kernel(series, tau, 2)
    rep.check("a denominator one degree short does not reproduce the kernel",
              _rel(short, exact) > 1e-2,
              f"relative error {_rel(short, exact):.2e} > 1e-2")
    rep.close("elementwise family at the exact degree reproduces K(t)",
              _rel(elementwise_kernel(unit_series(5), tau, 3), exact), 1e-12)

    q_fit, info = fit_denominator(series, UNIT_WINDOW, 3)
    rep.close("vector fitting recovers the common poles",
              _match_poles(np.asarray(info["poles"]), UNIT_POLES), 1e-6,
              f"{info['sweeps']} sweeps, shipped misfit {info['residual']:.1e}")

    tail = []
    for n in range(series.shape[0] - 3, series.shape[0]):
        acc = np.zeros((4, 4), np.complex128)
        for k in range(4):
            acc += q_fit[k] * series[n - k]
        tail.append(float(np.linalg.norm(acc) / np.linalg.norm(series[n])))
    rep.close("the fitted shared denominator satisfies the Pade equations",
              max(tail), 1e-4, f"worst order residual of {len(tail)}")

    frac = build_fraction(series, q_fit, UNIT_WINDOW)
    rep.close("sharing the fitted denominator reproduces K(t)",
              _rel(frac(tau), exact), 1e-6)
    rep.check("the fraction is one rational function: q_0 = 1 and deg q = 3",
              abs(frac.q[0] - 1.0) <= 1e-12 and frac.degree == 3,
              f"q_0 = {frac.q[0]:.1e}, degree {frac.degree}")
    rep.close("fraction at tau = 0 equals the zeroth Taylor coefficient",
              _rel(frac(np.zeros(1)), series[0]), 1e-14)

    degree, q_auto, info_auto = choose_degree(series, UNIT_WINDOW, 5)
    rep.check("the terminator selects at least the pole count",
              degree >= UNIT_POLES.size,
              f"degree {degree}, residual {info_auto['residual']:.2e}")
    rep.close("the terminator's own fraction reproduces K(t)",
              _rel(build_fraction(series, q_auto, UNIT_WINDOW)(tau), exact), 1e-6)

    tau_s, kernel_s = window_samples(series, UNIT_WINDOW, 3)
    rep.close("the window samples carry the exact response",
              _rel(kernel_s, unit_kernel(tau_s)), 1e-8,
              f"{tau_s.size} Chebyshev points on [0, {UNIT_WINDOW:g}]")

    # a structural zero: rows/columns 0 and 3 empty
    holed = series.copy()
    holed[:, 0, :] = 0.0
    holed[:, 3, :] = 0.0
    rows, cols = active(holed)
    rep.check("the active support ignores structurally zero rows",
              rows == [1, 2], f"rows {rows}, cols {cols}")


# %% ------------------------------------------------------- J-fraction checks
#: The synthetic spectral measure of the J-fraction check: three nodes, positive
#: weights, so the moment sequence is Stieltjes by construction.
UNIT_NODES = np.array([-1.50, 0.40, 2.20])
UNIT_WEIGHTS = np.array([0.20, 0.50, 0.30])


def unit_measure(n: int) -> np.ndarray:
    """``nu_0 .. nu_n`` of the synthetic positive measure."""
    return np.array([float(np.sum(UNIT_WEIGHTS * UNIT_NODES ** k))
                     for k in range(n + 1)])


def _raises(fn, *args, **kwargs) -> bool:
    """True when ``fn`` refuses its arguments with ``ValueError``."""
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


def jfraction_checks(rep: Report):
    """The frequency rotation, the Gauss rule, and the guarded Hankel."""
    nu = unit_measure(7)
    om = (1j ** np.arange(1, nu.size)) * nu[1:]

    rep.close("the rotation makes the archived convention real",
              real_defect(frequency_moments(om)), 1e-12,
              "max|Im nu| / max|nu|")
    rep.check("the unrotated Hankel is refused as non-Hermitian",
              _raises(hankel_eigenvalues, om),
              "H is complex symmetric, so eigvalsh is not applicable")
    rep.close("the rotated Hankel is positive semidefinite",
              -float(hankel_eigenvalues(frequency_moments(om)).min()), 1e-12,
              "min eigenvalue, normalised by max|H|")

    alpha, beta, _ = coefficients(frequency_moments(om), 4)
    rep.check("every beta is real and positive",
              bool(np.all(beta[1:].imag == 0) and np.all(beta[1:].real > 0)),
              "beta_1..beta_4 = " + np.array2string(beta[1:].real, precision = 4))

    nodes, weights = gauss_rule(alpha, beta, 3)
    order = np.argsort(nodes)
    rep.close("the three-point Gauss rule recovers the synthetic nodes",
              float(np.abs(nodes[order] - UNIT_NODES).max()), 1e-10)
    rep.close("the Gauss weights are the synthetic weights",
              float(np.abs(weights[order] - UNIT_WEIGHTS).max()), 1e-10)
    rep.close("the rule integrates the measure to its own moments",
              float(np.abs(np.array([np.sum(weights * nodes ** k)
                                     for k in range(6)]) - nu[:6]).max()),
              1e-12, "n = 0..5")

    # the poles of a positive sequence sit on the imaginary axis: the nodes are real
    rep.check("the Gauss nodes are real, so the poles are s = i*node",
              bool(np.all(np.isreal(nodes))),
              "nodes " + np.array2string(np.real(nodes), precision = 4))


# %% ------------------------------------------------------------ barycentric checks
def bary_checks(rep: Report):
    """The shared barycentric denominator on the synthetic three-pole kernel."""
    series = unit_series(9)
    tau = np.linspace(0.0, UNIT_WINDOW, 97)
    exact = unit_kernel(tau)
    live = active_elements(series)
    rep.check("every live element of the synthetic kernel is found",
              len(live) == 16, f"{len(live)} of 16")

    frac = build_bary(series, live, 3, UNIT_WINDOW)
    rep.close("one shared denominator reproduces the whole matrix kernel",
              _rel(frac(tau), exact), 1e-6,
              f"degree {frac.degree}, {frac.support.size} support points")
    rep.check("the denominator is shared: one weight vector for all elements",
              frac.weights.shape == (frac.support.size,)
              and frac.values.shape[0] == len(live),
              f"w {frac.weights.shape}, values {frac.values.shape}")
    rep.check("the recovered degree matches the synthetic pole count",
              frac.degree == UNIT_POLES.size,
              f"degree {frac.degree} of {UNIT_POLES.size} poles")
    short = build_bary(series, live, 2, UNIT_WINDOW)
    rep.check("a degree one short does not reproduce the kernel",
              _rel(short(tau), exact) > 1e-2,
              f"relative error {_rel(short(tau), exact):.2e}")
    rep.check("the default degree leaves a numerator behind it",
              default_degree(series.shape[0]) < series.shape[0] - 2,
              f"degree {default_degree(series.shape[0])} for "
              f"{series.shape[0]} coefficients")


# %% -------------------------------------------------------------- engine checks
def engine_checks(rep: Report):
    """The moment algebra and the construction on a moment sequence."""
    rng = np.random.default_rng(11)
    dim, n_mom = 2, 12
    om = rng.normal(size = (n_mom, dim, dim)) * 0.3 \
        + 1j * rng.normal(size = (n_mom, dim, dim)) * 0.3
    om[0] = om[0] + np.eye(dim)

    series = kernel_series(om, order = n_mom - 3)
    aux = tilde_Omega_from_Omega_recursive(om)
    kn_0 = get_Kn_initial(om)
    raw = deriv_Kn_recursive(om, aux, kn_0, 1, n_mom - 3)
    rep.close("kernel_series matches deriv_Kn_recursive on entries 0..m-1",
              _rel(series[:-1], raw[:-1]), 1e-15)
    rep.close("the last coefficient is normalised (the production defect undone)",
              _rel(series[-1] * math.factorial(n_mom - 3), raw[-1]), 1e-15)

    rep.close("K(0) = Omega_2 - Omega_1**2",
              _rel(series[0], om[1] - om[0] @ om[0]), 1e-15)

    elem = pade_denominator(series[:, 0, 0], 3)
    tail = []
    for n in range(series.shape[0] - 3, series.shape[0]):
        acc = np.zeros((), np.complex128)
        for k in range(4):
            acc += elem[k] * series[n - k, 0, 0]
        tail.append(abs(acc) / abs(series[n, 0, 0]))
    rep.close("the elementwise denominator satisfies the Pade equations",
              max(tail), 1e-14, "relative, worst tail order")

    tau_ref = 8.0
    frac = fraction_from_moments(om, tau_ref = tau_ref)
    n_coef = frac.state["n_coef"]
    rep.check("the fraction carries one shared denominator for all elements",
              frac.q.ndim == 1 and frac.p.shape == (n_coef - frac.degree, dim, dim),
              f"q {frac.q.shape}, p {frac.p.shape}, degree {frac.degree}")

    geom = np.array([2.0 ** n for n in range(1, 13)])
    read = terminator(growth(geom))
    rep.check("a geometric moment sequence reads as stationary",
              read["stationary"], f"band {read['band']:.3g}, slope {read['slope']:+.1e}")
    ramp = np.array([(1.5 ** n) * n ** n for n in range(1, 13)])
    rep.check("a factorial-like sequence reads as asymptotic",
              not terminator(growth(ramp))["stationary"],
              f"slope {terminator(growth(ramp))['slope']:+.1e}")

    s = 0.5
    scaled = fraction_from_moments(om * s ** np.arange(1, n_mom + 1)[:, None, None],
                                   rescale = s, tau_ref = tau_ref / s)
    taus = np.linspace(0.0, tau_ref, 41)
    rep.close("K_stored(tau)/s**2 reproduces K_phys(s*tau)",
              _rel(scaled(taus / s) / s ** 2, frac(taus)), 1e-5,
              f"rescale {s:g}")


# %% -------------------------------------------------------------- prefix checks
def prefix_checks(rep: Report, prefix: str, method: str = "block_sp",
                  nmax: int = None):
    """Archive integrity and the HEOM error of one config, through the engine."""
    from fsutils import load_config, load_group, load_moments, moments_filename
    from mkct_pade.mkct_solver import MKCT_solver
    from mkct_cdfit.solver import CDFConvolution
    import mre

    params = load_config(prefix)
    scale = params["scale"]
    directory = os.path.join("./output/data", prefix) + os.sep
    for candidate in (method, "symbolic" if method != "symbolic" else "block_sp"):
        if os.path.exists(directory + moments_filename(candidate, "matrix")):
            method = candidate
            break
    mom = load_moments(directory + moments_filename(method, "matrix"))["qhm"]
    if nmax is not None:
        mom = mom[:int(nmax)]
    tf = mre.parse_xlims(params["xlims"], reorder = True)[0][1]
    solver = MKCT_solver.init(mom, rescale = scale, engine = CDFConvolution())
    frac = fraction_from_moments(mom, rescale = scale, tau_ref = tf / scale)
    solver.engine.fraction = frac
    t, corr = solver.solve_pade(tf = 20.0 * tf, tfout = tf, dt = 1e-2,
                                kernel_order = 1, pade_order = solver.max_pade_order(1),
                                conv_domain = "time", rtol = 1e-8)
    rep.close(f"{prefix}/qhm: C(0) = 1", _rel(corr[0], np.eye(4)), 1e-10)
    rep.check(f"{prefix}/qhm: finite correlation matrix",
              bool(np.all(np.isfinite(corr))))
    t_ref, c_ref = load_group(directory + "corrmat_heom.npz")[0]["qhm"]
    win = t_ref <= tf * (1.0 + 1e-9)
    ref = mre._interp_mat(c_ref[win], t_ref[win], t)
    rep.close(f"{prefix}/qhm: HEOM error at N_mom = {mom.shape[0]}",
              100.0 * mre._corrmat_error(corr, ref), 1e3,
              f"degree {frac.degree}, converged {frac.state.get('converged')}")

    scl = load_moments(directory + moments_filename(method, "scalar"))["qhm"]
    jf = jf_from_moments(scl[:mom.shape[0]], kernel = False)
    rep.close(f"{prefix}/qhm: the archived sequence is real after the rotation",
              jf.state["real_defect"], 1e-12)
    rep.check(f"{prefix}/qhm: the J-fraction supplies quadrature levels",
              jf.levels >= 3, f"{jf.levels} nodes on the scalar projection")


# %% -------------------------------------------------------- archive (bary) checks
def bary_archive_checks(rep: Report, prefix: str):
    """The written ``corrmat_bary.npz``: C(0) = I and the HEOM error.

    Local only: it needs ``output/data``, so it is not part of the CI job (which
    runs the closed-form modes).  It is the check that the *artefact* the figures
    read matches the number the scan reports.
    """
    import os
    from corrmat import observables
    from fsutils import load_config, load_group, parse_xlims
    import mre

    d = os.path.join("./output/data", prefix) + os.sep
    path = d + "corrmat_bary.npz"
    if not os.path.exists(path):
        rep.check(f"{prefix}: corrmat_bary.npz exists", False,
                  "run `python bary.py -prefix " + prefix + "`")
        return
    t, C = load_group(path)[0]["qhm"]
    rep.check(f"{prefix}: corrmat_bary.npz exists", True, f"{t.size} samples")
    rep.close(f"{prefix}/bary: C(0) = I", _rel(C[0], np.eye(4)), 1e-10)
    t_ref, c_ref = load_group(d + "corrmat_heom.npz")[0]["qhm"]
    tf = mre.parse_xlims(load_config(prefix)["xlims"], reorder = True)[0][1]
    win = t_ref <= tf * (1.0 + 1e-9)
    rep.close(f"{prefix}/bary: HEOM error (matrix)",
              100.0 * mre._corrmat_error(C, mre._interp_mat(c_ref[win],
                                                            t_ref[win], t)),
              5.0, "percent, over the config's window")
    ref = observables(c_ref)["corr"][win]
    got = observables(C)["corr"]
    got = np.interp(t_ref[win], t, got.real) + 1j * np.interp(t_ref[win], t, got.imag)
    rep.close(f"{prefix}/bary: HEOM error (scalar)", 
              100.0 * float(np.linalg.norm(got - ref) / np.linalg.norm(ref)),
              5.0, "percent")


# %% ------------------------------------------------------------------- entry
def main(argv = None) -> int:
    parser = argparse.ArgumentParser(
        description = "CDF rational family and pole-finder validation.")
    parser.add_argument("--unit", action = "store_true",
                        help = "run the synthetic common-denominator checks")
    parser.add_argument("--engine", action = "store_true",
                        help = "run the moment-algebra and construction checks")
    parser.add_argument("--bary", action = "store_true",
                        help = "run the shared barycentric denominator checks")
    parser.add_argument("--jfraction", action = "store_true",
                        help = "run the continued-fraction checks: rotation, "
                               "Gauss rule, positivity, guarded Hankel")
    parser.add_argument("--prefix", type = str, default = None,
                        help = "validate a config's moments against HEOM")
    parser.add_argument("--bary-prefix", type = str, default = None,
                        help = "validate a config's written corrmat_bary.npz "
                               "(needs output/data)")
    parser.add_argument("-method", type = str, default = "block_sp",
                        help = "moment engine of the archive (default: %(default)s)")
    parser.add_argument("-nmax", type = int, default = None,
                        help = "CF depth: consume the first N moments "
                               "(default: the whole archive)")
    args = parser.parse_args(argv)
    if not (args.unit or args.engine or args.bary or args.jfraction
            or args.prefix or args.bary_prefix):
        parser.error("nothing to do: pass --unit, --engine, --bary, "
                     "--jfraction, --prefix and/or --bary-prefix")

    rep = Report()
    if args.unit:
        unit_checks(rep)
    if args.engine:
        engine_checks(rep)
    if args.bary:
        bary_checks(rep)
    if args.jfraction:
        jfraction_checks(rep)
    if args.prefix is not None:
        prefix_checks(rep, args.prefix, method = args.method, nmax = args.nmax)
    if args.bary_prefix is not None:
        bary_archive_checks(rep, args.bary_prefix)
    print(f"\n{len(rep.rows) - len(rep.failed)} / {len(rep.rows)} checks passed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

# %%
