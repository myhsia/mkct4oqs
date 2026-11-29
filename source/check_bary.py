#!/usr/bin/env python
"""Validation of the shared barycentric kernel and the class correction.

Modes:

- ``--bary``: closed-form checks on a synthetic *matrix* kernel with a known common
  denominator, ``K(t) = P(t)/q(t)`` with three poles and a 4x4 quadratic numerator:
  every live element is found, one shared denominator reproduces the whole matrix,
  the recovered degree matches the pole count, and a degree one short does not.
- ``--jfraction``: the class correction in the frequency variable -- the moment
  rotation ``nu_n = (-i)^n Omega_n`` (which makes the sequence real), the guarded
  Hankel (``eigvalsh`` is refused on the unrotated, complex-symmetric matrix), the
  positivity of every ``beta_n``, and the Gauss rule of a synthetic three-point
  measure.  The fraction *as a solver* was rejected on measurement; its numbers are
  in ``REJECTED.md`` at the repository root.
- ``--bary-prefix NAME``: the written ``corrmat_bary.npz`` of a config -- existence,
  ``C(0) = I``, and the matrix and scalar HEOM errors.  It needs ``output/data``, so
  it is a local check and not part of CI.

Run from ``./source`` with the ``mkct`` environment active.
"""
# %%
import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from mkct_rational.baryfit import (active_elements, build_bary, default_degree)
from mkct_rational.jfraction import (coefficients, frequency_moments, gauss_rule,
                                     hankel_eigenvalues, real_defect)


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
# %% -------------------------------------------------------------- prefix checks
def prefix_checks(rep: Report, prefix: str, method: str = "block_sp",
                  nmax: int = None):
    """Archive integrity and the HEOM error of one config, through the engine."""
    from fsutils import load_config, load_group, load_moments, moments_filename
    from mkct_pade.mkct_solver import MKCT_solver
    from mkct_rational.engine import KernelConvolution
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
    tf = mre.parse_xlims(params["xlims_calc"], reorder = True)[0][1]
    solver = MKCT_solver.init(mom, rescale = scale, engine = KernelConvolution())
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
    tf = mre.parse_xlims(load_config(prefix)["xlims_calc"], reorder = True)[0][1]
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
    if not (args.bary or args.jfraction or args.bary_prefix):
        parser.error("nothing to do: pass --bary, --jfraction "
                     "and/or --bary-prefix")

    rep = Report()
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
