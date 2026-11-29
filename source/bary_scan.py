# %%
"""Scan for the shared barycentric denominator: the degree ladder and the depth ladder.

Two curves, one parameter each:

- the **degree ladder**: fix the moments (the archive's full set) and run the
  denominator degree ``L`` over the admissible range.  This is the curve the
  one-parameter claim rests on;
- the **depth ladder**: fix the degree by the rule (``default_degree``) and run the
  number of moments consumed.

Both are scored with the production march and the matrix Frobenius metric, and the
scalar autocorrelation is stored at three orders so the figure can show *why* an
optimum exists.  Writes ``output/bary_scan.json``:

    {"ladder":  {prefix: [{L, E, E_scalar}]},
     "depth":   {prefix: [{N_mom, n_coef, L, E, E_scalar}]},
     "curves":  {prefix: {"t", "heom", "series": {L: [...]}}},
     "reference": {prefix: {"reference_E", "reference_E_scalar"}}}

Run from ``./source`` with the ``mkct`` environment active:

    python bary_scan.py
"""
# %%
import argparse
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import numpy as np

from corrmat import observables
from fsutils import (ensure_dir, load_config, load_group, moments_filename)
from mkct_rational.baryfit import (build_bary, active_elements, degree_ladder,
                                default_degree, fraction_from_moments)
from mkct_rational.algebra import kernel_series
from mkct_rational.engine import KernelConvolution
from mkct_pade.mkct_solver import MKCT_solver
import mre as core

JSON = "./output/bary_scan.json"
RUNLIST = ("A-base_line", "C-fast_bath", "CF-verification")
#: The orders whose curves the figure draws: below, at, and above the optimum.
CURVE_ORDERS = (13, 14, 18)
DT, TF_FACTOR = 1e-2, 20.0


def march(prefix, mom):
    """One production march; returns the time axis and the 4x4 correlation matrix."""
    params = load_config(prefix)
    scale = params["scale"]
    tf = core.parse_xlims(params["xlims_calc"], reorder = True)[0][1]
    frac = fraction_from_moments(mom, rescale = scale, tau_ref = tf / scale)
    solver = MKCT_solver.init(mom, rescale = scale,
                              engine = KernelConvolution(frac))
    t, corr = solver.solve_pade(tf = TF_FACTOR * tf, tfout = tf, dt = DT,
                                kernel_order = 1,
                                pade_order = solver.max_pade_order(1),
                                conv_domain = "time", rtol = 1e-8)
    return t, corr, frac, tf


def score(prefix, t, corr, tf):
    """Matrix and scalar errors against HEOM on the config's own window."""
    d = f"./output/data/{prefix}/"
    t_ref, c_ref = load_group(d + "corrmat_heom.npz")[0]["qhm"]
    win = t_ref <= tf * (1.0 + 1e-9)
    err = 100.0 * core._corrmat_error(corr,
                                      core._interp_mat(c_ref[win], t_ref[win], t))
    ref = observables(c_ref)["corr"][win]
    got = observables(corr)["corr"]
    got = np.interp(t_ref[win], t, got.real) + 1j * np.interp(t_ref[win], t, got.imag)
    esc = 100.0 * float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    return err, esc


def load_config_moments(prefix):
    d = f"./output/data/{prefix}/"
    method = "block_sp"
    if not os.path.exists(d + moments_filename(method, "matrix")):
        method = "symbolic"
    return np.load(d + moments_filename(method, "matrix"))["qhm"]


def curve_at(prefix, mom, degree):
    """The scalar autocorrelation of one degree, on the HEOM time grid."""
    params = load_config(prefix)
    scale = params["scale"]
    d = f"./output/data/{prefix}/"
    t_ref, c_ref = load_group(d + "corrmat_heom.npz")[0]["qhm"]
    tf = core.parse_xlims(params["xlims_calc"], reorder = True)[0][1]
    win = t_ref <= tf * (1.0 + 1e-9)
    series = kernel_series(mom)
    live = active_elements(series)
    frac = build_bary(series, live, degree, tf / scale)
    solver = MKCT_solver.init(mom, rescale = scale,
                              engine = KernelConvolution(frac))
    t, corr = solver.solve_pade(tf = TF_FACTOR * tf, tfout = tf, dt = DT,
                                kernel_order = 1,
                                pade_order = solver.max_pade_order(1),
                                conv_domain = "time", rtol = 1e-8)
    got = observables(corr)["corr"]
    got = np.interp(t_ref[win], t, got.real) + 1j * np.interp(t_ref[win], t, got.imag)
    return t_ref[win], got


def scan_prefix(prefix):
    mom = load_config_moments(prefix)
    n_coef = kernel_series(mom).shape[0]
    ladder = degree_ladder(n_coef)

    rows = []
    for degree in ladder:
        try:
            params = load_config(prefix)
            scale = params["scale"]
            tf = core.parse_xlims(params["xlims_calc"], reorder = True)[0][1]
            series = kernel_series(mom)
            live = active_elements(series)
            frac = build_bary(series, live, degree, tf / scale)
            solver = MKCT_solver.init(mom, rescale = scale,
                                      engine = KernelConvolution(frac))
            t, corr = solver.solve_pade(tf = TF_FACTOR * tf, tfout = tf, dt = DT,
                                        kernel_order = 1,
                                        pade_order = solver.max_pade_order(1),
                                        conv_domain = "time", rtol = 1e-8)
            err, esc = score(prefix, t, corr, tf)
            rows.append({"L": int(degree), "E": float(err), "E_scalar": float(esc)})
        except Exception:
            rows.append({"L": int(degree), "E": None, "E_scalar": None})
        print(f"[{prefix}] L={degree} E={rows[-1]['E']}", flush = True)

    depth = []
    depths = list(range(10, mom.shape[0] + 1, 2))
    if mom.shape[0] not in depths:
        depths.append(mom.shape[0])
    for n in depths:
        sub = mom[:n]
        try:
            t, corr, frac, tf = march(prefix, sub)
            err, esc = score(prefix, t, corr, tf)
            depth.append({"N_mom": int(n), "n_coef": int(kernel_series(sub).shape[0]),
                          "L": int(frac.degree), "E": float(err),
                          "E_scalar": float(esc)})
        except Exception:
            depth.append({"N_mom": int(n), "n_coef": None, "L": None,
                          "E": None, "E_scalar": None})
        print(f"[{prefix}] N={n} E={depth[-1]['E']}", flush = True)

    curves = {}
    try:
        t_ref, c_ref = load_group(f"./output/data/{prefix}/corrmat_heom.npz")[0]["qhm"]
        tf = core.parse_xlims(load_config(prefix)["xlims_calc"], reorder = True)[0][1]
        win = t_ref <= tf * (1.0 + 1e-9)
        curves["t"] = [float(v) for v in t_ref[win]]
        curves["heom"] = [[float(v.real), float(v.imag)]
                          for v in observables(c_ref)["corr"][win]]
        curves["series"] = {}
        for degree in CURVE_ORDERS:
            tt, got = curve_at(prefix, mom, degree)
            curves["series"][str(degree)] = [[float(v.real), float(v.imag)]
                                             for v in got]
    except Exception as exc:
        print(f"[{prefix}] curves skipped: {exc}", flush = True)

    reference = {}
    base = f"./output/data/{prefix}/corrmat_bary.npz"
    if os.path.exists(base):
        t_ref, c_ref = load_group(f"./output/data/{prefix}/corrmat_heom.npz")[0]["qhm"]
        tc, cc = load_group(base)[0]["qhm"]
        tf = core.parse_xlims(load_config(prefix)["xlims_calc"], reorder = True)[0][1]
        win = t_ref <= tf * (1.0 + 1e-9)
        err, esc = score(prefix, tc, cc, tf)
        reference = {"reference_E": float(err), "reference_E_scalar": float(esc)}

    return rows, depth, curves, reference


def main(prefixes = RUNLIST):
    out = {"ladder": {}, "depth": {}, "curves": {}, "reference": {}}
    for prefix in prefixes:
        rows, depth, curves, ref = scan_prefix(prefix)
        out["ladder"][prefix] = rows
        out["depth"][prefix] = depth
        out["curves"][prefix] = curves
        out["reference"][prefix] = ref
    ensure_dir(os.path.dirname(JSON))
    with open(JSON, "w") as f:
        json.dump(out, f, indent = 2)
    print("WROTE", JSON, flush = True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Barycentric degree and depth scan.")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "configs to scan (default: the three scenarios)")
    args = ap.parse_args()
    main(tuple(args.prefix) if args.prefix else RUNLIST)

# %%
