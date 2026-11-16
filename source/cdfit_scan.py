# %%
"""CDF convergence scan: one parameter, the number of moments consumed.

For each prefix in ``RUNLIST`` the scan rebuilds the memory kernel as the
common-denominator fraction of ``library/mkct_cdfit/fraction.py`` from the first
``N_mom`` moments, solves the matrix GQME with the CF engine
(``mkct_cdfit.solver.CDFConvolution``), and scores the basis correlation matrix
against HEOM with the same global relative Frobenius error the Pade scan uses
(``library/mre.py``), in percent over the config's own window.

The family has one knob, so the scan is a curve rather than a table: one solve per
``N_mom``, from six moments (the smallest depth with a denominator degree to
choose) to the archive's full set.  Each row also carries the witnesses that make
"converged at ``N_mom = k``" answerable without HEOM: the change of the
reconstructed matrix against ``N_mom - 1``, the movement of the pole set, and the
growth instrument's verdict.

Writes ``output/cdfit_scan.md`` and ``output/cdfit_scan_results.json`` as
``{prefix: [{N_mom, E, tf, converged, ...}]}``; ``E`` is ``null`` when a depth is
infeasible.  ``FIG6@cf_conv.py`` reads the JSON and needs nothing else.

``--baseline`` regenerates the *reference* curves under the same series
convention, into ``output/cdfit_baseline_results.json`` with the ``pade_scan``
schema (``{prefix: [{m, n, Nmax, E, tf}]}``).  They have to be regenerated
because the family is built from the **corrected** Taylor vector, every
coefficient divided by its factorial, whereas ``pade_scan.py`` inherits
``deriv_Kn_recursive``'s un-normalised last entry; the two conventions do not
produce the same elementwise family, so the recorded baselines are not a
like-for-like comparison (see ``library/mkct_cdfit/PLAN.md``).  ``FIG6 -scan``
points at this file when the corrected pair is wanted.
"""
# 1. Requirements
import contextlib, io, os, sys, argparse, json
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
import numpy as np
import mre as core
from mkct_cdfit.fraction import (convergence_state, elementwise_kernel,
                              fraction_from_moments, kernel_series)
from mkct_cdfit.solver import CDFConvolution
from mkct_pade.matrix_gqme import MoriGQMESolver
from mkct_pade.mkct_solver import MKCT_solver
from fsutils import (ensure_dir, load_config, load_group, load_moments,
                     moments_filename)


# 2. Common configurations
## 2.1 Solver settings: the same time step and calculation factor as the Pade scan
##     (the two families must be scored through the same march to be comparable).
DT, TF = 1e-2, 20
SOLVE = dict(conv_domain = "time", rtol = 1e-8)
## 2.2 The shallowest depth with a denominator degree to choose.
MIN_NMOM = 6
## 2.3 Convergence witness: relative change against the previous depth.
CONV_TOL = 1e-3
## 2.4 Output paths
JSON = "./output/cdfit_scan_results.json"
MD = "./output/cdfit_scan.md"
BASE_JSON = "./output/cdfit_baseline_results.json"
BASE_MD = "./output/cdfit_baseline.md"
## 2.5 Display cutoff of the baseline markdown (the scan's own convention).
MAX_ERR_PCT = 1e3


def resolve_method(prefix, method, data_dir = "./output/data"):
    """The moment engine the archive actually holds for ``prefix``.

    ``method`` wins when its matrix archive exists; otherwise the other engine is
    used, because the verification config ships only its symbolic moments (see
    ``AGENTS.md``).  A prefix with neither raises from the loader.
    """
    for candidate in (method, "symbolic" if method != "symbolic" else "block_sp"):
        path = os.path.join(data_dir, prefix, moments_filename(candidate, "matrix"))
        if os.path.exists(path):
            return candidate
    return method


def scan_config(prefix, method = "block_sp", data_dir = "./output/data",
                dt = DT, tf_factor = TF):
    """``[{'N_mom', 'E', 'tf', 'converged', ...}]``, one row per depth.

    ``E`` is the global relative Frobenius error in percent over ``[0, tf]``, the
    same metric and window as the Pade scan; ``converged`` is the self-report of
    :func:`mkct_cdfit.fraction.convergence_state` and needs no reference solution.
    """
    params = load_config(prefix)
    rescale = params["scale"]
    tf = core.parse_xlims(params["xlims"], reorder = True)[0][1]
    directory = os.path.join(data_dir, prefix) + os.sep
    method = resolve_method(prefix, method, data_dir)
    mom = load_moments(directory + moments_filename(method, "matrix"))["qhm"]
    t_ref, c_ref = load_group(directory + "corrmat_heom.npz")[0]["qhm"]
    if t_ref[-1] > tf * (1.0 + 1e-6):
        import warnings
        warnings.warn(f"[{prefix}] HEOM reference reaches t={t_ref[-1]:g} but the "
                      f"metric window is [0, {tf:g}]; the extra range is ignored.",
                      stacklevel = 2)
    win = t_ref <= tf * (1.0 + 1e-9)
    t_probe = np.linspace(0.0, tf / rescale, 41)

    rows, previous = [], None
    for n_mom in range(MIN_NMOM, mom.shape[0] + 1):
        row = {"N_mom": int(n_mom), "E": None, "tf": float(tf),
               "converged": False, "degree": None, "delta": None,
               "pole_shift": None, "stationary": None}
        try:
            fraction = fraction_from_moments(mom[:n_mom], rescale = rescale,
                                             tau_ref = tf / rescale)
            solver = MKCT_solver.init(mom[:n_mom], rescale = rescale,
                                      engine = CDFConvolution(fraction))
            t, corr = solver.solve_pade(
                tf = tf_factor * tf, tfout = tf, dt = dt, kernel_order = 1,
                pade_order = 1, **SOLVE)
            error = 100.0 * core._corrmat_error(
                corr, core._interp_mat(c_ref[win], t_ref[win], t))
            if not np.isfinite(error):
                error = None
        except Exception:
            error = None
        row["E"] = None if error is None else float(error)
        if previous is not None and error is not None:
            witness = convergence_state(previous, fraction, t_probe, tol = CONV_TOL)
            row.update({"converged": witness["converged"],
                        "delta": witness["delta"],
                        "pole_shift": witness["pole_shift"],
                        "stationary": witness["stationary"]})
        if error is not None:
            row["degree"] = int(fraction.degree)
            previous = fraction
        rows.append(row)
    print(f"[{prefix}] N={mom.shape[0]} depths={len(rows)} "
          f"E(N_last)={rows[-1]['E']} degree={rows[-1]['degree']}", flush = True)
    return rows


def solve_elements(series, mom, rescale, tf, degree):
    """One GQME march with the *elementwise* family at denominator ``degree``.

    The reference object of the gates: the same Pade equations the CDF family
    replaces, one fraction per element, sampled on the convolution's own axis and
    marched by the same ``MoriGQMESolver``.  ``series`` holds the corrected
    Taylor vector, of which the pair uses ``degree + num + 1`` coefficients.
    """
    t = np.arange(0, tf + DT, DT)
    kernel = elementwise_kernel(series, t / rescale, degree)
    gqme = MoriGQMESolver.init(Omega = mom[0].astype(np.complex128), t = t,
                               Kt = kernel, rescale = rescale)
    with contextlib.redirect_stdout(io.StringIO()):
        _t, corr = gqme.solve(sc_correction = True, print_time = False,
                              conv_domain = "time", tf = tf,
                              rtol = SOLVE["rtol"])
    return _t, corr


def scan_baseline(prefix, method = "block_sp", data_dir = "./output/data",
                  dt = DT, tf_factor = TF):
    """``[{'m','n','Nmax','E','tf'}]`` over the admissible elementwise pairs.

    The pair grid, the metric and the window are ``pade_scan.py``'s; only the
    series convention differs (the corrected Taylor vector), so the result is the
    diagonal and envelope the CF curve must be read against.
    """
    params = load_config(prefix)
    rescale = params["scale"]
    tf = core.parse_xlims(params["xlims"], reorder = True)[0][1]
    directory = os.path.join(data_dir, prefix) + os.sep
    method = resolve_method(prefix, method, data_dir)
    mom = load_moments(directory + moments_filename(method, "matrix"))["qhm"]
    series = kernel_series(mom)
    t_ref, c_ref = load_group(directory + "corrmat_heom.npz")[0]["qhm"]
    win = t_ref <= tf * (1.0 + 1e-9)
    n_coef = series.shape[0]
    top = n_coef - 1                      # the Pade scan's Mmax = N - 2
    rows = []
    for den in range(2, top - 1):
        for num in range(2, top - den + 1):
            row = {"m": den, "n": num, "Nmax": den + num + 2,
                   "E": None, "tf": float(tf)}
            try:
                t, corr = solve_elements(series[:den + num + 1], mom, rescale,
                                         tf, den)
                error = 100.0 * core._corrmat_error(
                    corr, core._interp_mat(c_ref[win], t_ref[win], t))
                row["E"] = float(error) if np.isfinite(error) else None
            except Exception:
                row["E"] = None
            rows.append(row)
    feasible = [r for r in rows if r["E"] is not None]
    if feasible:
        best = min(feasible, key = lambda r: r["E"])
        print(f"[baseline {prefix}] pairs={len(rows)} feasible={len(feasible)} "
              f"best=({best['m']},{best['n']}) N{best['Nmax']} "
              f"E={best['E']:.4e}", flush = True)
    return rows


def write_baseline_markdown(raw, path, max_pct = MAX_ERR_PCT):
    """Best pair and corrected diagonal per config, from the baseline JSON."""
    lines = [
        "# Corrected-series Pade baseline (QHM vs HEOM)", "",
        "The reference curves the CDF scan is read against, regenerated "
        "because the CDF family is built from the Taylor vector with every "
        "coefficient divided by its factorial, while `pade_scan.py` inherits "
        "`deriv_Kn_recursive`'s un-normalised last entry.  Same pair grid, same "
        "metric, same window: `E` is the global relative Frobenius error in "
        "percent over `[0, tf]`, `Nmax = m + n + 2`.", "",
        "| config | best (m, n) | Nmax | error (%) | diagonal [m/m] at Nmax |",
        "|---|---|---:|---:|---:|",
    ]
    for prefix, rows in raw.items():
        feasible = [r for r in rows if r["E"] is not None]
        if not feasible:
            lines.append(f"| {prefix} | -- | -- | -- | -- |")
            continue
        best = min(feasible, key = lambda r: r["E"])
        by = {(r["m"], r["n"]): r["E"] for r in rows}
        diagonal = [f"{by[(m, m)]:.4g} @ {2 * m + 2}"
                    for m in sorted({r["m"] for r in rows}) if (m, m) in by
                    and by[(m, m)] is not None]
        lines.append(f"| {prefix} | ({best['m']}, {best['n']}) | {best['Nmax']} | "
                     f"{best['E']:.4g} | {'; '.join(diagonal)} |")
    shown = []
    for prefix, rows in raw.items():
        feasible = sorted((r for r in rows if r["E"] is not None),
                          key = lambda r: r["E"])
        shown += ["", f"## {prefix} ({len(feasible)} feasible pairs)", "",
                  "| # | m | n | Nmax | error (%) |", "|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(reversed([x for x in feasible if x["E"] <= max_pct]),
                             start = 1):
            shown.append(f"| {i} | {r['m']} | {r['n']} | {r['Nmax']} | "
                         f"{r['E']:.4g} |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines + shown) + "\n")
    print("WROTE", path, flush = True)


def write_markdown(raw, path, verification = ("CF-verification",)):
    """Per-config tables of the curve, machine-readable JSON being the source."""
    lines = [
        "# CDF convergence scan (QHM vs HEOM)", "",
        "One parameter: the number of moments consumed.  The memory kernel is one "
        "common-denominator rational function of time (`P(t)/q(t)`, one `q` for "
        "the whole 4x4 kernel, numerators by the Pade equations), and `E` is the "
        "global relative Frobenius error `||C - C'||_F / ||C'||_F` in percent "
        "over the config's own `[0, tf]`, against HEOM.", "",
        "`N_mom` is the depth, `deg` the denominator degree the terminator chose, "
        "`delta` the change of the reconstructed matrix against `N_mom - 1`, "
        "`shift` the movement of the pole set, and `conv` the self-reported "
        "convergence (no reference solution involved).  A depth whose solve is "
        "infeasible is recorded as `null` in the JSON and omitted here.", "",
        "| config | N_mom (max) | E there (%) | min E (%) | at N_mom | conv |",
        "|---|---:|---:|---:|---:|:--:|",
    ]
    for prefix, rows in raw.items():
        feas = [r for r in rows if r["E"] is not None]
        last = rows[-1]
        best = min(feas, key = lambda r: r["E"])
        tag = " ^" if prefix in verification else ""
        at_last = "--" if last["E"] is None else f"{last['E']:.4g}"
        lines.append(f"| {prefix}{tag} | {last['N_mom']} | {at_last} | "
                     f"{best['E']:.4g} | {best['N_mom']} | "
                     f"{'yes' if last['converged'] else 'no'} |")
    if verification:
        lines += ["", "^ verification-only: the published article's model, its "
                      "populations do not move, and it is in no manuscript figure."]
    for prefix, rows in raw.items():
        lines += ["", f"## {prefix}", "",
                  "| N_mom | deg | E (%) | delta | shift | conv |",
                  "|---:|---:|---:|---:|---:|:--:|"]
        for r in rows:
            if r["E"] is None:
                continue
            delta = "--" if r["delta"] is None else f"{r['delta']:.2e}"
            shift = "--" if r["pole_shift"] is None else f"{r['pole_shift']:.2e}"
            lines.append(f"| {r['N_mom']} | {r['degree']} | {r['E']:.4g} | "
                         f"{delta} | {shift} | "
                         f"{'yes' if r['converged'] else 'no'} |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE", path, flush = True)


def main(rescan = False, prefixes = None, method = "block_sp",
         baseline = False):
    ensure_dir(os.path.dirname(JSON))
    runlist = list(prefixes or RUNLIST)
    if baseline:
        raw_base = {p: scan_baseline(p, method = method) for p in runlist}
        with open(BASE_JSON, "w") as f:
            json.dump(raw_base, f, indent = 2)
        print("WROTE", BASE_JSON, flush = True)
        write_baseline_markdown(raw_base, BASE_MD)
    if rescan or not os.path.exists(JSON):
        raw = {p: scan_config(p, method = method) for p in runlist}
    else:
        with open(JSON) as f:
            cached = json.load(f)
        raw = {p: cached.get(p, scan_config(p, method = method)) for p in runlist}
    with open(JSON, "w") as f:
        json.dump(raw, f, indent = 2)
    print("WROTE", JSON, flush = True)
    write_markdown(raw, MD)


# Define the running demo list (the Pade scan's, plus the verification model)
RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-strong_tunneling",
    "E-fast_bath",
    "F-slow_bath",
    "G-lowT",
    "H-highT",
    "I-weak_coupling",
    "J-strong_coupling",
    "K-linear_quad",
]
VERIFICATION = ["CF-verification"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "CDF convergence scan.")
    ap.add_argument("--rescan", action = "store_true",
                    help = "rescan instead of reusing the JSON cache")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "configs to scan (default: RUNLIST + CF-verification)")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    ap.add_argument("--baseline", action = "store_true",
                    help = "regenerate the corrected-series reference curves")
    args = ap.parse_args()
    main(rescan = args.rescan,
         prefixes = args.prefix if args.prefix else RUNLIST + VERIFICATION,
         method = args.method, baseline = args.baseline)

# %%
