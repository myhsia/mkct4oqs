# %%
"""J-fraction convergence scan: the correlation function rebuilt from the
frequency-variable continued fraction, against HEOM.

The object is the published article's: one scalar autocorrelation, reconstructed
by the Jacobi continued fraction of its own moment sequence (see
``library/mkct_cdfit/jfraction.py``).  The single parameter is the number of
moments consumed, exactly as for the ``cdfit`` scan, so the two curves share an
abscissa.  The fraction is the **correlation's** own (level 0, mass one); the
kernel's fraction drops level 0 and carries the opposite sign, and it is not
scored here because no reference kernel is archived.

The reference is the ``sigma_x`` autocorrelation of the HEOM basis matrix,
``(C_00 - C_01 - C_10 + C_11) / 2``, normalised by its initial value, i.e. the
same contraction ``dressed.py`` uses.  The metric is the relative L2 error of the
curve in percent over the config's own ``[0, tf]``; it is *not* the matrix
Frobenius error of the ``cdfit`` scan, and the two numbers are therefore only
comparable when both objects have been scored on the same curve.

Writes ``output/jf_scan_results.json`` (``{prefix: [{N_mom, E, N_quad, tf}]}``)
and ``output/jf_scan.md``.

Run from ``./source`` with the ``mkct`` environment active:

    python jf_scan.py -prefix A-base_line E-fast_bath CF-verification
"""
# %%
import argparse
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import numpy as np

from fsutils import (ensure_dir, load_config, load_group, load_moments,
                     moments_filename, parse_xlims)
from mkct_cdfit.jfraction import (coefficients, evaluate, frequency_moments,
                                  jf_from_moments, spectral_density)

#: Shallowest depth: three quadrature levels, i.e. six moments plus the zeroth.
MIN_NMOM = 6
#: Output paths.
JSON = "./output/jf_scan_results.json"
TAIL_JSON = "./output/jf_scan_terminated.json"
MD = "./output/jf_scan.md"
#: The terminator: the constant tail (square-root cut), its regularisation, and the
#: spectral grid the density is sampled on.
TAIL, ETA = "sqrt", 0.06
GRID = np.linspace(-140.0, 140.0, 8001)
#: Display cutoff of the markdown (a depth above this is a rejected variant).
MAX_ERR_PCT = 1e3


def resolve_method(prefix, method, data_dir = "./output/data"):
    """The scalar moment engine the archive actually holds for ``prefix``."""
    for candidate in (method, "symbolic" if method != "symbolic" else "block_sp"):
        path = os.path.join(data_dir, prefix, moments_filename(candidate, "scalar"))
        if os.path.exists(path):
            return candidate
    return method


def scalar_reference(directory):
    """The autocorrelation the scalar moments describe, from the HEOM matrix.

    ``corrmat.observables`` is the one canonical contraction (``A = sigma_x``,
    ``B rho(0) = sigma_x |0><0|``), and it normalises the curve to one at
    ``t = 0``; the scalar moment projection is that same object (``moments.py``
    uses ``basis_mono = Pauli("x")`` and ``sigma_0_mono = |0><0|``).
    """
    from corrmat import observables

    t, corr = load_group(os.path.join(directory, "corrmat_heom.npz"))[0]["qhm"]
    return t, observables(corr)["corr"]


def scan_config(prefix, method = "block_sp", data_dir = "./output/data"):
    """One row per depth: the L2 error of the reconstructed autocorrelation."""
    params = load_config(prefix)
    scale = params["scale"]
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    directory = os.path.join(data_dir, prefix) + os.sep
    method = resolve_method(prefix, method, data_dir)
    mom = load_moments(directory + moments_filename(method, "scalar"))["qhm"]
    if not os.path.exists(directory + "corrmat_heom.npz"):
        print(f"[{prefix}] no HEOM reference: skipped", flush = True)
        return []
    t_ref, ref = scalar_reference(directory)
    win = t_ref <= tf * (1.0 + 1e-9)

    rows = []
    for n_mom in range(MIN_NMOM, mom.shape[0] + 1):
        row = {"N_mom": int(n_mom), "E": None, "N_quad": None,
               "levels": None, "real_defect": None, "tf": float(tf)}
        try:
            frac = jf_from_moments(mom[:n_mom], kernel = False)
            # the stored moments live in the rescaled time: C_stored(tau) =
            # C_phys(rescale * tau), so the curve is evaluated at tau = t/rescale
            curve = frac(t_ref[win] / scale)
            error = 100.0 * float(np.linalg.norm(curve - ref[win])
                                  / np.linalg.norm(ref[win]))
            if np.isfinite(error):
                row["E"] = float(error)
                row["N_quad"] = int(frac.levels)
                row["levels"] = int(frac.state["levels_per_element"][0][0])
                row["real_defect"] = float(frac.state["real_defect"])
        except Exception:
            row["E"] = None
        rows.append(row)
    print(f"[{prefix}] N={mom.shape[0]} depths={len(rows)} "
          f"E(N_last)={rows[-1]['E']} levels={rows[-1]['N_quad']}", flush = True)
    return rows


def terminated_config(prefix, method = "block_sp", data_dir = "./output/data",
                      eta = ETA, model = TAIL):
    """The full-depth curve rebuilt from the *terminated* density.

    The ladder is extended past the last measured level by a constant tail, which
    turns the tail into a square-root branch point: the density is then continuous,
    so the curve decays.  Both the depth and the tail parameters stay functions of
    the measured coefficients, so this is still one knob; it is the terminator the
    class permits and the finite Gauss rule cannot provide.
    """
    params = load_config(prefix)
    scale = params["scale"]
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    directory = os.path.join(data_dir, prefix) + os.sep
    method = resolve_method(prefix, method, data_dir)
    mom = load_moments(directory + moments_filename(method, "scalar"))["qhm"]
    t_ref, ref = scalar_reference(directory)
    win = t_ref <= tf * (1.0 + 1e-9)
    levels = (mom.shape[0] - 1) // 2
    alpha, beta, _ = coefficients(frequency_moments(mom), levels + 1)
    rho = spectral_density(alpha, beta, GRID, eta, levels = levels, model = model)
    dw = GRID[1] - GRID[0]
    curve = evaluate(t_ref[win] / scale, GRID, rho * dw)
    return {"levels": int(levels), "eta": float(eta), "model": model,
            "mass": float(rho.sum() * dw), "min_rho": float(rho.min()),
            "E": 100.0 * float(np.linalg.norm(curve - ref[win])
                               / np.linalg.norm(ref[win]))}


def write_markdown(raw, path, verification = ("CF-verification",), tail = None):
    """Per-config tables of the curve; the JSON is the source of truth."""
    raw = {p: rows for p, rows in raw.items() if rows}
    lines = [
        "# J-fraction convergence scan (scalar autocorrelation vs HEOM)", "",
        "The kernel's moment sequence is a Stieltjes sequence once it is taken in "
        "the frequency variable (`nu_n = (-i)^n Omega_n`, real, positive Hankel, "
        "positive `beta_n`), so the Jacobi continued fraction is available and "
        "every truncation keeps the class.  `E` is the relative L2 error of the "
        "reconstructed `sigma_x` autocorrelation in percent over `[0, tf]`; it is "
        "a **curve** metric, not the matrix Frobenius error of the `cdfit` scan.",
        "",
        "`N_quad` is the number of quadrature nodes the fraction supplied, "
        "`levels` the per-element usable coefficient count (it can be smaller "
        "when the archived precision stops supporting the recurrence), and "
        "`defect` the rotation residual `max|Im nu| / max|nu|` (zero when the "
        "convention is right).", "",
        "| config | N_mom (max) | E there (%) | min E (%) | at N_mom | N_quad |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for prefix, rows in raw.items():
        feas = [r for r in rows if r["E"] is not None]
        last = rows[-1]
        tag = " ^" if prefix in verification else ""
        if not feas:
            lines.append(f"| {prefix}{tag} | {last['N_mom']} | -- | -- | -- | -- |")
            continue
        best = min(feas, key = lambda r: r["E"])
        at_last = "--" if last["E"] is None else f"{last['E']:.4g}"
        lines.append(f"| {prefix}{tag} | {last['N_mom']} | {at_last} | "
                     f"{best['E']:.4g} | {best['N_mom']} | {last['N_quad']} |")
    if verification:
        lines += ["", "^ verification-only: the published article's model, its "
                      "populations do not move, and it is in no manuscript figure."]
    for prefix, rows in raw.items():
        lines += ["", f"## {prefix}", "",
                  "| N_mom | N_quad | E (%) | defect |", "|---:|---:|---:|---:|"]
        for r in rows:
            if r["E"] is None or r["E"] > MAX_ERR_PCT:
                continue
            defect = "--" if r["real_defect"] is None else f"{r['real_defect']:.1e}"
            lines.append(f"| {r['N_mom']} | {r['N_quad']} | {r['E']:.4g} | "
                         f"{defect} |")
    extra = []
    if tail:
        extra += ["", "## The terminator (full depth, constant tail)", "",
                  "The ladder is extended past the last measured level by a "
                  "constant tail, which replaces the tail's poles with a "
                  "square-root cut: the density becomes continuous and the curve "
                  "decays.  `mass` = `int rho` (one for the correlation), `min` the "
                  "smallest density on the grid (a negative value would invalidate "
                  "the terminator), `eta` the cut regularisation.", "",
                  "| config | levels | eta | mass | min rho | E (%) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for prefix, row in tail.items():
            extra.append(f"| {prefix} | {row['levels']} | {row['eta']:.2f} | "
                         f"{row['mass']:.4f} | {row['min_rho']:.1e} | "
                         f"{row['E']:.4g} |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines + extra) + "\n")
    print("WROTE", path, flush = True)


def main(prefixes = None, method = "block_sp"):
    runlist = list(prefixes or RUNLIST + VERIFICATION)
    raw = {p: scan_config(p, method = method) for p in runlist}
    tail = {p: terminated_config(p, method = method) for p in runlist
            if raw.get(p)}
    ensure_dir(os.path.dirname(JSON))
    with open(JSON, "w") as f:
        json.dump(raw, f, indent = 2)
    with open(TAIL_JSON, "w") as f:
        json.dump(tail, f, indent = 2)
    print("WROTE", JSON, TAIL_JSON, flush = True)
    write_markdown(raw, MD, tail = tail)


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
    ap = argparse.ArgumentParser(description = "J-fraction convergence scan.")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "configs to scan (default: RUNLIST + CF-verification)")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "scalar moment engine to read (default: %(default)s)")
    args = ap.parse_args()
    main(prefixes = args.prefix, method = args.method)

# %%
