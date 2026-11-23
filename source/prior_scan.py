# %%
"""The prior spread: how far do the moments determine the correlation function?

Four completions of the *same* moment sequence are pushed through the same metric
(relative L2 of the scalar autocorrelation over ``[0, tf]``):

- ``pade``    -- the diagonal ``[L/L]`` Padé of the Taylor series (``L = N//2``);
- ``jf``      -- the Jacobi continued fraction, level 0 (no terminator);
- ``jf_tail`` -- the same with the constant-tail terminator;
- ``maxent``  -- the maximum-entropy density of :mod:`mkct_prior.maxent`.

The point is the **spread**: all four match the same moments, so their pairwise
disagreement is a lower bound on what the moment set leaves undetermined.  If that
spread is much larger than the best method's error, the accuracy is prior-driven,
not information-driven, and no amount of method tuning will move it.

``maxent`` also reports its ladder (error and band against the moments consumed),
because a parameter only earns its place if the result converges in it.

Writes ``output/prior_scan.json`` (``{prefix: {method: {...}}}``) and
``output/prior_scan.md``.
"""
# %%
import argparse
import json
import math
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import numpy as np

from corrmat import observables
from fsutils import (ensure_dir, load_config, load_group, load_moments,
                     moments_filename, parse_xlims)
from mkct_cdfit.fraction import horner, pade_denominator, pade_numerator
from mkct_cdfit.jfraction import (coefficients, evaluate, frequency_moments,
                                  jf_from_moments, spectral_density)
from mkct_prior.maxent import correlation as maxent_curve

JSON = "./output/prior_scan.json"
MD = "./output/prior_scan.md"
#: The terminator's grid and cut regularisation (the ``jf_scan`` convention).
TAIL, ETA = "sqrt", 0.06
GRID = np.linspace(-140.0, 140.0, 8001)
#: The MaxEnt ladder: the depths its error is reported at.
LADDER = (6, 10, 14, 18, 22, 25)


def resolve_method(prefix, method, data_dir = "./output/data"):
    for candidate in (method, "symbolic" if method != "symbolic" else "block_sp"):
        path = os.path.join(data_dir, prefix, moments_filename(candidate, "scalar"))
        if os.path.exists(path):
            return candidate
    return method


def relative(curve, ref, win):
    return 100.0 * float(np.linalg.norm(curve - ref[win])
                         / np.linalg.norm(ref[win]))


def pade_curve(mom, tau, levels = None):
    """The diagonal ``[L/L]`` Padé of the Taylor series in the stored variable."""
    om = np.asarray(mom, dtype = np.complex128)
    series = np.concatenate(([1.0 + 0j],
                             om / np.array([float(math.factorial(n + 1))
                                            for n in range(len(om))])))
    n = len(series)
    degree = ((n - 1) // 2) if levels is None else int(levels)
    degree = max(1, min(degree, n - 1))
    den = pade_denominator(series, degree)
    return horner(pade_numerator(series, den), tau) / horner(den, tau)


def pade_family(series, tau, ref, win):
    """The one-knob Padé family: denominator degree ``L``, numerator ``N-1-L``.

    ``L`` is the single knob; the record's proper regime is ``L >= N - 1 - L``
    (a denominator longer than the numerator).  The whole ladder is returned so the
    *chosen* member is visible: selecting the best of it is the scan the fitted
    method replaces, and the spread across it is what the moment set leaves open.
    """
    rows = []
    n = len(series)
    for degree in range(max(1, n // 2), n):
        try:
            den = pade_denominator(series, degree)
            curve = horner(pade_numerator(series, den), tau) / horner(den, tau)
            rows.append({"den": int(degree), "num": int(n - 1 - degree),
                         "E": relative(curve, ref, win)})
        except Exception:
            continue
    return rows


def scan_config(prefix, method = "block_sp", data_dir = "./output/data"):
    params = load_config(prefix)
    scale = params["scale"]
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    directory = os.path.join(data_dir, prefix) + os.sep
    method = resolve_method(prefix, method, data_dir)
    mom = load_moments(directory + moments_filename(method, "scalar"))["qhm"]
    if not os.path.exists(directory + "corrmat_heom.npz"):
        print(f"[{prefix}] no HEOM reference: skipped", flush = True)
        return None
    t_ref, ref = load_group(directory + "corrmat_heom.npz")[0]["qhm"]
    ref = observables(ref)["corr"]
    win = t_ref <= tf * (1.0 + 1e-9)
    tau = t_ref[win] / scale
    nu = frequency_moments(mom)
    levels = max(1, mom.shape[0] // 2 - 1)

    curves = {}
    curves["pade"] = pade_curve(mom, tau)
    curves["jf"] = jf_from_moments(mom, kernel = False)(tau)
    alpha, beta, _ = __import__("mkct_cdfit.jfraction", fromlist = ["coefficients"]) \
        .coefficients(nu, levels + 1)
    rho = spectral_density(alpha, beta, GRID, ETA, levels = levels, model = TAIL)
    curves["jf_tail"] = evaluate(tau, GRID, rho * (GRID[1] - GRID[0]))
    curve_me, solved = maxent_curve(nu, tau, levels = levels)
    curves["maxent"] = curve_me

    out = {name: {"E": relative(curve, ref, win)} for name, curve in curves.items()}
    out["maxent"].update({"width": solved["width"], "residual": solved["residual"],
                          "levels": solved["levels"]})
    names = list(curves)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = curves[names[i]], curves[names[j]]
            den = max(float(np.linalg.norm(b)), 1e-30)
            pairs.append({"a": names[i], "b": names[j],
                          "spread": 100.0 * float(np.linalg.norm(a - b) / den)})
    out["spread"] = pairs
    series = np.concatenate(([1.0 + 0j],
                             mom / np.array([float(math.factorial(n + 1))
                                             for n in range(len(mom))])))
    family = pade_family(series, tau, ref, win)
    if family:
        best = min(family, key = lambda r: r["E"])
        out["pade_family"] = {"best": best, "ladder": family,
                              "worst": max(r["E"] for r in family)}
    ladder = []
    for n in LADDER:
        if n > mom.shape[0]:
            continue
        lv = max(1, n // 2 - 1)
        curve, solved = maxent_curve(nu[:n], tau, levels = lv)
        ladder.append({"N_mom": int(n), "levels": int(lv),
                       "width": float(solved["width"]),
                       "residual": float(solved["residual"]),
                       "E": relative(curve, ref, win)})
    out["maxent_ladder"] = ladder
    print(f"[{prefix}] " + ", ".join(f"{k} {v['E']:.3g}"
                                     for k, v in out.items()
                                     if isinstance(v, dict) and "E" in v),
          flush = True)
    return out


def write_markdown(raw, path):
    lines = [
        "# Prior spread of the moment sequence", "",
        "Four completions of the same moments, one metric: the relative L2 error of "
        "the scalar autocorrelation in percent over `[0, tf]`.  All four match the "
        "moments, so their *pairwise* spread is what the moments leave undetermined.",
        "",
        "| config | pade [L/L] | jf | jf + tail | maxent | max spread |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for prefix, row in raw.items():
        if row is None:
            continue
        cells = []
        for name in ("pade", "jf", "jf_tail", "maxent"):
            e = row.get(name, {}).get("E")
            cells.append("--" if e is None else f"{e:.4g}")
        widest = max((p["spread"] for p in row["spread"]), default = 0.0)
        lines.append(f"| {prefix} | " + " | ".join(cells) + f" | {widest:.3g} |")
    lines += ["", "## The one-knob Padé family (denominator degree `L`)", "",
              "`L` is the single knob and the numerator degree is `N-1-L`; the "
              "proper regime is `L >= N-1-L`.  The best member is *chosen with "
              "hindsight* from the ladder, which is exactly the scan the fitted "
              "method replaces — and the spread across the ladder is what the "
              "moments leave open.", "",
              "| config | range of L | best (L, M) | best E (%) | worst E (%) |",
              "|---|---|---|---:|---:|"]
    for prefix, row in raw.items():
        if row is None or "pade_family" not in row:
            continue
        fam = row["pade_family"]
        ladder = fam["ladder"]
        lines.append(f"| {prefix} | {ladder[0]['den']}..{ladder[-1]['den']} | "
                     f"({fam['best']['den']}, {fam['best']['num']}) | "
                     f"{fam['best']['E']:.4g} | {fam['worst']:.4g} |")
    lines += ["", "## The MaxEnt ladder (error against the moments consumed)", "",
              "`levels` is the number of constraints, `width` the band it was solved "
              "on, `residual` the moment mismatch of the solve.", "",
              "| config | N_mom | levels | width | residual | E (%) |",
              "|---|---:|---:|---:|---:|---:|"]
    for prefix, row in raw.items():
        if row is None:
            continue
        for step in row.get("maxent_ladder", []):
            lines.append(f"| {prefix} | {step['N_mom']} | {step['levels']} | "
                         f"{step['width']:.3g} | {step['residual']:.1e} | "
                         f"{step['E']:.4g} |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE", path, flush = True)


RUNLIST = ["A-base_line", "E-fast_bath", "CF-verification"]
VERIFICATION = ["CF-verification"]


def main(prefixes = None, method = "block_sp"):
    runlist = list(prefixes or RUNLIST)
    raw = {p: scan_config(p, method = method) for p in runlist}
    with open(JSON, "w") as f:
        json.dump(raw, f, indent = 2)
    print("WROTE", JSON, flush = True)
    write_markdown(raw, MD)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Prior spread of the moments.")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "configs to scan (default: A-base_line, "
                           "E-fast_bath, CF-verification)")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "scalar moment engine to read (default: %(default)s)")
    args = ap.parse_args()
    main(prefixes = args.prefix, method = args.method)

# %%
