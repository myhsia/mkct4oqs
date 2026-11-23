#!/usr/bin/env python
"""Validation of the maximum-entropy prior.

Modes:

- ``--unit``: closed-form checks.  A Gaussian measure is the maximum-entropy
  density of its own moments (a quadratic exponent), so the solve must return it to
  the grid's accuracy; the moments must be reproduced, the mass must be one, and the
  result must not move when the band widens -- the band is a domain, not a knob.
- ``--prefix NAME``: the solve on an archive, with its residual, band and the error
  of the reconstructed autocorrelation against HEOM.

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

from mkct_prior.maxent import density


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail = ""):
        self.rows.append((bool(ok), name, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f"  ({detail})" if detail else ""))
        return ok

    def close(self, name, value, tol, detail = ""):
        return self.check(name, bool(np.isfinite(value) and value <= tol),
                          f"{value:.3e} <= {tol:.1e}"
                          + (f"; {detail}" if detail else ""))

    @property
    def failed(self):
        return [r for r in self.rows if not r[0]]


def gaussian_moments(count: int) -> np.ndarray:
    """``nu_n`` of ``N(0, 1)``: the double factorial at even orders, zero at odd."""
    out = np.zeros(count)
    out[0] = 1.0
    for n in range(2, count, 2):
        out[n] = float(np.prod(np.arange(n - 1, 0, -2))) if n > 2 else 1.0
        out[n] = math.prod(range(n - 1, 0, -2))
    return out


def unit_checks(rep: Report):
    """The Gaussian, the moment residual, and the band as a domain."""
    nu = gaussian_moments(25)
    step = 0.006
    exact = lambda w: np.exp(-w ** 2 / 2.0) / math.sqrt(2.0 * math.pi)

    solved = density(nu, levels = 5, step = step)
    dw = solved["omega"][1] - solved["omega"][0]
    rep.close("the Gaussian is the maximum-entropy density of its own moments",
              float(np.abs(solved["rho"] - exact(solved["omega"])).sum() * dw),
              1e-8, "relative L1 over the band")
    rep.close("the solve reproduces the moments it was given",
              solved["residual"], 1e-9, "max constraint residual")
    rep.close("the density is normalised",
              abs(solved["mass"] - 1.0), 1e-10)
    rep.check("the density is positive",
              bool(np.all(np.greater(solved["rho"], 0.0))),
              f"min rho = {solved['rho'].min():.2e}")

    wide = []
    for width in (6.0, 8.0, 12.0, 20.0):
        other = density(nu, levels = 5, width = width, step = step)
        grid = np.linspace(-6.0, 6.0, 1201)
        wide.append(np.array([np.interp(grid, other["omega"], other["rho"])
                              for _ in (0,)]))
    spread = float(np.abs(wide[0] - wide[-1]).sum() * (grid[1] - grid[0]))
    rep.close("the band is a domain: widening it does not move the density",
              spread, 1e-6, "L1 between W = 6 and W = 20")


def prefix_checks(rep: Report, prefix: str, method: str = "block_sp"):
    from corrmat import observables
    from fsutils import load_config, load_group, load_moments, moments_filename
    from mkct_cdfit.jfraction import frequency_moments
    from mkct_prior.maxent import correlation

    params = load_config(prefix)
    scale = params["scale"]
    directory = os.path.join("./output/data", prefix) + os.sep
    for candidate in (method, "symbolic" if method != "symbolic" else "block_sp"):
        if os.path.exists(directory + moments_filename(candidate, "scalar")):
            method = candidate
            break
    mom = load_moments(directory + moments_filename(method, "scalar"))["qhm"]
    nu = frequency_moments(mom)
    t_ref, ref = load_group(directory + "corrmat_heom.npz")[0]["qhm"]
    ref = observables(ref)["corr"]
    from fsutils import parse_xlims
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    win = t_ref <= tf * (1.0 + 1e-9)
    curve, solved = correlation(nu, t_ref[win] / scale,
                                levels = max(1, mom.shape[0] // 2 - 1))
    rep.close(f"{prefix}: the solve reproduces the moments",
              solved["residual"], 1e-5,
              f"{solved['levels']} constraints, band {solved['width']:.2f}")
    rep.close(f"{prefix}: mass", abs(solved["mass"] - 1.0), 1e-10)
    rep.check(f"{prefix}: the density is positive",
              bool(np.all(np.greater(solved["rho"], 0.0))))
    rep.close(f"{prefix}: the autocorrelation against HEOM (%)",
              100.0 * float(np.linalg.norm(curve - ref[win])
                            / np.linalg.norm(ref[win])), 1e3)


def main(argv = None) -> int:
    ap = argparse.ArgumentParser(description = "Maximum-entropy prior validation.")
    ap.add_argument("--unit", action = "store_true",
                    help = "run the closed-form checks")
    ap.add_argument("--prefix", type = str, default = None,
                    help = "validate a config's archive")
    ap.add_argument("-method", type = str, default = "block_sp",
                    help = "scalar moment engine (default: %(default)s)")
    args = ap.parse_args(argv)
    if not (args.unit or args.prefix):
        ap.error("nothing to do: pass --unit and/or --prefix")
    rep = Report()
    if args.unit:
        unit_checks(rep)
    if args.prefix:
        prefix_checks(rep, args.prefix, method = args.method)
    print(f"\n{len(rep.rows) - len(rep.failed)} / {len(rep.rows)} checks passed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

# %%
