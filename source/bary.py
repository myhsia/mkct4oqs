# %%
"""Bary driver: the basis correlation matrix from the shared barycentric kernel.

A front end to :mod:`mkct` -- that module owns the run list, the case styles and the
archive writing, and ``-method bary`` is the same code path.  The memory kernel is
reconstructed as **one** rational function of time shared by the whole 4x4 kernel
(one denominator, hence one pole set), with the denominator placed by vector AAA in
barycentric form: see ``library/mkct_rational/baryfit.py``.  The moments are the default
engine's archive (``bary`` is a kernel construction, not a moment engine), the march
is the same ``MoriGQMESolver``, and the result is written as ``corrmat_bary.npz`` in
the usual grouped schema, so ``FIG0``/``FIG3``/``FIG4`` pick the method up unchanged
once ``bary`` is in ``corrmat.METHODS``.

The single parameter is ``-nmax``, the number of moments consumed (or the
config key ``Bary_nmax``; the flag overrides it), and the denominator
degree is chosen inside the family (``n_coef - 10``, see
:func:`mkct_rational.baryfit.default_degree`), or pinned for one config by the
optional ``Bary_degree`` key in its YAML (``G-linear_quad`` uses 10; the rule's
5 blows up on its 17-moment quadratic archive).

Run from ``./source`` with the ``mkct`` environment active::

    python bary.py                                # whole RUNLIST, all moments
    python bary.py -prefix A-base_line            # one config
    python bary.py -prefix A-base_line -nmax 18   # consume 18 moments
"""
# %%
import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import numpy as np

import mkct
from fsutils import load_config, parse_xlims, save_group


def cases_with_moments(prefix, moments = mkct.BARY_MOMENTS) -> list:
    """The cases the matrix archive holds, in the canonical order."""
    present = mkct.cases_present(prefix, moments, "matrix")
    return [n for n in mkct.VARIANTS if n in present]


def write_orders(prefix, depths, moments = mkct.BARY_MOMENTS, cases = None):
    """Cache the matrix at several depths for **every** case: ``<case>:N<depth>``.

    One ``(t, C)`` per case and depth, the ``corr_<method>_orders.npz`` convention, so
    ``FIG6`` draws one curve per depth without re-solving and without touching the
    production archive.  The cases are the four physical ones the moment archive
    holds, not ``qhm`` alone: only the *reference* is quantum-harmonic, so the other
    three are drawn without one.
    """
    params = load_config(prefix)
    T = parse_xlims(params["xlims_calc"], reorder = True)[0][1]
    wanted = list(cases) if cases else cases_with_moments(prefix, moments)
    series, levels = {}, {}
    for case in wanted:
        for depth in depths:
            try:
                t, C = mkct.load_and_solve_bary(params, prefix, case, "matrix",
                                                mkct.TF * T, T, mkct.DT, moments,
                                                int(depth))
            except Exception as exc:
                print(f"[bary] {prefix} {case} N={depth}: {type(exc).__name__}",
                      flush = True)
                continue
            series[f"{case}:N{int(depth)}"] = (t, C)
        print(f"[bary] {prefix} {case}: {len(depths)} depths", flush = True)
    name = "corrmat_bary_orders.npz"
    save_group(series, "./output/data/" + prefix, name,
               identifier = r"$\mathcal{C}(t)$",
               branch = mkct.BASIS, component = mkct.BASIS, compress = True)
    print(f"[bary] {prefix}: {name} {len(series)} series "
          f"({', '.join(wanted)})", flush = True)


def main(prefixes = None, moments = mkct.BARY_MOMENTS, nmax = None,
         degree = None):
    """Solve each config and write ``corrmat_bary.npz`` beside its moments."""
    for prefix in (prefixes or mkct.RUNLIST):
        names = [n for n in mkct.VARIANTS
                 if n in mkct.cases_present(prefix, moments, "matrix")]
        if not names:
            print(f"[bary] {prefix}: no matrix moments, skipped", flush = True)
            continue
        mkct.main(prefix = prefix, variants = names, method = "bary",
                  moments_method = moments, nmax = nmax, degree = degree)
        print(f"[bary] {prefix}: corrmat_bary.npz", flush = True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Barycentric kernel solver.")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "configs to solve (default: the whole RUNLIST)")
    ap.add_argument("-moments", type = str, default = mkct.BARY_MOMENTS,
                    choices = ["symbolic", "block_sp"],
                    help = "moment archive the kernel reads "
                           "(default: %(default)s)")
    ap.add_argument("-nmax", type = int, default = None,
                    help = "depth: consume the first N moments "
                           "(default: the whole archive)")
    ap.add_argument("-degree", type = int, default = None,
                    help = "pin the denominator degree instead of the rule "
                           "L = N - 11 (the value a degree scan chose)")
    ap.add_argument("-depths", nargs = "+", type = int, default = None,
                    help = "cache the matrix at these depths instead, as "
                           "corrmat_bary_orders.npz (for FIG6)")
    ap.add_argument("-case", nargs = "+", default = None,
                    help = "cases to cache (default: every case the archive holds)")
    args = ap.parse_args()
    if args.depths:
        for prefix in (args.prefix or ["A-base_line"]):
            write_orders(prefix, args.depths, moments = args.moments,
                         cases = args.case)
    else:
        main(prefixes = args.prefix, moments = args.moments, nmax = args.nmax,
             degree = args.degree)

# %%
