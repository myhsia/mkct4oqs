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

The single parameter is ``-nmax``, the number of moments consumed; the denominator
degree is chosen inside the family (``n_coef - 10``, see
:func:`mkct_rational.baryfit.default_degree`).

Run from ``./source`` with the ``mkct`` environment active::

    python bary.py                                # whole RUNLIST, all moments
    python bary.py -prefix A-base_line            # one config
    python bary.py -prefix A-base_line -nmax 18   # consume 18 moments
    python bary.py -prefix CF-verification -moments symbolic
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


def write_orders(prefix, depths, moments = mkct.BARY_MOMENTS, degree = None,
                 cases = None):
    """Cache the matrix at several depths for **every** case: ``<case>:N<depth>``.

    One ``(t, C)`` per case and depth, the ``corr_<method>_orders.npz`` convention, so
    ``FIG9`` draws one curve per depth without re-solving and without touching the
    production archive.  The cases are the four physical ones the moment archive
    holds, not ``qhm`` alone: only the *reference* is quantum-harmonic, so the other
    three are drawn without one.

    With ``degree`` set the denominator is held there instead of following the rule
    and the archive is written as ``corrmat_bary_fixedL.npz``: that is the
    measurement which separates "more information" from "the rule catching up".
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
                                                int(depth), degree)
            except Exception as exc:
                print(f"[bary] {prefix} {case} N={depth}: {type(exc).__name__}",
                      flush = True)
                continue
            series[f"{case}:N{int(depth)}"] = (t, C)
        print(f"[bary] {prefix} {case}: {len(depths)} depths", flush = True)
    name = ("corrmat_bary_fixedL.npz" if degree is not None
            else "corrmat_bary_orders.npz")
    save_group(series, "./output/data/" + prefix, name,
               identifier = r"$\mathcal{C}(t)$",
               branch = mkct.BASIS, component = mkct.BASIS, compress = True)
    print(f"[bary] {prefix}: {name} {len(series)} series "
          f"({', '.join(wanted)})", flush = True)


def write_degrees(prefix, degrees, moments = mkct.BARY_MOMENTS, cases = None):
    """Cache the matrix at several degrees for every case: ``<case>:L<degree>``.

    The moment set is the full archive -- the information is held fixed and only the
    model size varies -- so this is the figure that shows the degree ladder has an
    optimum rather than a monotone trend.
    """
    params = load_config(prefix)
    T = parse_xlims(params["xlims_calc"], reorder = True)[0][1]
    wanted = list(cases) if cases else cases_with_moments(prefix, moments)
    series = {}
    for case in wanted:
        for degree in degrees:
            try:
                t, C = mkct.load_and_solve_bary(params, prefix, case, "matrix",
                                                mkct.TF * T, T, mkct.DT, moments,
                                                None, int(degree))
            except Exception as exc:
                print(f"[bary] {prefix} {case} L={degree}: {type(exc).__name__}",
                      flush = True)
                continue
            series[f"{case}:L{int(degree)}"] = (t, C)
        print(f"[bary] {prefix} {case}: {len(degrees)} degrees", flush = True)
    save_group(series, "./output/data/" + prefix, "corrmat_bary_degrees.npz",
               identifier = r"$\mathcal{C}(t)$",
               branch = mkct.BASIS, component = mkct.BASIS, compress = True)
    print(f"[bary] {prefix}: corrmat_bary_degrees.npz {len(series)} series "
          f"({', '.join(wanted)})", flush = True)


def main(prefixes = None, moments = mkct.BARY_MOMENTS, nmax = None):
    """Solve each config and write ``corrmat_bary.npz`` beside its moments."""
    for prefix in (prefixes or mkct.RUNLIST):
        names = [n for n in mkct.VARIANTS
                 if n in mkct.cases_present(prefix, moments, "matrix")]
        if not names:
            print(f"[bary] {prefix}: no matrix moments, skipped", flush = True)
            continue
        mkct.main(prefix = prefix, variants = names, method = "bary",
                  moments_method = moments, nmax = nmax)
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
    ap.add_argument("-depths", nargs = "+", type = int, default = None,
                    help = "cache the matrix at these depths instead, as "
                           "corrmat_bary_orders.npz (for FIG9)")
    ap.add_argument("-fixed-l", type = int, default = None,
                    help = "with -depths: hold the denominator at this degree "
                           "and cache corrmat_bary_fixedL.npz")
    ap.add_argument("-case", nargs = "+", default = None,
                    help = "cases to cache (default: every case the archive holds)")
    ap.add_argument("-degrees", nargs = "+", type = int, default = None,
                    help = "cache the matrix at these denominator degrees at the "
                           "full moment set, as corrmat_bary_degrees.npz (for FIG10)")
    args = ap.parse_args()
    if args.depths:
        for prefix in (args.prefix or ["A-base_line", "C-fast_bath"]):
            write_orders(prefix, args.depths, moments = args.moments,
                         degree = args.fixed_l, cases = args.case)
    elif args.degrees:
        for prefix in (args.prefix or ["A-base_line", "C-fast_bath"]):
            write_degrees(prefix, args.degrees, moments = args.moments,
                          cases = args.case)
    else:
        main(prefixes = args.prefix, moments = args.moments, nmax = args.nmax)

# %%
