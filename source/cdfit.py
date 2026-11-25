# %%
"""CDF driver: the basis correlation matrix from the common-denominator kernel.

For each config in ``mkct.py``'s ``RUNLIST`` this solves the matrix GQME with the
memory kernel reconstructed as **one** rational function of time shared by the
whole 4x4 kernel — a single denominator (one pole set) and a numerator per
element from the Pade equations, see ``library/mkct_cdfit/fraction.py`` and
``library/mkct_cdfit/PLAN.md``.  The moments are the default engine's archive
(``cdfit`` is a kernel construction, not a moment engine), the march is the same
``MoriGQMESolver``, and the result is written as ``corrmat_cdfit.npz`` in the usual
grouped schema, so ``FIG0``/``FIG3``/``FIG4`` pick the method up unchanged.

The construction is a common-denominator *rational fit*: the numerators are the
moment Pade equations, the shared denominator is fitted (``library/mkct_cdfit/PLAN.md``
records why the moment-only continued fraction does not work for this generator).

This is a front end to ``mkct.py``: that module owns the run list, the case
styles and the archive writing, and ``-method cdfit`` is the same code path.
Run from ``./source`` with the ``mkct`` environment active::

    python cdfit.py                               # whole RUNLIST, all moments
    python cdfit.py -prefix A-base_line           # one config
    python cdfit.py -prefix A-base_line -nmax 18  # consume 18 moments

The single parameter is ``-nmax``, the number of moments consumed; the
denominator degree is chosen inside the family (``library/mkct_cdfit/PLAN.md``).
"""
# %%
import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import mkct


def main(prefixes = None, moments = mkct.CDFIT_MOMENTS, nmax = None):
    """Solve each config and write ``corrmat_cdfit.npz`` beside its moments."""
    for prefix in (prefixes or mkct.RUNLIST):
        names = [n for n in mkct.VARIANTS
                 if n in mkct.cases_present(prefix, moments, "matrix")]
        if not names:
            print(f"[cdfit] {prefix}: no matrix moments, skipped", flush = True)
            continue
        mkct.main(prefix = prefix, variants = names, method = "cdfit",
                  moments_method = moments, nmax = nmax)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "CDF solver.")
    ap.add_argument("-prefix", type = str, default = None,
                    help = "run a single config (default: the whole RUNLIST)")
    ap.add_argument("-moments", type = str, default = mkct.CDFIT_MOMENTS,
                    choices = ["symbolic", "block_sp"],
                    help = "moment archive to read (default: %(default)s)")
    ap.add_argument("-nmax", type = int, default = None,
                    help = "the CF parameter: consume the first N moments "
                           "(default: the whole archive)")
    args = ap.parse_args()
    main(prefixes = [args.prefix] if args.prefix else None,
         moments = args.moments, nmax = args.nmax)

# %%
