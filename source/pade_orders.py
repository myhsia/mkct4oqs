# %%
"""Cache the Padé-convergence curves for the talks figure ``FIG2``.

The plots live in the companion ``talks`` repository and must not solve the
GQME.  This driver solves the selected QHM matrix orders once and writes
``output/data/<prefix>/corrmat_pade_orders.npz`` in the grouped schema used by
``talks/plot/FIG2@pade_conv.py`` (one ``(t, C)`` per ``<case>:m<m>n<n>``).

Usage (from ``./source``)::

    python pade_orders.py                         # A-base_line, scan-selected orders
    python pade_orders.py -picks 7 15 6 12        # explicit (m, n) pairs
"""
# %%
import argparse
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import numpy as np

from fsutils import load_config, load_moments, moments_filename, parse_xlims, save_group
from mkct_pade.mkct_solver import MKCT_solver

PREFIX = "A-base_line"
CASE = "qhm"
METHOD = "block_sp"
SCAN_JSON = "./output/pade_scan_results.json"
CAP = 10.0
ORDERS_FILE = "corrmat_pade_orders.npz"


def load_scan(prefix = PREFIX, path = SCAN_JSON):
    """The feasible scan pairs for ``prefix`` (infeasible ones dropped)."""
    with open(path) as f:
        raw = json.load(f)
    return [r for r in raw[prefix] if r["E"] is not None]


def select_orders(rows):
    """Best-ranked pair plus two others spanning the bounded error range."""
    rows = sorted(rows, key = lambda r: r["E"])
    bounded = [r for r in rows if r["E"] <= CAP * rows[0]["E"]]
    idx = sorted({0, len(bounded) // 2, len(bounded) - 1})
    return [(bounded[i]["m"], bounded[i]["n"]) for i in idx]


def solve_orders(prefix, case, picks, method = METHOD):
    """Solve the QGME at each ``(m, n)`` and return the series mapping."""
    params = load_config(prefix)
    xlims = parse_xlims(params["xlims_calc"], reorder = True)
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(method, "matrix"))[case]
    solver = MKCT_solver.init(moments, rescale = params["scale"])
    series = {}
    for m, n in picks:
        t, corr = solver.solve_pade(
            tf = 20 * xlims[0][1],
            tfout = xlims[0][1],
            dt = 0.01,
            kernel_order = 1,
            pade_order = (m, n),
            conv_domain = "time",
            pade_backend = "scipy",
            rtol = 1e-8)
        series[f"{case}:m{m}n{n}"] = (t, corr)
        print(f"[pade_orders] {prefix} {case} [{m}/{n}]", flush = True)
    return series


def main(prefix = PREFIX, case = CASE, method = METHOD, picks = None):
    rows = load_scan(prefix)
    orders = picks or select_orders(rows)
    series = solve_orders(prefix, case, orders, method)
    save_group(series, "./output/data/" + prefix, ORDERS_FILE,
               identifier = r"$\mathcal{C}(t)$",
               branch = ("00", "01", "10", "11"),
               component = ("00", "01", "10", "11"),
               compress = True)
    print(f"[pade_orders] {prefix}: {ORDERS_FILE} {len(series)} series", flush = True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Padé-order curve cache (for talks FIG2).")
    ap.add_argument("-prefix", default = PREFIX,
                    help = "config to cache (default: %(default)s)")
    ap.add_argument("-case", default = CASE,
                    help = "bath case to cache (default: %(default)s)")
    ap.add_argument("-method", type = str, default = METHOD,
                    choices = ["block_sp", "symbolic"],
                    help = "moment engine to read (default: %(default)s)")
    ap.add_argument("-picks", type = int, nargs = "+", default = None,
                    help = "explicit orders as m n m n ... (default: scan rule)")
    args = ap.parse_args()
    pairs = (list(zip(args.picks[::2], args.picks[1::2]))
             if args.picks else None)
    main(prefix = args.prefix, case = args.case, method = args.method, picks = pairs)
