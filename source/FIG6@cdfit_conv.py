# %%
"""Convergence of the memory kernel against the number of moments consumed.

Two panels' worth of information on one axes: for each configuration the
*diagonal* Pade order ``[m/m]`` (one parameter, ``m`` running) and the
*best-so-far* envelope of the two-parameter scan (the smallest error any
admissible pair reaching at most ``N`` moments achieves, i.e. what the order
scan buys when it is allowed to look at the answer).  Both read the cached scan
in ``output/pade_scan_results.json``, so no solve is repeated here.

When ``output/cdfit_scan_results.json`` exists (written by ``cdfit_scan.py``) the
continued-fraction curve is drawn on the same axes, one series per
configuration, its single parameter being the number of moments consumed.  The
figure is therefore ``cdfit_conv@<label>.pdf``, page 1 the 16:1 legend bar and page 2
the 16:9 body, and it does not need editing when the CF curve arrives.  (It is
not ``cdfit@``: ``FIG4@robustness.py`` names every per-method figure
``<method>@<prefix>.pdf``, and the method is registered as ``cdfit``, so the
two would collide.)

Usage:
    python FIG6@cf_conv.py [-prefix A-base_line] [-prefix2 E-fast_bath]
                           [-scan output/pade_scan_results.json]

``-scan`` points at the Pade cache the diagonal and envelope are read from.  The
default is the production scan; ``output/cf_baseline_results.json`` (written by
``cdfit_scan.py --baseline``) is the *corrected-series* reference, which is the
like-for-like comparison when the CF curve was built from the corrected Taylor
vector.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import ensure_dir                                   # noqa: E402
from pltools import GridPlt                                      # noqa: E402

SCAN_JSON = "./output/pade_scan_results.json"
CF_JSON   = "./output/cdfit_scan_results.json"
COLOR     = {"A-base_line": "C0", "E-fast_bath": "C3"}
STYLE     = {"diagonal": ("-", "o", "diagonal $[m/m]$"),
             "envelope": ("--", "s", "best-so-far"),
             "cdfit":    ("-.", "D", "cdfit")}
FS = 13


def load_scan(path = SCAN_JSON):
    """``{prefix: [{m, n, Nmax, E, tf}]}`` with the infeasible rows dropped."""
    with open(path) as f:
        raw = json.load(f)
    return {p: [r for r in rows if r["E"] is not None]
            for p, rows in raw.items()}


def diagonal_curve(rows):
    """``[m/m]``: error against the moments it consumes, ``2m + 2``."""
    by = {(r["m"], r["n"]): r["E"] for r in rows}
    pts = [(2 * m + 2, by[(m, m)]) for m in range(2, 40) if (m, m) in by]
    return np.array(pts).T if pts else (np.array([]), np.array([]))


def envelope_curve(rows):
    """Smallest error any pair reaching at most ``N`` moments achieves."""
    best, pts = np.inf, []
    for r in sorted(rows, key = lambda r: r["Nmax"]):
        best = min(best, r["E"])
        pts.append((r["Nmax"], best))
    pts = sorted(set(pts))
    return np.array(pts).T if pts else (np.array([]), np.array([]))


def load_cf(path = CF_JSON):
    """``{prefix: [(N_mom, E), ...]}`` from the CF scan, or ``{}`` when absent.

    The CF scan writes one row per order with the same metric as the Pade scan,
    so the two families share the axes: ``E`` is the relative Frobenius error in
    percent against HEOM over ``[0, tf]``.  A missing file is not an error: the
    figure states in the axes that the CF curve is pending.
    """
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for prefix, rows in raw.items():
        pts = [(r["N_mom"], r["E"]) for r in rows
               if r.get("E") is not None]
        if pts:
            out[prefix] = np.array(sorted(pts)).T
    return out


def main(prefixes = ("A-base_line", "E-fast_bath"), scan_path = SCAN_JSON):
    scan = load_scan(scan_path)
    cf = load_cf()
    missing = [p for p in prefixes if p not in scan]
    if missing:
        raise SystemExit("no scan rows for: " + ", ".join(missing))

    ensure_dir("./output/figures")
    fig = plt.figure(figsize = (GridPlt.W, GridPlt.H_BODY))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left = 0.10, right = 0.92, bottom = 0.15, top = 0.97)
    nmax = 0
    for prefix in prefixes:
        color = COLOR.get(prefix, "C7")
        for band, (x, y) in (("diagonal", diagonal_curve(scan[prefix])),
                             ("envelope", envelope_curve(scan[prefix]))):
            ls, marker, _ = STYLE[band]
            ax.semilogy(x, y, color = color, ls = ls, marker = marker, ms = 4,
                        lw = 1.4, alpha = 0.85)
            nmax = max(nmax, int(x.max()))
        if prefix in cf:
            x, y = cf[prefix]
            ls, marker, _ = STYLE["cdfit"]
            ax.semilogy(x, y, color = color, ls = ls, marker = marker, ms = 4,
                        lw = 1.8)
            nmax = max(nmax, int(x.max()))
    ax.set_xlim(4, nmax + 1)
    ax.set_xticks(range(6, nmax + 1, 2))
    # The scan's own cutoff (mre.MAX_ERR_PCT): a pair above 1e3 % is a divergent
    # continuation, not an approximation, so the y axis stops there and the
    # off-scale diagonal points are counted rather than compressed.
    cap = 1e3
    off = 0
    ys = []
    for prefix in prefixes:
        for band in ("diagonal", "envelope"):
            _, y = (diagonal_curve(scan[prefix]) if band == "diagonal"
                    else envelope_curve(scan[prefix]))
            off += int(np.sum(y > cap)) if band == "diagonal" else 0
            ys.extend(y[y <= cap])
    ax.set_ylim(0.7 * min(ys), 1.6 * cap)
    ax.set_xlabel("Number of moments consumed")
    ax.set_ylabel("relative error against HEOM (percent)", rotation = 270,
                  labelpad = 15, fontsize = FS)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
    GridPlt._pin_ylabel(ax, "right")
    if not cf:
        ax.text(0.02, 0.06, r"\ttfamily cdfit: pending (no archive)",
                transform = ax.transAxes, fontsize = FS, color = "0.35")
    if off:
        ax.text(0.02, 0.90, rf"\ttfamily {off} diagonal points above $10^3$\%"
                " off scale", transform = ax.transAxes, fontsize = FS - 1,
                color = "0.35")

    handles, labels = [], []
    for prefix in prefixes:
        handles.append(Line2D([], [], color = COLOR.get(prefix, "C7"), lw = 1.5))
        labels.append(rf"\ttfamily {prefix.replace('_', chr(92) + '_')}")
    for band in ("diagonal", "envelope", "cdfit"):
        ls, marker, name = STYLE[band]
        handles.append(Line2D([], [], color = "k", ls = ls, marker = marker,
                              ms = 4, lw = 1.4))
        labels.append(rf"\ttfamily {name}")

    tag = prefixes[0] if len(prefixes) == 1 else "A-base_line"
    path = "./output/figures/cdfit_conv@" + tag + ".pdf"
    with PdfPages(path) as pdf:
        x0, x1 = GridPlt._legend_xy([ax])
        GridPlt._legend_bar(handles, labels, x0, x1, pdf)
        pdf.savefig(fig)
    print("wrote " + path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "CF convergence figure.")
    ap.add_argument("-prefix", default = "A-base_line",
                    help = "first configuration (default: %(default)s)")
    ap.add_argument("-prefix2", default = "E-fast_bath",
                    help = "second configuration, '' for none "
                           "(default: %(default)s)")
    ap.add_argument("-scan", default = SCAN_JSON,
                    help = "Pade cache for the diagonal and the envelope "
                           "(default: %(default)s)")
    args = ap.parse_args()
    tags = [args.prefix] + ([args.prefix2] if args.prefix2 else [])
    main(tuple(tags), scan_path = args.scan)

# %%
