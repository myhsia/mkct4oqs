# %%
"""CDF benchmark figure: the kernel at a few depths, and its one-dimensional order.

The analogue of ``FIG2@pade_conv.py`` for the common-denominator family, with the
two-parameter Padé order replaced by the single depth ``N_mom``:

- page 1 the 16:1 legend bar;
- page 2 the 16:9 body: the auto-/cross-correlation Re/Im grid at the selected
  depths (left, HEOM underneath) beside the **error against the moments consumed**
  (right, a curve, not a heatmap), with the selected depths starred and the
  corrected-series diagonal and two-parameter envelope drawn for comparison.

The depths come from ``output/cdfit_scan_results.json`` (written by ``cdfit_scan.py``):
the explicit ``PICKS`` list or, when it is None, the best depth plus two others
spanning the observed error.  The reference curves come from
``output/cdfit_baseline_results.json`` (``cdfit_scan.py --baseline``) and share the same
abscissa, the number of moments consumed.  Results are stored as
``corr_cdfit_orders.npz`` / ``xorr_cdfit_orders.npz``, one ``(t, y)`` pair per depth
under the key ``N<depth>`` (the axis as ``t_N<depth>``).

Run from ``./source`` with the ``mkct`` environment active::

    python FIG7@cf_bench.py                     # A-base_line, scan-selected depths
    python FIG7@cf_bench.py -picks 10 14 25     # explicit depths
"""
# %%
import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from corrmat import observables
from fsutils import (ensure_dir, load_config, load_group, load_moments,
                     moments_filename, save_group)
from mkct_cdfit.solver import CDFConvolution
from mkct_pade.mkct_solver import MKCT_solver
from pltools import GridPlt, parse_xlims

PREFIX = "A-base_line"
CASE = "qhm"
CDFIT_JSON = "./output/cdfit_scan_results.json"
BASE_JSON = "./output/cdfit_baseline_results.json"
#: Explicit depths to display; None takes the scan rule below.
PICKS = None
#: Keep depths within this factor of the best error when picking automatically.
CAP = 100.0
#: Error cut-off of the log axis (the scan's own convention, as in FIG6).
ERR_CAP = 1e3
#: Colours by depth, from deepest (most accurate) to shallowest.
COLORS = ["C2", "C3", "C0", "C4"]
#: Marker and label of the reference correlation matrix.
HEOM_LABEL = r"\ttfamily HEOM"
#: Labels of the two reference curves.
DIAG_LABEL = r"\ttfamily diagonal $[m/m]$"
ENV_LABEL = r"\ttfamily best-so-far"


def depth_label(depth):
    return rf"\ttfamily $N_{{\mathrm{{mom}}}} = {depth}$"


def load_scan(prefix = PREFIX, path = CDFIT_JSON):
    """Feasible rows ``[{N_mom, E, degree, ...}]`` of the CF scan."""
    with open(path) as f:
        raw = json.load(f)
    return [r for r in raw[prefix] if r["E"] is not None]


def load_baseline(prefix = PREFIX, path = BASE_JSON):
    """The corrected-series pairs ``[{m, n, Nmax, E}]`` of the same config."""
    with open(path) as f:
        raw = json.load(f)
    return [r for r in raw[prefix] if r["E"] is not None]


def select_depths(rows):
    """Best depth plus two others spanning the bounded error range.

    Mirrors ``FIG2@pade_conv.py``'s rule: sort by error, keep the depths within
    ``CAP`` times the best, and take the best, the median and the worst of that
    set.  Returns ``[(depth, error_percent), ...]`` from most to least accurate.
    """
    ordered = sorted(rows, key = lambda r: r["E"])
    bounded = [r for r in ordered if r["E"] <= CAP * ordered[0]["E"]]
    idx = sorted({0, len(bounded) // 2, len(bounded) - 1})
    return [(bounded[i]["N_mom"], bounded[i]["E"]) for i in idx]


def compute(prefix = PREFIX, case = CASE, picks = None, method = "block_sp"):
    """Solve the GQME at each depth and save the correlations per depth."""
    picks = picks or select_depths(load_scan(prefix))
    params = load_config(prefix)
    rescale = params["scale"]
    tfout = parse_xlims(params["xlims"], reorder = True)[0][1]
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(method, "matrix"))[case]
    series, corr, xorr = [], {}, {}
    for depth, error in picks:
        solver = MKCT_solver.init(moments[:depth], rescale = rescale,
                                  engine = CDFConvolution())
        t, corr_mat = solver.solve_pade(
            tf = 20 * tfout, tfout = tfout, dt = 0.01, kernel_order = 1,
            pade_order = solver.max_pade_order(1), conv_domain = "time",
            rtol = 1e-8)
        obs = observables(corr_mat)
        key = f"N{depth}"
        corr[key], xorr[key] = (t, obs["corr"]), (t, obs["xorr"])
        series.append((depth_label(depth), t, obs["corr"], obs["xorr"]))
        degree = solver.engine.fraction.state["degree"]
        print(f"selected depth {depth} (denominator degree {degree}): "
              f"relative error {error:.4f}%", flush = True)
    directory = "./output/data/" + prefix + "/"
    save_group(corr, directory, "corr_cdfit_orders.npz",
               identifier = "⟨μ(t)μ(0)⟩", compress = True)
    save_group(xorr, directory, "xorr_cdfit_orders.npz",
               identifier = "⟨Sx(t)Sy(0)⟩", compress = True)
    return tfout, series, picks


def curves(base_rows, rows):
    """The three reference curves on the common abscissa (moments consumed)."""
    diag = sorted((r["Nmax"], r["E"]) for r in base_rows if r["m"] == r["n"])
    env, best = [], np.inf
    for n_max, error in sorted((r["Nmax"], r["E"]) for r in base_rows):
        best = min(best, error)
        env.append((n_max, best))
    curve = sorted((r["N_mom"], r["E"]) for r in rows)
    return np.array(curve), np.array(diag), np.array(env)


def plot(prefix, tfout, series, picks, rows, base_rows, pdf_path):
    """Two pages: the legend bar, then the correlations beside the 1-D error."""
    directory = "./output/data/" + prefix + "/"
    t_ref, c_ref = load_group(directory + "corrmat_heom.npz")[0][CASE]
    obs = observables(c_ref)
    results = {HEOM_LABEL: (t_ref, obs["corr"], obs["xorr"])}
    styles = {HEOM_LABEL: ("k", "-", 1.2, 1.0)}
    for (label, t, c_mu, c_x), color in zip(series, COLORS):
        results[label] = (t, c_mu, c_x)
        styles[label] = (color, "-", 1.5, 0.6)
    labels = list(results)

    def lines(quantity):
        return [(results[lbl][0], results[lbl][quantity], *styles[lbl],
                 [-1, 1, 2], lbl) for lbl in labels]

    xlims = parse_xlims(load_config(prefix)["xlims"], reorder = True)
    (x_min, x_max), x_step = xlims
    xticks = np.arange(x_min, x_max + (x_max - x_min) / x_step,
                       (x_max - x_min) / x_step)

    ensure_dir("./output/figures")
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize = (GridPlt.W, GridPlt.H_BODY))
        gs = fig.add_gridspec(2, 3, width_ratios = [1, 1, 1], wspace = 0.1,
                              hspace = 0.1, left = 0.08, right = 0.92,
                              top = 0.96, bottom = 0.12)
        axs = np.empty((2, 2), dtype = object)
        for row in range(2):
            for col in range(2):
                kw = {}
                if col > 0:
                    kw["sharey"] = axs[row, 0]
                if row > 0:
                    kw["sharex"] = axs[0, col]
                axs[row, col] = fig.add_subplot(gs[row, col], **kw)
        biylabel = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$",
                    r"$\expval*{\sigma_x(t) \sigma_y(0)}$"]
        badges = GridPlt._reimgrid_panels(
            axs, biylabel, [lines(1), lines(2)], x_min, x_max, xticks)
        for col in range(2):
            axs[0, col].xaxis.set_tick_params(labelbottom = False,
                                              bottom = False)
        for row in range(2):
            axl = axs[row, 0]
            axl.set_yticks([-1, 1])
            axl.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"${v:+g}$"))
            axl.set_ylabel(biylabel[row], rotation = 90, labelpad = 15)
            axl.yaxis.set_label_position("left")
            axs[row, 1].set_ylabel("")
            GridPlt._pin_ylabel(axl, "left")
        GridPlt._align_corner_badges(fig, badges)

        # Right: the one-dimensional order.  Error against the moments consumed,
        # with the corrected-series diagonal and envelope on the same abscissa.
        ax_c = fig.add_subplot(gs[:, 2])
        curve, diag, env = curves(base_rows, rows)
        ax_c.semilogy(diag[:, 0], diag[:, 1], color = "0.4", ls = ":", lw = 1.2,
                      marker = "o", ms = 3.5, label = DIAG_LABEL)
        ax_c.semilogy(env[:, 0], env[:, 1], color = "0.2", ls = "--", lw = 1.3,
                      marker = "s", ms = 3.5, label = ENV_LABEL)
        ax_c.semilogy(curve[:, 0], curve[:, 1], color = "C3", ls = "-.", lw = 1.8,
                      marker = "D", ms = 4.0, label = r"\ttfamily cdfit")
        in_scale = curve[curve[:, 1] <= ERR_CAP]
        for (depth, _), color in zip(picks, COLORS):
            value = next(r["E"] for r in rows if r["N_mom"] == depth)
            if value <= ERR_CAP:
                ax_c.semilogy([depth], [value], marker = "*", ms = 13,
                              color = color, ls = "none", zorder = 5)
        # The log axis stops at the scan's own cutoff, so the shallow diagonal
        # points fall above it; FIG6 counts them, this capped axis says so.
        top = max(ERR_CAP, float(in_scale[:, 1].max()) if in_scale.size
                  else ERR_CAP)
        ax_c.set_ylim(0.7 * float(in_scale[:, 1].min()), 1.35 * top)
        ax_c.set_xlim(4, int(curve[:, 0].max()) + 1)
        ax_c.set_xticks(range(8, int(curve[:, 0].max()) + 1, 4))
        ax_c.tick_params(labelsize = 12)
        ax_c.set_xlabel("Number of moments consumed")
        ax_c.set_ylabel("relative error against HEOM (percent)", rotation = 270,
                        labelpad = 12, fontsize = 12)
        ax_c.yaxis.set_label_position("right")
        ax_c.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
        GridPlt._pin_ylabel(ax_c, "right")
        GridPlt._pin_xlabel(ax_c, "bottom")

        # The error curves are labelled inside their own panel: the bar carries
        # the correlation curves only, exactly as FIG2's does (a 16:1 strip holds
        # one row of entries, and eight would overlap).
        keys = {DIAG_LABEL: "0.4", ENV_LABEL: "0.2", r"\ttfamily cdfit": "C3"}
        keep_h, keep_l = [], []
        for handle, label in zip(*ax_c.get_legend_handles_labels()):
            if label in keys:
                keep_h.append(handle)
                keep_l.append(label)
        legend = ax_c.legend(keep_h, keep_l, loc = "upper right", fontsize = 9,
                             frameon = True, borderaxespad = 0.3,
                             handlelength = 1.8, labelspacing = 0.3,
                             borderpad = 0.3)
        legend.get_frame().set_facecolor("white")
        legend.get_frame().set_edgecolor("none")
        legend.get_frame().set_alpha(0.75)
        handles, hlabels = axs[0, 0].get_legend_handles_labels()
        GridPlt._legend_bar(handles, hlabels, axs[0, 0].get_position().x0,
                            ax_c.get_position().x1, pdf)
        xc = 0.5 * (axs[0, 0].get_position().x0
                    + axs[0, 1].get_position().x1)
        fig.supxlabel("Time", x = xc, y = 0)
        pdf.savefig(fig)
        plt.close(fig)


def main(prefix = PREFIX, case = CASE, method = "block_sp", picks = None):
    rows = load_scan(prefix)
    if picks is None and PICKS is not None:
        picks = PICKS
    if picks:
        errors = {r["N_mom"]: r["E"] for r in rows}
        selected = [(int(depth), errors[int(depth)]) for depth in picks]
    else:
        selected = select_depths(rows)
    tfout, series, selected = compute(prefix, case, selected, method)
    plot(prefix, tfout, series, selected, rows, load_baseline(prefix),
         "./output/figures/cdfit_bench@" + prefix + ".pdf")
    print("wrote ./output/figures/cdfit_bench@" + prefix + ".pdf", flush = True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "CDF benchmark figure.")
    ap.add_argument("-prefix", default = PREFIX,
                    help = "config to draw (default: %(default)s)")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    ap.add_argument("-picks", type = int, nargs = "+", default = None,
                    help = "explicit depths in moments consumed "
                           "(default: the scan rule)")
    args = ap.parse_args()
    main(prefix = args.prefix, method = args.method, picks = args.picks)

# %%
