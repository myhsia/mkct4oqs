# %%
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib import patheffects
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from qutils import Pauli, basis, qubit, get_expval_ABrho0
from fsutils import (load_config, save_group, load_moments, moments_filename,
                     load_npz, ensure_dir)
from pltools import GridPlt, parse_xlims
from matplotlib.ticker import FuncFormatter
from mkct_pade.mkct_solver import MKCT_solver


# Padé-convergence figure for the reference scenario (quantum harmonic case).
# The displayed orders come from the Padé-order scan (``pade_scan.py``): the
# explicit ``PICKS`` below or, when ``PICKS`` is None, the best-ranked pair plus
# two others spanning the bounded error range.  ``pade@<prefix>.pdf`` has page 1
# the 16:1 legend bar and page 2 the 16:9 body: the auto-/cross-correlation Re/Im
# grid beside the reference-scenario error matrix with the selected orders
# marked.  Results are stored as ``{corr,xorr}_pade.npz``, one ``(t, y)`` pair
# per Padé order under the key ``"m/n"`` (the axis as ``t_m/n``).
PREFIX    = "A-base_line"
CASE      = "qhm"
SCAN_JSON = "./output/pade_scan_results.json"
# Explicit Padé orders to display (set to None to use the scan rule below).
PICKS     = [(2, 5), (2, 4), (2, 3)]
N_OBS     = 6                       # observables in the scan metric
CAP       = 100.0                   # keep pairs within 100x the best error
# Colours assigned by accuracy, from most to least accurate.
COLORS    = ["C2", "C3", "C0", "C4"]
HEOM_LABEL = r"\ttfamily HEOM"      # legend label for the reference

# Operators and time-zero states (shared with mkct.py).
X, Y       = Pauli("x"), Pauli("y")
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
rho0  = {"0": basis(2, 0, kind = "ketbra"),
         "x": qubit(theta = 2 * np.pi/3, kind = "ketbra")}
A     = {"corr": X, "xorr": X}
Brho0 = {"corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}


def label(m, n):
    return rf"\ttfamily [{m}/{n}]"


def load_scan(prefix = PREFIX, path = SCAN_JSON):
    """The feasible scan pairs for ``prefix`` (infeasible ones dropped)."""
    with open(path) as f:
        raw = json.load(f)
    return [r for r in raw[prefix] if r["E"] is not None]


def select_orders(rows):
    """Best-ranked pair plus two others spanning the bounded error range.

    Returns ``[(m, n, mean_error_percent), ...]`` from most to least accurate:
    the smallest-error pair, and the median and worst pairs among those within
    ``CAP`` times the best error (the divergent tail is excluded).
    """
    rows = sorted(rows, key = lambda r: r["E"])
    bounded = [r for r in rows if r["E"] <= CAP * rows[0]["E"]]
    idx = sorted({0, len(bounded) // 2, len(bounded) - 1})
    return [(bounded[i]["m"], bounded[i]["n"],
             bounded[i]["E"] / N_OBS * 100.0) for i in idx]


def compute(prefix = PREFIX, case = CASE, picks = None, method = "block_sp"):
    """Solve the GQME at each selected Padé order and save the correlations."""
    picks        = picks or select_orders(load_scan(prefix))
    params       = load_config(prefix)
    rescale      = params["scale"]
    xlims        = parse_xlims(params["xlims"], reorder = True)
    moments      = load_moments("./output/data/" + prefix + "/" +
                                moments_filename(method, "matrix"))[case]
    solver       = MKCT_solver.init(moments, rescale = rescale)
    d            = "./output/data/" + prefix + "/"
    series       = []
    corr, xorr   = {}, {}
    for m, n, err in picks:
        t, Ct = solver.solve_pade(
            tf           = 20 * xlims[0][1],
            tfout        = xlims[0][1],
            dt           = 0.01,
            kernel_order = 1,
            pade_order   = (m, n),
            conv_domain  = 'time',
            pade_backend = 'scipy',
            rtol         = 1e-8
        )
        # Auto correlation (normalised at t = 0) and cross correlation
        C_mu  = get_expval_ABrho0(Ct, A["corr"], Brho0["corr"], basis_list)
        C_mu /= C_mu[0]
        C_x   = get_expval_ABrho0(Ct, A["xorr"], Brho0["xorr"], basis_list)
        key   = f"{m}/{n}"
        corr[key], xorr[key] = (t, C_mu), (t, C_x)
        series.append((label(m, n), t, C_mu, C_x))
        print(f"selected ([{m}/{n}]): mean relative error {err:.4f}%",
              flush = True)
    # One archive per quantity, keyed by the Padé order "m/n"
    save_group(corr, d, "corr_pade.npz", identifier = "⟨μ(t)μ(0)⟩",
               compress = True)
    save_group(xorr, d, "xorr_pade.npz", identifier = "⟨Sx(t)Sy(0)⟩",
               compress = True)
    return xlims, series


def plot(prefix, xlims, series, picks, rows, pdf_path):
    """Two-page figure: the legend bar, then the auto-/cross-correlation Re/Im
    grid (left) beside the reference-scenario error matrix and its colour bar
    (right, square on top with the colour map beneath)."""
    d = "./output/data/" + prefix + "/"
    th, Cmuh = load_npz(d + "corr_heom.npz")
    _, Cxh   = load_npz(d + "xorr_heom.npz")
    # HEOM first so it is drawn underneath, then the coloured Padé orders.
    results = {HEOM_LABEL: (th, Cmuh, Cxh)}
    styles  = {HEOM_LABEL: ("k", "-", 1.2, 1.0)}
    for (lbl, t, cm, cx), color in zip(series, COLORS):
        results[lbl] = (t, cm, cx)
        styles[lbl]  = (color, "-", 1.5, 0.6)
    labels = list(results)

    def lines(q):
        return [(results[lbl][0], results[lbl][q], *styles[lbl],
                 [-1, 1, 2], lbl) for lbl in labels]

    (x_min, x_max), x_step = xlims
    xticks = np.arange(x_min, x_max + (x_max - x_min) / x_step,
                       (x_max - x_min) / x_step)

    ensure_dir("./output/figures")
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize = (GridPlt.W, GridPlt.H_BODY))
        # The same gridspec as the combined (population + 2x2) body, so every
        # grid column and gap matches the other PDFs; the error matrix takes
        # the third column (square above, colour bar beneath).
        gs = fig.add_gridspec(2, 3, width_ratios = [1, 1, 1], wspace = 0.1,
                              hspace = 0.1, left = 0.08, right = 0.92,
                              top = 0.96, bottom = 0.12)
        axs = np.empty((2, 2), dtype = object)
        for r in range(2):
            for c in range(2):
                kw = {}
                if c > 0:
                    kw['sharey'] = axs[r, 0]
                if r > 0:
                    kw['sharex'] = axs[0, c]
                axs[r, c] = fig.add_subplot(gs[r, c], **kw)
        biylabel = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$",
                    r"$\expval*{\sigma_x(t) \sigma_y(0)}$"]
        badges = GridPlt._reimgrid_panels(
            axs, biylabel, [lines(1), lines(2)], x_min, x_max, xticks)
        for col in range(2):
            axs[0, col].xaxis.set_tick_params(labelbottom = False,
                                              bottom = False)
        # Mirror the combined-page convention: the y-ticks (only +-1) and the
        # y-label hug the outer (left) edge, leaving the inner column bare.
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
        # Right: the error matrix fills the third column (rectangular, not
        # forced square), with a thin colour bar across the bottom.
        gs_r = gs[:, 2].subgridspec(2, 1, height_ratios = [40, 1], hspace = 0.05)
        ax_h = fig.add_subplot(gs_r[0])
        for sp in ax_h.spines.values():
            sp.set_zorder(10)
        cax  = fig.add_subplot(gs_r[1])
        vmin, vmax = GridPlt.log_range(rows, N_OBS)
        # The scan saturates (pure colormap-top) beyond keep_m; crop those
        # columns (plus two) so the colour scale resolves the informative region.
        sat = 10.0 ** vmax
        keep_m = max(r["m"] for r in rows
                     if np.isfinite(r["E"])
                     and r["E"] / N_OBS * 100.0 <= sat)
        pcm = GridPlt.matrix_panel(ax_h, rows, vmin, vmax, N_OBS,
                                   xmax = keep_m + 3.5)
        ax_h.set_aspect("equal")
        ax_h.set_anchor("N")
        # Mark each selected order with a cell-sized rectangle in the matching
        # legend colour (circles would distort in the stretched grid), framed by
        # a white halo on both sides (inside and outside) for emphasis.  Insets
        # by half the white halo width so the outer edge stays inside the cell.
        lw, gap = 1.0, 0.5
        ww = lw + 2.0 * gap
        fig.canvas.draw()
        p0  = ax_h.transData.transform((0.0, 0.0))
        sxp = ax_h.transData.transform((1.0, 0.0))[0] - p0[0]
        syp = ax_h.transData.transform((0.0, 1.0))[1] - p0[1]
        hp  = 0.5 * ww * fig.dpi / 72.0
        dx, dy = hp / abs(sxp), hp / abs(syp)
        for (m, n, _), color in zip(picks, COLORS):
            rect = Rectangle((m - 0.5 + dx, n - 0.5 + dy),
                             1.0 - 2 * dx, 1.0 - 2 * dy, fill = False,
                             edgecolor = color, lw = lw, zorder = 2)
            rect.set_path_effects([patheffects.withStroke(linewidth = ww,
                                                          foreground = "white")])
            ax_h.add_patch(rect)
        ax_h.yaxis.tick_right()
        ax_h.tick_params(labelsize = 13)
        ax_h.set_xlabel("$m$")
        ax_h.set_ylabel("$n$", rotation = 270, labelpad = 15)
        ax_h.yaxis.set_label_position("right")
        GridPlt._pin_ylabel(ax_h, "right")
        # Put the x-label's facing (top) edge the same distance from the bottom
        # spine as the y-label's facing edge is from the right spine.
        fig.canvas.draw()
        r     = fig.canvas.get_renderer()
        ext   = ax_h.get_window_extent(r)
        g     = ax_h.yaxis.get_label().get_window_extent(r).x0 - ext.x1
        y_disp = ext.y0 - g
        yfrac  = ax_h.transAxes.inverted().transform((0.0, y_disp))[1]
        ax_h.xaxis.set_label_coords(0.5, yfrac)
        # Fit the colour bar to the heat width and let its thickness fill the
        # vertical residue below the top-aligned heat.
        fig.canvas.draw()
        col  = cax.get_subplotspec().get_position(fig)
        ph   = ax_h.get_position()
        inv  = fig.transFigure.inverted()
        # Start the bar one grid-row-gap below the heat's bottom tick labels.
        grid_gap   = axs[0, 0].get_position().y0 - axs[1, 0].get_position().y1
        labs       = [l.get_window_extent() for l in ax_h.get_xticklabels()
                      if l.get_text()]
        labs.append(ax_h.xaxis.get_label().get_window_extent())
        lab_bottom = min(inv.transform((0.0, b.y0))[1] for b in labs)
        top = lab_bottom - grid_gap
        cax.set_position([ph.x0, col.y0, ph.width, max(top - col.y0, 0.02)])
        cb = fig.colorbar(pcm, cax = cax, orientation = "horizontal")
        cb.set_label(r"$\lg$ error (\%)", fontsize = 15)
        cax.tick_params(labelsize = 13)
        # Legend bar page, then the body ("Time" under the correlation grid)
        handles, hlabels = axs[0, 0].get_legend_handles_labels()
        GridPlt._legend_bar(handles, hlabels, axs[0, 0].get_position().x0,
                            cax.get_position().x1, pdf)
        xc = 0.5 * (axs[0, 0].get_position().x0
                    + axs[0, 1].get_position().x1)
        fig.supxlabel("Time", x = xc, y = 0)
        pdf.savefig(fig)
        plt.close(fig)


def main(prefix = PREFIX, case = CASE, method = "block_sp"):
    rows = load_scan(prefix)
    if PICKS is None:
        picks = select_orders(rows)
    else:
        err = {(r["m"], r["n"]): r["E"] / N_OBS * 100.0 for r in rows}
        picks = [(m, n, err[(m, n)]) for m, n in PICKS]
    xlims, series = compute(prefix, case, picks, method)
    plot(prefix, xlims, series, picks, rows,
         "./output/figures/pade@" + prefix + ".pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Pade-convergence figure.")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    args = ap.parse_args()
    main(method = args.method)

# %%
