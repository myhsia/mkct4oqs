# %%
"""The Pade convergence page: ``pade@A-base_line.pdf``.

One figure per method in this repository, and this is the Pade one.  Page 1 is the
16:1 legend bar, page 2 the 16:9 body: the 4x4 basis-correlation grid of the
quantum-harmonic case at the orders taken from the order scan (left, the HEOM
matrix dashed underneath) beside the scan's own error matrix (right, with the
selected orders boxed).

The orders come from ``output/pade_scan_results.json``: the explicit ``PICKS``
list or, when it is ``None``, the best-ranked pair plus two others spanning the
bounded error range, so the displayed orders are neither hand-picked nor ordered
by moment count.  The curves are solved in memory for this figure and are not
archived: every plotted curve elsewhere is rebuilt from a ``corrmat_*`` archive
by ``library/corrmat.py``, so a per-order copy here would be a second source of
truth that nothing reads.
"""
# %%
import json
import importlib.util
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from corrmat_page import convergence, panel_page
from fsutils import (ensure_dir, load_config, load_group, load_moments,
                     moments_filename)
from mkct_pade.mkct_solver import MKCT_solver
from pdfpage import attach_right
from pltools import GridPlt, parse_xlims, parse_xlims_plot

PREFIX = "A-base_line"
CASE = "qhm"
SCAN_JSON = "./output/pade_scan_results.json"
#: Explicit Pade orders to display; None uses the scan rule below.
PICKS = None
#: Keep pairs within this factor of the best error when picking automatically.
CAP = 10.0
#: Colours assigned by accuracy, from most to least accurate.
COLORS = ["C2", "C3", "C0", "C4"]
HEOM_LABEL = r"\ttfamily HEOM"


CASE_ORDER = ("qhm", "qah", "chm", "cah")


def order_label(m, n):
    return rf"\ttfamily $[{m}/{n}]$"


def case_key(prefix):
    """Handles and labels of the paired body page's key.

    The third page stands beside a body that draws the four cases and the
    reference, so its column names those, not the orders of page 2.  The styles
    come from ``FIG4@robustness.py``'s ``VARIANTS`` by import, not by a copy, so
    the column and the body it labels cannot drift.
    """
    spec = importlib.util.spec_from_file_location(
        "fig4", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "FIG4@robustness.py"))
    fig4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig4)
    ref = (r"\ttfamily extDEOM" if load_config(prefix)["quadratic"]
           else HEOM_LABEL)
    names = list(CASE_ORDER) + ["heom"]
    handles = [Line2D([], [], color = fig4.VARIANTS[n][0],
                      ls = fig4.VARIANTS[n][1], lw = fig4.VARIANTS[n][2],
                      alpha = fig4.VARIANTS[n][3]) for n in names]
    labels = [ref if n == "heom" else r"\ttfamily " + n.upper()
              for n in names]
    return handles, labels


def target_page(prefix, group = "pade"):
    """The reference-scenario page to pair with the error panel.

    Only this repository's figure directory is consulted: a stale manuscript
    copy carries the label sizes of an earlier build, which no longer match the
    rest of the page.  When the page is absent the caller draws the grid itself.
    """
    for grp in (group, "bary"):
        name = "target-" + grp + "@" + prefix + ".pdf"
        path = os.path.join("./output/figures", name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError("target-" + group + "@" + prefix + ".pdf")


def panel_xmax(rows):
    """Right x-limit of the error panel.

    The scan saturates beyond ``keep_m``; crop those columns (plus two) so the
    colour scale resolves the informative region.  Shared by the drawing and by
    the column's data aspect, so the reserved width matches what is drawn.
    """
    _, vmax = GridPlt.log_range(rows)
    sat = 10.0 ** vmax
    keep_m = max(r["m"] for r in rows
                 if np.isfinite(r["E"]) and r["E"] <= sat)
    return float(keep_m) + 3.5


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
    return [(bounded[i]["m"], bounded[i]["n"], bounded[i]["E"]) for i in idx]


def compute(prefix = PREFIX, case = CASE, picks = None, method = "block_sp"):
    """Solve the GQME at each selected Pade order and return the matrices."""
    picks = picks or select_orders(load_scan(prefix))
    params = load_config(prefix)
    rescale = params["scale"]
    xlims = parse_xlims(params["xlims_calc"], reorder = True)
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(method, "matrix"))[case]
    solver = MKCT_solver.init(moments, rescale = rescale)
    series = []
    for m, n, err in picks:
        t, corr = solver.solve_pade(
            tf = 20 * xlims[0][1],
            tfout = xlims[0][1],
            dt = 0.01,
            kernel_order = 1,
            pade_order = (m, n),
            conv_domain = "time",
            pade_backend = "scipy",
            rtol = 1e-8)
        series.append((order_label(m, n), t, corr))
        print(f"selected ([{m}/{n}]): relative error {err:.4f}%", flush = True)
    return xlims, series


def plot(prefix, xlims, series, rows, pdf_path, xy_ticks = None):
    """Three pages: the key bar, the grid beside the error matrix, and a wide
    page pairing the reference scenario with that same error matrix.

    The third page copies ``target-<group>@<prefix>.pdf``'s second page (never
    redraws it), keeps its width, and attaches the matrix at the right, scaled to
    the copied page's ink top and bottom.
    """
    d = "./output/data/" + prefix + "/"
    t_ref, c_ref = load_group(d + "corrmat_heom.npz")[0][CASE]
    drawn = [(t, C, color, "-", label)
             for (label, t, C), color in zip(series, COLORS)]
    xhi = panel_xmax(rows)
    nmax = max(r["n"] for r in rows)
    panel_aspect = (nmax + 0.5 - 1.5) / (xhi - 1.5)
    held = {}

    def right(ax, cax):
        held["panel"], held["cax"] = ax, cax
        vmin, vmax = GridPlt.log_range(rows)
        pcm = GridPlt.matrix_panel(ax, rows, vmin, vmax, xmax = xhi)
        # the map fills the column the page gives it (the grid columns' width)
        ax.set_aspect("auto")
        # Only the most accurate pair is marked (the star ``matrix_panel`` draws);
        # the displayed orders are not boxed on the map.
        ax.yaxis.tick_right()
        ax.tick_params(labelsize = 12)
        ax.set_xlabel("$m$")
        ax.set_ylabel("$n$", rotation = 270)
        ax.yaxis.set_label_position("right")
        GridPlt._pin_ylabel(ax, "right")
        GridPlt._pin_xlabel(ax, "bottom", inline = True)
        cb = ax.figure.colorbar(pcm, cax = cax, orientation = "horizontal")
        cb.set_label(r"$\lg$ error (\%)", fontsize = GridPlt.BOTTOM_LABEL_SIZE)
        cb.ax.tick_params(labelsize = 11)

    fig, handles, labels = convergence(
        CASE, drawn, xlims[0][1], right, ref = (t_ref, c_ref), xticks = xy_ticks,
        ref_label = HEOM_LABEL, fade_imag = True,
        panel_width_in = 122.4 / 72)
    ensure_dir("./output/figures")
    panel, cax = held["panel"], held["cax"]
    grid_axes = [ax for ax in fig.axes if ax is not panel and ax is not cax]
    head, part = ("./output/figures/.pade-head.pdf",
                  "./output/figures/.pade-panel.pdf")
    with PdfPages(head) as pdf:
        GridPlt._legend_bar(handles, labels,
                            *GridPlt._legend_xy(fig.axes), pdf)
        pdf.savefig(fig)                                  # page 2: both panels
    # page 3's right half: a full-height page of its own, so the panel page and
    # the body page share a coordinate system at attach time
    figp = panel_page(right, bar = True, bar_pt = 13.0)
    with PdfPages(part) as pdf:
        pdf.savefig(figp)
    plt.close(figp)
    # The left half is this group's target page when it exists.  When it does
    # not (no archive for this group and prefix), fall back to a grid-only page
    # drawn from this very figure rather than to an older manuscript copy, whose
    # labels would not match the rest of the page.
    try:
        src, src_page, own = target_page(prefix), 1, False
    except FileNotFoundError:
        src, src_page, own = "./output/figures/.pade-src.pdf", 0, True
        for ax in fig.axes:
            if ax is panel or ax is cax:
                ax.set_visible(False)
        for t in fig.texts:
            if t.get_text() not in ("Time",):
                t.set_visible(False)
        with PdfPages(src) as pdf:
            pdf.savefig(fig)
    plt.close(fig)
    # the legend column, attached to the right of the composed page: its
    # frame spans the panels' band and its entries are spread over it.  It keys
    # the body the page carries (the cases and the reference), not page 2's orders.
    leg = "./output/figures/.leg-pade.pdf"
    with PdfPages(leg) as pdf:
        GridPlt.legend_column(*case_key(prefix), pdf = pdf)
    tmp = "./output/figures/.page3-pade.pdf"
    # the panel page has the body's geometry, so it is placed page-to-page:
    # no rescaling, and its bottom label keeps the body's baseline
    attach_right(src, src_page, part, 0.15, tmp, match = "page")
    wide = attach_right(tmp, 0, leg, 0.15, pdf_path, head,
                          match = "page")
    for f in (head, part, leg, tmp):
        os.remove(f)
    if own:
        os.remove(src)
    print(f"page 3: {src} + panel, {wide / 72:.3f} in wide")
    print("wrote " + pdf_path)


def main(prefix = PREFIX, case = CASE, method = "block_sp", picks = None):
    rows = load_scan(prefix)
    if picks is None and PICKS is not None:
        picks = PICKS
    errors = {(r["m"], r["n"]): r["E"] for r in rows}
    selected = ([(m, n, errors[(m, n)]) for m, n in picks] if picks
                else select_orders(rows))
    xcal, series = compute(prefix, case, selected, method)
    # The axis is the correlation/coherence window (``xlims_plot``'s second
    # group) with its tick spacing, so the page stops where the dynamics pages
    # stop; the solve above still ran to ``xlims_calc``.  A cut config keeps the
    # full computed width, like every other page of that family.
    _, cor = parse_xlims_plot(load_config(prefix))
    if len(cor) == 2:
        plot_xlims, xy_ticks = cor, GridPlt._xticks(cor)
    else:
        plot_xlims, xy_ticks = [[0.0, xcal[0][1]], 4], None
    plot(prefix, plot_xlims, series, rows,
         "./output/figures/pade@" + prefix + ".pdf", xy_ticks)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description = "Pade convergence figure.")
    ap.add_argument("-prefix", default = PREFIX,
                    help = "config to draw (default: %(default)s)")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    ap.add_argument("-picks", type = int, nargs = "+", default = None,
                    help = "explicit orders as m n m n ... "
                           "(default: the scan rule)")
    args = ap.parse_args()
    pairs = (list(zip(args.picks[::2], args.picks[1::2]))
             if args.picks else None)
    main(prefix = args.prefix, method = args.method, picks = pairs)

# %%
