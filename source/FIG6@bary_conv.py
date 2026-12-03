# %%
"""The barycentric convergence page: ``bary@A-base_line.pdf``.

One figure per method in this repository, and this is the barycentric one.  Page 1
is the 16:1 legend bar, page 2 the 16:9 body: the 4x4 basis-correlation grid of the
quantum-harmonic case at several moment depths (left, the HEOM matrix dashed
underneath) beside the error against the moments consumed (right).  It replaces the
three separate ladder figures -- the three-panel convergence plot, the depth page
and the degree page -- with one page and one text report: the numbers of both
ladders, including the interior optimum in the denominator degree, are in
``output/bary_scan.{json,md}``, where a reader can compare them row by row.

Usage (from ``./source``, with the ``mkct`` environment active)::

    python FIG6@bary_conv.py                    # A-base_line, scan-selected depths
    python FIG6@bary_conv.py -picks 20 22 25    # explicit depths
"""
# %%
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from corrmat_page import convergence, panel_page
from fsutils import ensure_dir, load_config, load_group, parse_xlims_plot
from pdfpage import attach_right
from pltools import GridPlt

PREFIX = "A-base_line"
CASE = "qhm"
SCAN = "./output/bary_scan.json"
ORDERS = "./output/data/{prefix}/corrmat_bary_orders.npz"
#: Explicit depths to display; None takes the scan rule below.
PICKS = None
#: Keep depths within this factor of the best error when picking automatically.
CAP = 10.0
#: Colours by depth, from the deepest (most accurate) to the shallowest.
COLORS = ["C2", "C3", "C0", "C4"]
HEOM_LABEL = r"\ttfamily HEOM"


CASE_ORDER = ("qhm", "qah", "chm", "cah")


def depth_label(depth):
    return rf"\ttfamily $N = {depth}$"


def case_key(prefix):
    """Handles and labels of the paired body page's key.

    The third page stands beside a body that draws the four cases and the
    reference, so its column names those, not the moment depths of page 2.  The
    styles come from ``FIG4@robustness.py``'s ``VARIANTS`` by import, not by a
    copy, so the column and the body it labels cannot drift.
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


def load_scan(prefix = PREFIX, path = SCAN):
    """The depth ladder of ``prefix`` from ``bary_scan.json``.

    The JSON is keyed by quantity first (``{"depth": {prefix: [...]}}``), so a
    prefix's rows are ``raw["depth"][prefix]``; each row carries ``N_mom``, the
    degree the rule picked and the two errors.
    """
    with open(path) as f:
        raw = json.load(f)
    rows = raw.get("depth", {}).get(prefix, [])
    return [r for r in rows
            if r.get("E") is not None and math.isfinite(r["E"])]


def select_depths(rows):
    """The best depth plus two others spanning the bounded error range."""
    ordered = sorted(rows, key = lambda r: r["E"])
    bounded = [r for r in ordered if r["E"] <= CAP * ordered[0]["E"]]
    idx = sorted({0, len(bounded) // 2, len(bounded) - 1})
    return [(bounded[i]["N_mom"], bounded[i]["E"]) for i in idx]


def cached_depths(prefix):
    """The depths the ladder archive actually holds, ascending."""
    path = ORDERS.format(prefix = prefix)
    with np.load(path) as f:
        return sorted(int(k.split(":N")[1]) for k in f.files
                      if k.startswith(CASE + ":N"))


def load_depths(prefix, depths):
    """``{depth: (t, C)}`` of the cached ladder, for the requested depths."""
    path = ORDERS.format(prefix = prefix)
    with np.load(path) as f:
        out = {}
        for depth in depths:
            key = f"{CASE}:N{depth}"
            if key not in f.files:
                raise KeyError(f"{path} has no {key}; rerun bary.py -depths "
                               f"{' '.join(str(d) for d in depths)} -prefix {prefix}")
            t_key = "t_" + key
            out[depth] = (f[t_key] if t_key in f.files else f[key][:, 0],
                          f[key])
    return out


def plot(prefix, rows, picked, curves, tf, path, xy_ticks = None):
    """Three pages: the key bar, the grid beside the error curve, and a wide page
    pairing ``target-bary@<prefix>.pdf``'s second page with that same error panel.

    The error panel is *not* a matrix here, so page 3 carries the ladder; the
    layout is otherwise identical to ``FIG2``'s.
    """
    d = "./output/data/" + prefix + "/"
    t_ref, c_ref = load_group(d + "corrmat_heom.npz")[0][CASE]
    series = [(curves[depth][0], curves[depth][1], color, "-", depth_label(depth))
              for depth, color in zip([p[0] for p in picked], COLORS)]
    series.reverse()                      # deepest first, so it is drawn last
    colors = {p[0]: c for p, c in zip(picked, COLORS)}
    held = {}

    def right(ax, cax):
        held["panel"], held["cax"] = ax, cax
        # The shallow end of the ladder spans many decades (the first depth is a
        # truncated hierarchy), and an unclipped axis would flatten the region the
        # figure is about.  Clip to two decades above the best measured error and
        # pin the out-of-band points to the top edge, ringed, so they are counted
        # rather than hidden.
        x = [r["N_mom"] for r in rows]
        y = [r["E"] for r in rows]
        best = min(y)
        hi, lo = 10.0 * best, 0.7 * best
        y_pin = [min(v, hi) for v in y]
        ax.semilogy(x, y_pin, color = "C3", ls = "-.", lw = 1.6, marker = "D",
                    ms = 4.0)
        off = [(xi, hi) for xi, v in zip(x, y) if v > hi]
        if off:
            ax.semilogy([p[0] for p in off], [p[1] for p in off], ls = "none",
                        marker = "o", ms = 7, mfc = "none", mec = "C3", mew = 1.2)
        for depth, error in picked:
            ax.semilogy([depth], [min(error, hi)], marker = "*", ms = 13,
                        ls = "none", color = colors[depth], zorder = 5)
        ax.set_ylim(lo, 1.8 * hi)
        ax.set_xlim(min(x) - 1, max(x) + 1)
        ax.set_ylabel(r"relative error (\%) vs moments consumed",
                      rotation = 270, labelpad = 12)
        ax.yaxis.set_label_position("right")
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
        GridPlt._pin_ylabel(ax, "right")
        GridPlt._pin_xlabel(ax, "bottom")

    # The error panel is a line plot, so its box aspect is free: fix it to the
    # width of the body's correlation columns, which also makes its top and
    # bottom land on the grid's band.
    band_pt = (GridPlt.GRID_KW["top"] - GridPlt.GRID_KW["bottom"]) \
        * GridPlt.H_BODY * 72
    fig, handles, labels = convergence(
        CASE, series, tf, right, ref = (t_ref, c_ref),
        ref_label = HEOM_LABEL, fade_imag = True, xticks = xy_ticks,
        panel_aspect = band_pt / 122.4, bar = False)
    ensure_dir("./output/figures")
    panel, cax = held["panel"], held["cax"]
    grid_axes = [ax for ax in fig.axes if ax is not panel and ax is not cax]
    head, part = ("./output/figures/.bary-head.pdf",
                  "./output/figures/.bary-panel.pdf")
    with PdfPages(head) as pdf:
        GridPlt._legend_bar(handles, labels,
                            *GridPlt._legend_xy(fig.axes), pdf)
        pdf.savefig(fig)                                  # page 2: both panels
    plt.close(fig)
    # page 3's right half: its own full-height page, so the panel page and the
    # body page share a coordinate system (no rescaling at attach time) and the
    # two bottom labels sit on one baseline
    figp = panel_page(right)
    with PdfPages(part) as pdf:
        pdf.savefig(figp)
    plt.close(figp)
    src = "target-bary@" + prefix + ".pdf"
    for d in ("./output/figures", "../context/figures"):
        cand = os.path.join(d, src)
        if os.path.exists(cand):
            src = cand
            break
    # the legend column, attached to the right of the composed page: its
    # frame spans the panels' band and its entries are spread over it.  It keys
    # the body the page carries (the cases and the reference), not page 2's depths.
    leg = "./output/figures/.leg-bary.pdf"
    with PdfPages(leg) as pdf:
        GridPlt.legend_column(*case_key(prefix), pdf = pdf)
    tmp = "./output/figures/.page3-bary.pdf"
    # the panel page has the body's geometry, so it is placed page-to-page:
    # no rescaling, and its bottom label keeps the body's baseline
    attach_right(src, 1, part, 0.15, tmp, match = "page")
    wide = attach_right(tmp, 0, leg, 0.15, path, head,
                          match = "page")
    for f in (head, part, leg, tmp):
        os.remove(f)
    print(f"page 3: {src} + panel, {wide / 72:.3f} in wide")
    print("wrote " + path)


def main(prefix = PREFIX, picks = None):
    rows = load_scan(prefix)
    if picks is None and PICKS is not None:
        picks = PICKS
    errors = {r["N_mom"]: r["E"] for r in rows}
    picked = ([(int(d), errors[int(d)]) for d in picks] if picks
              else select_depths(rows))
    # Only cached depths can be drawn without a solve; the scan's ladder is finer
    # than the cache, so keep the intersection and fall back to the cache itself.
    have = set(cached_depths(prefix))
    picked = [p for p in picked if p[0] in have]
    if len(picked) < 3:
        # The scan's ladder is finer than the cache; show the three deepest
        # cached depths so the page always carries the progression it is about.
        picked = [(d, errors[d]) for d in cached_depths(prefix)[-3:]
                  if d in errors]
    curves = load_depths(prefix, [p[0] for p in picked])
    params = load_config(prefix)
    # Same window as the dynamics and the correlation-matrix pages: the
    # correlation/coherence group of ``xlims_plot``, with its tick spacing.
    _, cor = parse_xlims_plot(params)
    # Same window and ticks as the dynamics pages.
    tf = cor[0][1] if len(cor) == 2 else cor[-1][1]
    xy_ticks = GridPlt._xticks(cor) if len(cor) == 2 else None
    plot(prefix, rows, picked, curves, tf,
         "./output/figures/bary@" + prefix + ".pdf", xy_ticks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Barycentric convergence figure.")
    ap.add_argument("-prefix", default = PREFIX,
                    help = "config to draw (default: %(default)s)")
    ap.add_argument("-picks", type = int, nargs = "+", default = None,
                    help = "explicit depths in moments consumed "
                           "(default: the scan rule)")
    args = ap.parse_args()
    main(prefix = args.prefix, picks = args.picks)

# %%
