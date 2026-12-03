#!/usr/bin/env python
"""Demo figure: the reference against the high-temperature scenario, side by side.

Four columns, two rows:

    population of A | auto-correlation of A (Re above, Im below) |
    population of B | auto-correlation of B (Re above, Im below)

Each config is drawn as the same population -> correlation pair, so the two
halves are read identically.  Column widths keep each config's own
population:correlation window ratio (the reference 32:24, high temperature
16:12), and each config takes half the page.

Each panel repeats ``FIG4@robustness``'s encoding (``VARIANTS``) and its
population convention (the two components, the second at half alpha), and the
HEOM reference is overlaid when the data directory holds ``corrmat_heom.npz``.

Usage:
    python FIG7@demo.py [-a A-base_line] [-b F-highT] [-method bary]
                        [-out ./output/figures/compare@AF.pdf] [--bar]
"""
# %%
# 1. Requirements
import argparse
import importlib.util
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(_HERE, "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from pltools import GridPlt, parse_xlims_plot
from fsutils import ensure_dir, load_config

# the case styles and the loader live in FIG4, so the two figures cannot drift
_spec = importlib.util.spec_from_file_location(
    "fig4", os.path.join(_HERE, "FIG4@robustness.py"))
_fig4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fig4)


# %%
# 2. Series
def _series(obs, names, labels):
    """Population lines (both components) and the autocorrelation row."""
    cases = [n for n in names if n != "heom"]
    pop, corr = [], []
    for n in names:
        if "pop" not in obs[n]:
            continue
        t, P = obs[n]["pop"]
        color, ls, lw, alpha = _fig4.VARIANTS[n]
        if n == "heom":
            pop.append((t, P[:, 0], color, ls, lw, alpha, labels[n]))
            pop.append((t, P[:, 1], color, ls, lw, alpha / 2, ""))
            continue
        p, q = cases[cases.index(n) % 2], cases[2 + cases.index(n) % 2]
        pop.append((t, P[:, 0], color, ls,
                    _fig4.VARIANTS[p][2], _fig4.VARIANTS[p][3], labels[n]))
        pop.append((t, P[:, 1], color, ls,
                    _fig4.VARIANTS[q][2], _fig4.VARIANTS[q][3], ""))
    for n in names:
        if "corr" not in obs[n]:
            continue
        t, y, ylim = obs[n]["corr"]
        corr.append((t, y, *_fig4.VARIANTS[n], ylim, labels[n]))
    return pop, corr


# %%
# 3. Panels
# Outer gridspec wspace: the scenario seam.  It is a fraction of a *half*
# page, not of a panel, so 0.10 here is twice the 0.10 that separates a
# population from its correlation inside a half.
SEAM = 0.10
# vertical seam between two stacked pairs, as a fraction of a band
# band seam, chosen so the gap between two stacked pairs is 1.5x the gap
# between the Re and Im panels of one pair (see the fit in main)
# band seam: the gap between two stacked pairs is 2x the gap between the Re
# and Im panels of one pair (fitted from the panel rectangles in main)
PAIRSEAM = 0.095

# this page only: everything inherits ``font.size``, and the doubled
# canvas carries 16 pt at its natural size
plt.rcParams["font.size"] = 16

_LETTERS = []   # (text, axes) for the panel letters


_YLAB = r"$\expval*{\sigma_x(t)\sigma_x(0)}$"


def _letter(ax, text: str):
    """A panel letter in the typewriter face: ``\\ttfamily (b_1)``.

    ``pltools`` renders every text through LaTeX (``text.usetex``), so
    ``\\mathtt`` covers the parentheses as well as the letter and its
    subscript — unlike matplotlib's own mathtext, which takes the parens from
    the symbol font whatever is wrapped.
    """
    return ax.text(0.96, 0.96, text, transform = ax.transAxes,
                   ha = "right", va = "top")


def _align_letters(fig, items, dx_pt: float = 4.0, dy_pt: float = 4.0):
    """Line the panel letters up across panels of different height.

    ``GridPlt._align_corner_badges`` insets by a fraction of *each* panel's own
    size, so a full-height population panel gets twice the vertical offset of a
    half-height correlation panel, and a wider panel gets a wider horizontal
    one.  Both offsets are constants in points here, so every ``)`` sits the
    same 4 pt inside its panel's right spine and 4 pt below its top spine,
    whatever the panel's size.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for txt, ax in items:
        pe = txt.get_window_extent(r)
        ae = ax.get_window_extent(r)
        tx = ae.x1 - dx_pt * fig.dpi / 72
        ty = ae.y1 - dy_pt * fig.dpi / 72
        x, y = txt.get_position()
        txt.set_position((x + (tx - pe.x1) / ae.width,
                          y + (ty - pe.y1) / ae.height))
    fig.canvas.draw()


def _ticks(xlim):
    """At most three x ticks: four columns halve the panel width the family's
    tick rule assumes, and a fourth label collides with its neighbour."""
    # the panels are twice the family's width, so the config's own tick count
    # fits again (the three-label cap was for the narrow page)
    return GridPlt._xticks(xlim)


def _corr_panel(ax, lines, xlim, real, labelled: bool, letter = None):
    """One Re or Im autocorrelation panel.

    ``labelled`` panels carry the ``+-1`` numbers and the quantity label on
    their right edge (the label at the family's own pin, so it sits inside the
    numbers' column where the dropped ``0`` would be); the others carry
    neither and stay bare.
    """
    GridPlt._plot_lines(ax, lines, take_real = real)
    GridPlt._style_axes(ax)
    ax.set_xlim(*xlim[0])
    ax.set_xticks(_ticks(xlim))
    GridPlt._anchor_end_xticks(ax, *xlim[0])
    GridPlt._normalize(ax, GridPlt._group_ylim(lines))
    # only +-1: the family drops the zero label
    ax.set_yticks([v for v in ax.get_yticks() if not np.isclose(v, 0.0)])
    # only the y numbers hug the axis; the x labels keep matplotlib's default
    # 3.5 pt so they sit on the same baseline as the population columns'
    ax.tick_params(axis = "y", pad = 1.5)
    if labelled:
        ax.yaxis.tick_right()
        ax.tick_params(left = False, labelleft = False,
                       right = True, labelright = True)
        ax.set_ylabel(_YLAB, rotation = 270)
        ax.yaxis.set_label_position("right")
        GridPlt._pin_ylabel(ax, "right")
    else:
        ax.tick_params(left = False, labelleft = False,
                       right = False, labelright = False)
    text = r"$\Re$" if real else r"$\Im$"
    # the seed position only; ``GridPlt._align_corner_badges`` sets the final
    # one, 2.5 % of the axes width/height inside the SE corner, as in
    # ``_reimgrid_panels``
    ax.set_title(text, x = 0.96, ha = "right", y = 0.02, va = "bottom",
                 bbox = GridPlt.TAG_BBOX)
    badges = [(ax.title, ax, "SE")]
    if letter is not None:
        _LETTERS.append((_letter(ax, letter), ax))
    return badges


# The scenario pairs the page compares, (first, second), named after the config
# letters: compare@AF is A against F.  The two bath timescales (C, D) and the
# two temperature limits (E, F) mirror the manuscript's paired robustness
# figures.
PAIRS = [
    ("A-base_line", "F-highT"),
    ("C-fast_bath", "D-slow_bath"),
    ("E-lowT",      "F-highT"),
]

# The stacked pages: one band per pair, top to bottom, with a single legend
# across the bands.  compare@EFCD is the temperature limits above the two bath
# timescales.
STACKS = [
    [("E-lowT", "F-highT"), ("C-fast_bath", "D-slow_bath")],
]


# %%
# 4. Main
def main(pairs = None, method: str = "bary", out: str | None = None,
         bar: bool = False):
    """One page per run: ``pairs`` is a list of (first, second) configs, one
    pair per band of the page, stacked top to bottom."""
    pairs = list(pairs or [("A-base_line", "F-highT")])
    if out is None:
        out = "./output/figures/compare@%s.pdf" % "".join(
            a[0].upper() + b[0].upper() for a, b in pairs)

    names = list(_fig4.VARIANTS)
    labels = {n: (r"\ttfamily HEOM" if n == "heom" else r"\ttfamily " + n.upper())
              for n in names}

    # one series and one window per config of the page
    series, windows = {}, {}
    for a, b in pairs:
        for cfg in (a, b):
            obs = _fig4._load(f"./output/data/{cfg}/", f"./output/data/{cfg}/",
                              method, names)
            pop, corr = _series(obs, names, labels)
            if not (pop and corr):
                raise SystemExit("a data directory is missing a population or a "
                                 "correlation series")
            series[cfg], windows[cfg] = (pop, corr), parse_xlims_plot(load_config(cfg))

    span = lambda w: w[0][1] - w[0][0]
    # first pair fixes the column widths; every config here is 4:3, so the
    # columns line up down the page
    a0, b0 = pairs[0]
    pa_s, ca_s = span(windows[a0][0]), span(windows[a0][1])
    pb_s, cb_s = span(windows[b0][0]), span(windows[b0][1])
    wide = [pa_s / (pa_s + ca_s), ca_s / (pa_s + ca_s)]
    widths = wide + [pb_s / (pb_s + cb_s), cb_s / (pb_s + cb_s)]

    n = len(pairs)
    # A stacked page carries the legend as a 16:1 strip above the bands, stretched
    # across the whole drawing width (both column pairs); a single pair keeps the
    # legend column on the right.  The strip needs its own height and a gap.
    stacked = n > 1
    bar_pt = 34.0
    height_in = GridPlt.H_BODY * n * (1 + PAIRSEAM * (n - 1))
    # the strip's gap is the top margin the label-free pages use, so the page has
    # the same breathing space above its first band as they do above their frame
    page_pt = (height_in + bar_pt / 72 * (1 if stacked else 0)) * 72
    bar_gap_pt = (1 - GridPlt.GRID_KW["top"]) * page_pt
    height_in += (bar_pt + bar_gap_pt) / 72 if stacked else 0
    # a doubled width, one band per pair plus the seam between bands
    fig = plt.figure(figsize = (2 * GridPlt.W, height_in))
    page_pt = height_in * 72
    # the bottom margin follows the tick font, not a fraction of the page, so
    # the gap to the paper edge is the same as on every other page
    bottom = GridPlt._bottom_frac(fig)
    top = 1 - (bar_pt + bar_gap_pt) / page_pt if stacked else GridPlt.GRID_KW["top"]
    # with the legend out of the way the panels take the family's own margins
    left_x = 0.04
    right_x = 0.96 if stacked else 0.84
    outer = fig.add_gridspec(n, 2, wspace = SEAM, hspace = PAIRSEAM,
                             left = left_x, right = right_x,
                             top = top, bottom = bottom)
    ax = {}
    for k, (a, b) in enumerate(pairs):
        left = outer[k, 0].subgridspec(2, 2, width_ratios = wide,
                                       wspace = 0.1, hspace = 0.1)
        right = outer[k, 1].subgridspec(2, 2, width_ratios = wide,
                                        wspace = 0.1, hspace = 0.1)
        ax[(k, "apop")] = fig.add_subplot(left[:, 0])
        ax[(k, "are")] = fig.add_subplot(left[0, 1])
        ax[(k, "aim")] = fig.add_subplot(left[1, 1])
        ax[(k, "bpop")] = fig.add_subplot(right[:, 0])
        ax[(k, "bre")] = fig.add_subplot(right[0, 1])
        ax[(k, "bim")] = fig.add_subplot(right[1, 1])

    letters = "abcdefghijkl"
    badges, tops = [], []
    for k, (a, b) in enumerate(pairs):
        (pop_a, corr_a), (pop_b, corr_b) = series[a], series[b]
        pop_wa, cor_wa = windows[a]
        pop_wb, cor_wb = windows[b]
        L = letters[4 * k: 4 * k + 4]

        GridPlt._pop_panel(ax[(k, "apop")], pop_a, tuple(pop_wa[0]),
                           _ticks(pop_wa))
        GridPlt._pop_split_labels(ax[(k, "apop")], "left")
        GridPlt._pop_panel(ax[(k, "bpop")], pop_b, tuple(pop_wb[0]),
                           _ticks(pop_wb))
        ax[(k, "bpop")].tick_params(left = False, labelleft = False,
                                    right = False, labelright = False)

        badges += _corr_panel(ax[(k, "are")], corr_a, cor_wa, True, labelled = False,
                              letter = r"$\mathtt{(%s_1)}$" % L[1])
        badges += _corr_panel(ax[(k, "aim")], corr_a, cor_wa, False, labelled = False,
                              letter = r"$\mathtt{(%s_2)}$" % L[1])
        badges += _corr_panel(ax[(k, "bre")], corr_b, cor_wb, True, labelled = True,
                              letter = r"$\mathtt{(%s_1)}$" % L[3])
        badges += _corr_panel(ax[(k, "bim")], corr_b, cor_wb, False, labelled = True,
                              letter = r"$\mathtt{(%s_2)}$" % L[3])
        for key, text in (((k, "apop"), r"$\mathtt{(%s)}$" % L[0]),
                          ((k, "bpop"), r"$\mathtt{(%s)}$" % L[2])):
            _LETTERS.append((_letter(ax[key], text), ax[key]))
        for key in ((k, "are"), (k, "bre")):
            ax[key].xaxis.set_tick_params(labelbottom = False, bottom = False)
        tops.append((ax[(k, "apop")], ax[(k, "bpop")]))

    GridPlt._align_corner_badges(fig, badges)
    _align_letters(fig, _LETTERS)


    # the legend: a 16:1 strip above the bands on a stacked page (transparent,
    # stretched to the drawing width), a fitted column on the right otherwise
    handles, names_leg = [], []
    for h, lab in zip(*ax[(0, "apop")].get_legend_handles_labels()):
        if lab and lab not in names_leg:
            handles.append(h)
            names_leg.append(lab)
    if stacked:
        bar_ax = fig.add_axes([left_x, 1 - (bar_pt + 6) / page_pt,
                               right_x - left_x, bar_pt / page_pt])
        bar_ax.axis("off")
        # the family's own bar frame (matplotlib's default: light face, grey
        # edge), so the strip looks like the target-*.pdf bar
        # expanded across the strip's own width, so the frame's edges land on the
        # two columns' outer frame lines (the bar pages use the same trick)
        # matplotlib draws a 0.2 x fontsize corner; the bar page (7.2 in wide,
        # 15 pt legend) therefore has 3 pt corners.  Keep that as a fraction of
        # the page so the corners look the same when both are printed at one
        # width.
        _pt = fig.get_size_inches()[0] * 72
        _fs = plt.rcParams["font.size"]
        round_kw = 0.2 * 15.0 * (_pt / (GridPlt.W * 72)) / _fs
        lg = bar_ax.legend(handles, names_leg, loc = "center", mode = "expand",
                           ncol = len(handles), bbox_to_anchor = (0, 0, 1, 1),
                           handlelength = 2.6, borderaxespad = 0.0,
                           framealpha = 1.0)
        # the frame line stays, the interior is left to whatever is behind it:
        # ``framealpha`` alone scales face and edge together, so the face colour
        # is cleared instead of the alpha
        lg.get_frame().set_facecolor("none")
        # matplotlib's radius is 0.2 x fontsize on every page; this page is twice
        # as wide as the bar page, so scale it to keep the same fraction of the
        # page and the corners match when both are printed at one width
        lg.get_frame().set_boxstyle(
            "round,pad=0,rounding_size=%.4f" % round_kw)
    else:
        lo = min(a.get_position().y0 for a in ax.values())
        hi = max(a.get_position().y1 for a in ax.values())
        leg_ax = fig.add_axes([0.8878, lo, 0.10, hi - lo])
        leg_ax.axis("off")
        target = (hi - lo) * fig.get_size_inches()[1] * 72
        spacing = 2.2
        for _ in range(4):
            leg_ax.legend(handles, names_leg, loc = "center",
                          ncol = 1, handlelength = 2.6, labelspacing = spacing,
                          borderaxespad = 0.0)
            fig.canvas.draw()
            h = leg_ax.get_legend().get_window_extent(
                fig.canvas.get_renderer()).height
            h_pt = h * 72 / fig.dpi
            if abs(h_pt - target) < 0.1:
                break
            spacing += (target - h_pt) / ((len(handles) - 1)
                                          * plt.rcParams["font.size"])
        print("legend frame %.2f pt vs panel band %.2f pt" % (h_pt, target))
        # matplotlib draws a 0.2 x fontsize corner; the bar page (7.2 in wide,
        # 15 pt legend) therefore has 3 pt corners.  Keep that as a fraction of
        # the page so the corners look the same when both are printed at one
        # width.
        _pt = fig.get_size_inches()[0] * 72
        _fs = plt.rcParams["font.size"]
        round_kw = 0.2 * 15.0 * (_pt / (GridPlt.W * 72)) / _fs
        leg_ax.get_legend().get_frame().set_boxstyle(
            "round,pad=0,rounding_size=%.4f" % round_kw)

    ensure_dir(os.path.dirname(out))
    with PdfPages(out) as pdf:
        if bar:
            hs, labs = ax[(0, "apop")].get_legend_handles_labels()
            x0, x1 = GridPlt._legend_xy([ax[(0, "apop")], ax[(0, "bpop")]])
            GridPlt._legend_bar(hs, labs, x0, x1, pdf)
        pdf.savefig(fig)
    plt.close(fig)
    print("wrote %s: %d pair(s), widths %s" % (out, n, widths))


# %%
if __name__ == "__main__":
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("-pair", default = None,
                   help = "one pair by its letters, e.g. AF (default: every "
                          "pair of PAIRS)")
    p.add_argument("-stack", default = None,
                   help = "a stacked page by its letters, e.g. EFCD (default: "
                          "every entry of STACKS)")
    p.add_argument("-method", default = "bary")
    p.add_argument("-out", default = None,
                   help = "only with -pair or -stack: override the file name")
    p.add_argument("--bar", action = "store_true",
                   help = "emit the 16:1 legend bar as the first page")
    args = p.parse_args()

    def by_letters(pairs, want):
        w = want.upper()
        found = [[pr] for pr in pairs
                 if (pr[0][0] + pr[1][0]).upper() == w]
        if not found:
            raise SystemExit("no pair %r in PAIRS (%s)" % (
                want, ", ".join(a[0] + b[0] for a, b in pairs)))
        return found[0]

    runs = []
    if args.stack:
        w = args.stack.upper()
        runs = [[pr for pr in grp if (pr[0][0] + pr[1][0]).upper() in
                 (w[0:2], w[2:4])] for grp in STACKS]
        runs = [r for r in runs if len(r) == 2]
        if not runs:
            raise SystemExit("no stack %r in STACKS" % args.stack)
    elif args.pair:
        runs = [by_letters(PAIRS, args.pair)]
    else:
        runs = [[pr] for pr in PAIRS] + [list(grp) for grp in STACKS]

    for pairs in runs:
        main(pairs = pairs, method = args.method,
             out = args.out if len(runs) == 1 else None, bar = args.bar)
