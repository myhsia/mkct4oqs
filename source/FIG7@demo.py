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
    ax.tick_params(pad = 1.5)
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


# %%
# 4. Main
def main(a: str = "A-base_line", b: str = "F-highT",
         method: str = "bary", out: str | None = None,
         bar: bool = False):
    # the page is named after the two config letters unless told otherwise
    if out is None:
        out = "./output/figures/compare@%s%s.pdf" % (a[0].upper(), b[0].upper())
    names = list(_fig4.VARIANTS)
    labels = {n: (r"\ttfamily HEOM" if n == "heom" else r"\ttfamily " + n.upper())
              for n in names}

    obs_a = _fig4._load(f"./output/data/{a}/", f"./output/data/{a}/", method, names)
    obs_b = _fig4._load(f"./output/data/{b}/", f"./output/data/{b}/", method, names)
    pop_a, corr_a = _series(obs_a, names, labels)
    pop_b, corr_b = _series(obs_b, names, labels)
    if not (pop_a and corr_a and pop_b and corr_b):
        raise SystemExit("a data directory is missing a population or a "
                         "correlation series")

    pop_wa, cor_wa = parse_xlims_plot(load_config(a))
    pop_wb, cor_wb = parse_xlims_plot(load_config(b))

    # Column widths keep each config's own population:correlation ratio (one
    # time scale within a config) while each config takes half the page, so the
    # two are mirrored rather than sized by their absolute spans (the high-T
    # window is half as long and would otherwise be squeezed to half the width).
    span = lambda w: w[0][1] - w[0][0]
    pa_s, ca_s = span(pop_wa), span(cor_wa)
    pb_s, cb_s = span(pop_wb), span(cor_wb)
    widths = [pa_s / (pa_s + ca_s), ca_s / (pa_s + ca_s),
              pb_s / (pb_s + cb_s), cb_s / (pb_s + cb_s)]

    # A doubled width: the panels carry twice as many points per unit time, and
    # the figure is meant to be inserted at its natural size (~28 cm), not
    # squeezed back into the text width — the fonts are absolute points, so at
    # 14 cm they would halve.
    fig = plt.figure(figsize = (2 * GridPlt.W, GridPlt.H_BODY))
    # Nested grids: each scenario is a pair with the family's own geometry
    # (``wspace = hspace = 0.1``), and the seam between the two scenarios is
    # its own value, so the pair reads as one block and the scenario change as
    # a break.  No phantom spacer axes: still four plotting columns.
    wide = [pa_s / (pa_s + ca_s), ca_s / (pa_s + ca_s)]
    outer = fig.add_gridspec(2, 2, wspace = SEAM, hspace = 0,
                             left = 0.04, right = 0.84,
                             top = 0.96, bottom = 0.15)
    left = outer[:, 0].subgridspec(2, 2, width_ratios = wide,
                                   wspace = 0.1, hspace = 0.1)
    right = outer[:, 1].subgridspec(2, 2, width_ratios = wide,
                                    wspace = 0.1, hspace = 0.1)
    ax = {
        "apop": fig.add_subplot(left[:, 0]),
        "are":  fig.add_subplot(left[0, 1]),
        "aim":  fig.add_subplot(left[1, 1]),
        "bpop": fig.add_subplot(right[:, 0]),
        "bre":  fig.add_subplot(right[0, 1]),
        "bim":  fig.add_subplot(right[1, 1]),
    }

    # populations, outside edges: the reference reads on the left, the
    # high-temperature one on the right, so their ticks never meet the
    # correlation columns
    GridPlt._pop_panel(ax["apop"], pop_a, tuple(pop_wa[0]), _ticks(pop_wa))
    GridPlt._pop_split_labels(ax["apop"], "left")
    GridPlt._pop_panel(ax["bpop"], pop_b, tuple(pop_wb[0]), _ticks(pop_wb))
    # shares the reference population's 0..1 scale: no numbers, no labels
    ax["bpop"].tick_params(left = False, labelleft = False,
                           right = False, labelright = False)

    # autocorrelations, Re above Im, tags and ticks on the outside edge
    # the reference column is bare; the high-T column carries both scales
    badges = [
        _corr_panel(ax["are"], corr_a, cor_wa, True,  labelled = False,
                    letter = r"$\mathtt{(b_1)}$"),
        _corr_panel(ax["aim"], corr_a, cor_wa, False, labelled = False,
                    letter = r"$\mathtt{(b_2)}$"),
        _corr_panel(ax["bre"], corr_b, cor_wb, True,  labelled = True,
                    letter = r"$\mathtt{(d_1)}$"),
        _corr_panel(ax["bim"], corr_b, cor_wb, False, labelled = True,
                    letter = r"$\mathtt{(d_2)}$"),
    ]
    for key, text in (("apop", r"$\mathtt{(a)}$"), ("bpop", r"$\mathtt{(c)}$")):
        _LETTERS.append((_letter(ax[key], text), ax[key]))
    GridPlt._align_corner_badges(fig, [b for pair in badges[:4] for b in pair])
    _align_letters(fig, _LETTERS)

    # the top row carries no x tick labels (house rule for a two-row grid)
    for key in ("are", "bre"):
        ax[key].xaxis.set_tick_params(labelbottom = False, bottom = False)



    # centred over the plotting area
    fig.supxlabel("Time", x = (0.04 + 0.84) / 2, y = 0, va = "bottom")


    # one entry per case, in the VARIANTS order, in the space the wider canvas
    # leaves on the right
    handles, names_leg = [], []
    for h, lab in zip(*ax["apop"].get_legend_handles_labels()):
        if lab and lab not in names_leg:
            handles.append(h)
            names_leg.append(lab)
    # the legend axes sit on the population panel band, and the entry spacing is
    # fitted so the frame's top and bottom land on that band's edges (the frame
    # grows by 4 * font.size per unit of labelspacing)
    leg_ax = fig.add_axes([0.8878, 0.15, 0.10, 0.81])
    leg_ax.axis("off")
    pop_box = ax["apop"].get_position()
    target = pop_box.height * fig.get_size_inches()[1] * 72
    spacing = 2.2
    for _ in range(3):
        leg_ax.legend(handles, names_leg, loc = "center",
                      ncol = 1, handlelength = 2.6, labelspacing = spacing,
                      borderaxespad = 0.0)
        fig.canvas.draw()
        h = leg_ax.get_legend().get_window_extent(fig.canvas.get_renderer()).height
        h_pt = h * 72 / fig.dpi
        if abs(h_pt - target) < 0.1:
            break
        spacing += (target - h_pt) / ((len(handles) - 1) * plt.rcParams["font.size"])
    print("legend frame %.2f pt vs population frame %.2f pt" % (h_pt, target))

    ensure_dir(os.path.dirname(out))
    with PdfPages(out) as pdf:
        if bar:
            handles, labs = ax["apop"].get_legend_handles_labels()
            x0, x1 = GridPlt._legend_xy([ax["apop"], ax["bpop"]])
            GridPlt._legend_bar(handles, labs, x0, x1, pdf)
        pdf.savefig(fig)
    plt.close(fig)
    print(f"wrote {out}: 2x4 demo panel, widths {widths}")


# %%
if __name__ == "__main__":
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("-pair", default = None,
                   help = "one pair by its letters, e.g. AF (default: every "
                          "pair of PAIRS)")
    p.add_argument("-method", default = "bary")
    p.add_argument("-out", default = None,
                   help = "only with -pair: override the file name")
    p.add_argument("--bar", action = "store_true",
                   help = "emit the 16:1 legend bar as the first page")
    args = p.parse_args()
    if args.pair:
        want = args.pair.upper()
        chosen = [pr for pr in PAIRS
                  if (pr[0][0] + pr[1][0]).upper() == want]
        if not chosen:
            raise SystemExit("no pair %r in PAIRS (%s)"
                             % (args.pair, ", ".join(a[0] + b[0] for a, b in PAIRS)))
    else:
        chosen = PAIRS
    for a, b in chosen:
        main(a = a, b = b, method = args.method,
             out = args.out if len(chosen) == 1 else None, bar = args.bar)
