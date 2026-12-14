#!/usr/bin/env python
"""Demo figure: the reference against the high-temperature scenario, side by side.

Four columns, two rows:

    population of A | auto-correlation of A (Re above, Im below) |
    population of B | auto-correlation of B (Re above, Im below)

Each config is drawn as the same population -> correlation pair, so the two
halves are read identically.  Column widths keep each config's own
population:correlation window ratio (the reference 32:24, high temperature
16:12), and each config takes half the page.

``--short`` writes the same page for a two-column typeset as
``compare-short@<letters>.pdf``: every window loses its last tick range, the
right-hand legend column becomes rounded boxes with the label inside instead of
a line sample with the text beside it, and the sheet is as wide as the shorter
content needs at the long page's own points-per-time-unit.  A stacked page keeps
the horizontal line + text strip, which has the room for it.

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
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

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
# 4. Short page (two-column typeset)
# The long sheet is a fixed 2W wide, its band at 0.04..0.84 decides the curve
# scale, and the legend column is a fixed 10 % of the page.  The short sheet
# keeps that curve scale and lets the width follow the shortened content, so
# the margins it starts from are the long page's own, measured in points on its
# 1036.8 pt sheet: a fraction of a narrower page would shrink the 41.5 pt frame
# inset the family uses.  It then trims them: half of the long page's edge gap
# off the right and the same width off the left, so the legend sits 7.25 pt from
# the paper edge and the sheet is 14.5 pt narrower than the content alone would
# make it.
_EDGE_GAP_PT   = 14.5                        # legend frame -> paper edge, long page
_PAGE_EDGE_PT  = _EDGE_GAP_PT / 2            # 7.25 on the short page
_LEFT_PT       = 0.04 * 2 * GridPlt.W * 72 - _EDGE_GAP_PT / 2   # 41.47 -> 34.22
_LEGEND_GAP_PT = 51.4 - _EDGE_GAP_PT / 2     # band -> legend frame, 44.15
_INNER         = 0.10                        # population|correlation wspace
_HSPACE        = 0.10                        # Re|Im row wspace
#: The boxed entry's sides, in points: the chip is the line sample's 2.6 em
#: stood on its side, so its width and height swap places.
_CHIP_LONG_PT  = 41.60
_CHIP_SHORT_PT = 16.40
#: One boxed entry: the chip's short side plus a ``borderpad`` either side, and
#: no text column, so the frame is these two numbers wide whatever the label.
_BOX_ENTRY_EM  = (_CHIP_SHORT_PT / plt.rcParams["font.size"]
                  + 2 * plt.rcParams["legend.borderpad"])
#: ``Legend._init_legend_box`` makes a cell ``fs*hh - 0.35*fs*(hh - 0.7)``
#: tall, i.e. ``fs*(0.65*hh + 0.245)``; this is the ``handleheight`` whose cell
#: is the chip's long side.
_HANDLE_HEIGHT = (_CHIP_LONG_PT / plt.rcParams["font.size"] - 0.245) / 0.65
#: The chip's corner radius, in points, and its circular in the handler's
#: uniformly scaled cell.
_CORNER_PT     = 3.0
#: CMTT12's cap height in em: the measured ink of ``CHM``/``HEOM`` is 10.12 pt
#: at 16 pt.  The labels are capitals, so centring the cap band is what centres
#: the glyphs; the text box's descent carries no ink and would lift them.
_CAP_EM        = 10.12 / 16


def _drop_last_tick(win):
    """``[[lo, hi], n] -> [[lo, hi - (hi - lo)/n], n - 1]``: drop one tick range.

    The step is the long window's own, so the short axis reads ``0 8 16 24``
    where the long one reads ``0 8 16 24 32`` and ends on the last tick it
    keeps.  The step is exact for every shipped config (8, 12, 4).
    """
    (lo, hi), n = win
    if n < 2:
        raise ValueError("a window needs two tick pieces to lose one")
    return [[lo, hi - (hi - lo) / n], n - 1]


def _short_layout(long_windows, windows, pairs, stacked):
    """Width (in), x-fractions and gaps of the short sheet.

    The long page is fixed first (``2W``) and its points-per-time-unit is
    whatever fills the band, so dropping the last tick range of every window
    must narrow the sheet *correspondingly* rather than rescale the curves.
    The band is therefore sized from the shortened spans at the long page's own
    scale, and the width is that band plus the measured margins -- the boxed
    legend column is narrower than the line+text one, which is the second half
    of the reduction.  The height does not move, so the page ratio falls.

    The **gaps** are set from this page's own long gaps in points: the
    population|correlation and the scenario gaps take a third of them
    (18.81 -> 6.27 and 39.50 -> 13.17 pt on a pair page), and the Re|Im row gap
    half (12.53 -> 6.27), which is the same fraction because the band height is
    the same in both sheets.  Each is then converted back to the wspace the
    gridspec wants (``gap = wspace * average axis width``).

    Returns ``(width_in, left_x, right_x, legend_rect, gaps)``; ``legend_rect``
    is ``(x, width)`` in figure fractions, or ``None`` on a stacked page whose
    legend is a strip across the band.
    """
    band_long = (0.92 if stacked else 0.80) * 2 * GridPlt.W * 72
    half_long = band_long / (2 + SEAM)
    span = lambda ws: sum(w[0][1] - w[0][0] for w in ws)
    long_span = span(long_windows[pairs[0][0]])
    u = half_long / (long_span * (1 + _INNER / 2))
    inner = _INNER * long_span * u / 2 / 3      # a third of the long gap
    seam = SEAM * half_long / 3
    short_span = span(windows[pairs[0][0]])
    half = short_span * u + inner
    band = 2 * half + seam
    gaps = dict(inner = 2 * inner / (short_span * u),
                seam  = seam / half,
                # half the long row gap, as the wspace that draws it: the rows
                # grow when the gap shrinks, so the fraction is ``2h/(4+h)``
                # rather than ``h/2``
                hspace = 2 * _HSPACE / (4 + _HSPACE))
    left = _LEFT_PT
    if stacked:
        width_pt = left + band + left
        return (width_pt / 72, left / width_pt, (left + band) / width_pt,
                None, gaps)
    legend_pt = _BOX_ENTRY_EM * plt.rcParams["font.size"]
    width_pt = left + band + _LEGEND_GAP_PT + legend_pt + _PAGE_EDGE_PT
    rect = ((left + band + _LEGEND_GAP_PT) / width_pt, legend_pt / width_pt)
    return width_pt / 72, left / width_pt, (left + band) / width_pt, rect, gaps


class _BoxHandle:
    """A legend entry drawn as a rounded box with its label inside.

    It carries the drawn curve's colour, dash and linewidth, which is all the
    handler needs: the entry *is* the style sample.  The width matters for the
    dash phase, because ``lines.scale_dashes`` scales a pattern by it.
    """

    def __init__(self, color, ls, lw, text):
        self.color, self.ls, self.lw, self.text = color, ls, lw, text


def _loop_pattern(ls, width, height, lw):
    """Dash sequence that tiles this closed box with whole periods.

    ``BoxStyle.Round`` is *one* path that starts and ends at the same point, and
    a dash pattern cannot wrap a path, so at that seam one gap is cut in two:
    the pieces sum to ``off + (L mod P)`` whatever the dash phase is, because
    the remainder is geometry and not phase.  With phase 0 on the default
    pattern that was 5.955 pt across the seam against 3.975 pt elsewhere
    (measured on the raster, 4.18 against 2.2 pt of visible gap).
    ``L = 2(w + h) - 1.5072 dr`` for this box (the corners are quadratic
    Beziers, ``1.6232 dr`` each, not quarter circles).  Scaling the whole
    sequence by ``L / (k P)`` with ``k = round(L / P)`` makes the loop exactly
    ``k`` periods long, so the seam falls on a period boundary, nothing is
    split, and every gap round the loop is the same size; for this chip that is
    ``k = 20`` and a scale of 1.018, i.e. 1.527 / 4.047 pt against the curve's
    1.500 / 3.975, the on:off ratio untouched.

    Returns ``(0.0, scaled sequence)``, or ``None`` for a solid edge, and keeps
    the pattern as drawn when the correction would exceed 15 % (a period longer
    than the loop would otherwise be rescaled out of recognition).
    """
    key = {"--": "lines.dashed_pattern", "-.": "lines.dashdot_pattern",
           ":": "lines.dotted_pattern"}.get(ls if isinstance(ls, str) else "")
    if key is None:
        return None
    seq = plt.rcParams[key]                     # the pattern the curves use
    loop = 2 * (width + height) - 1.5072 * _CORNER_PT
    period = sum(seq) * lw                      # ``lines.scale_dashes`` is on
    k = max(1, round(loop / period))
    scale = loop / (k * period)
    if abs(scale - 1) > 0.15:
        return None
    return (0.0, [x * scale for x in seq])


class _BoxHandler(HandlerBase):
    """Draw one entry as a rounded box whose edge is the curve's own style.

    The box fills the handle cell the legend already reserves
    (``handlelength`` x ``handleheight`` in em), so its width is exactly the
    width of the line sample it replaces -- 41.6 pt at 16 pt, which holds
    ``\\ttfamily HEOM`` (32.8 pt, measured) with 4.4 pt either side.  The label
    moves out of the legend's text column into the box, which is why the caller
    passes ``""`` labels and no ``handletextpad``.  The cell's lower-left is
    ``(-xdescent, -ydescent)`` -- the convention ``HandlerPatch`` draws with --
    so the box fills the cell exactly; drawing it at ``(xdescent, ydescent)``
    lifted every chip by ``2 * ydescent`` (5.6 pt at 16 pt and
    ``handleheight = 1.2``), which put the first entry against the frame's top
    and the last one adrift from its bottom.  The cell is laid out in points and
    scaled uniformly, so a 3 pt ``rounding_size`` stays circular on any page.

    Three details keep the chip a faithful sample of its curve.  The edge takes
    the curve's linewidth and is round-capped: a patch keeps ``Patch``'s butt
    caps otherwise, which draws a dotted edge as short square dashes where the
    curve draws long round ones.  The dash sequence is scaled by at most a
    couple of percent so whole periods tile the closed path
    (``_loop_pattern``), because a pattern cannot wrap the seam and one gap
    would otherwise be ``off + (L mod P)`` long.  And the label is placed on its
    baseline, ``_CAP_EM`` below the cell's centre, so the capitals sit centred
    instead of riding high on an empty descent.

    The face is a 10 % tint of the curve's colour, so the chip reads as a filled
    swatch while the black label stays legible.  The opacity goes into the face
    colour rather than a patch-level ``alpha``, which would fade the edge as
    well -- the same rule the ``Re``/``Im`` tags follow.

    The chip stands on its side in the right-hand column: the cell is
    ``_CHIP_SHORT_PT`` wide and ``_CHIP_LONG_PT`` tall, and the label runs
    **clockwise** (``rotation = 270``, the family's right-hand ``ylabel``
    convention).  With ``rotation_mode = "anchor"`` the glyphs' up axis is +x,
    so the baseline sits ``_CAP_EM/2`` left of the cell's centre to centre the
    cap band across the chip's short side.
    """

    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        box = FancyBboxPatch(
            (-xdescent, -ydescent), width, height,
            boxstyle = "round,pad=0,rounding_size=%g" % _CORNER_PT,
            mutation_aspect = 1.0, transform = trans,
            facecolor = to_rgba(orig_handle.color, 0.1),
            edgecolor = orig_handle.color, linewidth = orig_handle.lw)
        box.set_capstyle("round")
        tiled = _loop_pattern(orig_handle.ls, width, height, orig_handle.lw)
        if tiled is not None:
            box.set_linestyle(tiled)
        txt = Text(-xdescent + width / 2 - _CAP_EM * fontsize / 2,
                   -ydescent + height / 2,
                   orig_handle.text, transform = trans,
                   rotation = 270, rotation_mode = "anchor",
                   ha = "center", va = "baseline", fontsize = fontsize)
        return [box, txt]


# %%
# 5. Main
def main(pairs = None, method: str = "bary", out: str | None = None,
         bar: bool = False, short: bool = False):
    """One page per run: ``pairs`` is a list of (first, second) configs, one
    pair per band of the page, stacked top to bottom.  ``short`` writes the
    two-column sheet: every window loses its last tick range, the right-hand
    legend column is boxed, and the page is only as wide as that content
    needs."""
    pairs = list(pairs or [("A-base_line", "F-highT")])
    if out is None:
        out = "./output/figures/%s@%s.pdf" % (
            "compare-short" if short else "compare",
            "".join(a[0].upper() + b[0].upper() for a, b in pairs))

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
    # the long windows are the scale reference; the short page draws the
    # dropped-last-tick ones
    long_windows = windows
    if short:
        windows = {cfg: tuple(_drop_last_tick(w) for w in ws)
                   for cfg, ws in windows.items()}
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
    # the long page is a doubled width, one band per pair plus the seam between
    # bands; the short page's width follows its shortened content at that same
    # curve scale, and the height is untouched
    if short:
        width_in, left_x, right_x, legend_rect, gaps = _short_layout(
            long_windows, windows, pairs, stacked)
    else:
        width_in, left_x, right_x, legend_rect = (
            2 * GridPlt.W, 0.04, 0.96 if stacked else 0.84, None)
        gaps = dict(inner = _INNER, seam = SEAM, hspace = _HSPACE)
    fig = plt.figure(figsize = (width_in, height_in))
    page_pt = height_in * 72
    # the bottom margin follows the tick font, not a fraction of the page, so
    # the gap to the paper edge is the same as on every other page
    bottom = GridPlt._bottom_frac(fig)
    top = 1 - (bar_pt + bar_gap_pt) / page_pt if stacked else GridPlt.GRID_KW["top"]
    # the short page's gaps are a third (seam, pop|corr) and a half (Re|Im) of
    # the long page's; the long page keeps its own
    outer = fig.add_gridspec(n, 2, wspace = gaps["seam"], hspace = PAIRSEAM,
                             left = left_x, right = right_x,
                             top = top, bottom = bottom)
    ax = {}
    for k, (a, b) in enumerate(pairs):
        left = outer[k, 0].subgridspec(2, 2, width_ratios = wide,
                                       wspace = gaps["inner"],
                                       hspace = gaps["hspace"])
        right = outer[k, 1].subgridspec(2, 2, width_ratios = wide,
                                        wspace = gaps["inner"],
                                        hspace = gaps["hspace"])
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
    # stretched to the drawing width), a fitted column on the right otherwise.
    # Only the column is boxed: the strip has the horizontal room for the
    # family's line + text, and the boxes are there for a legend that must fit
    # a narrow slot.
    entries, names_leg = [], []
    for h, lab in zip(*ax[(0, "apop")].get_legend_handles_labels()):
        if lab and lab not in names_leg:
            entries.append(h)
            names_leg.append(lab)
    boxed = short and not stacked
    if boxed:
        # the box takes the entry's colour and dash from the curve that was
        # drawn, so the legend cannot drift from the panels; the label moves
        # into the box, which is why the legend's own labels are empty
        handles = [_BoxHandle(h.get_color(), h.get_linestyle(),
                              h.get_linewidth(), lab)
                   for h, lab in zip(entries, names_leg)]
        labels = [""] * len(handles)
        extra = dict(handler_map = {_BoxHandle: _BoxHandler()},
                     handletextpad = 0.0)
    else:
        handles, labels, extra = entries, names_leg, {}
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
        lg = bar_ax.legend(handles, labels, loc = "center", mode = "expand",
                           ncol = len(handles), bbox_to_anchor = (0, 0, 1, 1),
                           handlelength = 2.6, borderaxespad = 0.0,
                           framealpha = 1.0, **extra)
        # the frame line stays, the interior is left to whatever is behind it:
        # ``framealpha`` alone scales face and edge together, so the face colour
        # is cleared instead of the alpha
        lg.get_frame().set_facecolor("none")
        # matplotlib's radius is 0.2 x fontsize on every page; this page is twice
        # as wide as the bar page, so scale it to keep the same fraction of the
        # page and the corners match when both are printed at one width
        lg.get_frame().set_boxstyle(
            "round,pad=0,rounding_size=%.4f" % round_kw)
        if short:
            fig.canvas.draw()
            h_pt = lg.get_window_extent(fig.canvas.get_renderer()).height * 72 / fig.dpi
            print("strip legend %.2f pt tall in a %.1f pt band" % (h_pt, bar_pt))
    else:
        lo = min(a.get_position().y0 for a in ax.values())
        hi = max(a.get_position().y1 for a in ax.values())
        lx, lw = legend_rect if legend_rect is not None else (0.8878, 0.10)
        leg_ax = fig.add_axes([lx, lo, lw, hi - lo])
        leg_ax.axis("off")
        target = (hi - lo) * fig.get_size_inches()[1] * 72
        # the cell is the chip stood on its side when boxed, the family's line
        # sample (2.6 em, matplotlib's 0.7 em height) otherwise
        cell = (dict(handlelength = _CHIP_SHORT_PT / plt.rcParams["font.size"],
                     handleheight = _HANDLE_HEIGHT)
                if boxed else dict(handlelength = 2.6))
        spacing = 2.2
        for _ in range(4):
            leg_ax.legend(handles, labels, loc = "center",
                          ncol = 1, labelspacing = spacing,
                          borderaxespad = 0.0, **cell, **extra)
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
        if boxed:
            # the column is as wide as the slot reserved for it; report the
            # residual rather than assume it
            fig.canvas.draw()
            w_pt = leg_ax.get_legend().get_window_extent(
                fig.canvas.get_renderer()).width * 72 / fig.dpi
            print("boxed legend frame %.2f pt in a %.2f pt slot"
                  % (w_pt, lw * width_in * 72))

    ensure_dir(os.path.dirname(out))
    with PdfPages(out) as pdf:
        if bar:
            # the bar is a 16:1 strip, so it carries line samples: a chip stands
            # on its side and could not sit in it
            hs, labs = ax[(0, "apop")].get_legend_handles_labels()
            x0, x1 = GridPlt._legend_xy([ax[(0, "apop")], ax[(0, "bpop")]])
            GridPlt._legend_bar(hs, labs, x0, x1, pdf)
        pdf.savefig(fig)
    plt.close(fig)
    print("wrote %s: %d pair(s), %.2f x %.2f pt, widths %s"
          % (out, n, width_in * 72, height_in * 72, widths))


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
    p.add_argument("--short", action = "store_true",
                   help = "write the two-column sheet compare-short@*.pdf: every "
                          "window loses its last tick range, the legend entries "
                          "are boxed, and the page is only as wide as that content")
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
             out = args.out if len(runs) == 1 else None, bar = args.bar,
             short = args.short)
