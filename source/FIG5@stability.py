#!/usr/bin/env python
"""High-order stability: the two engines' matrix moments, order by order.

Reads one ``moments.block_sp.mat.npz`` and one ``moments.symbolic.mat.npz``
(both produced at the same ``-nmax``, normally by one cluster job per case) and
draws, for each of the four cases, the relative difference of the two 4x4
matrix moments per order:

    err_n = ||Omega_n^block_sp - Omega_n^symbolic||_F / ||Omega_n^symbolic||_F

The moments alternate parity: ``Omega_n`` is a real matrix at even ``n`` and a
purely imaginary one at odd ``n`` (the ``E_ij`` basis).  The two curves are
therefore the real and the imaginary content, each on its own orders and each
with a live denominator: ``Re`` on the even orders (blue), ``Im`` on the odd
ones (red), the colours of ``FIG0@corrmat``.

``-block`` and ``-symbolic`` take a directory, a file or a glob; the case
arrays are collected across the archives, so four per-case cluster jobs are
read as one set.  Page 1 the 16:1 legend bar, page 2 the 16:9 2x2 body.

Usage:
    python FIG5@stability.py [-block GLOB] [-symbolic GLOB] [-out PDF]
"""
# %%
# 1. Requirements
import os, sys, glob, argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import ensure_dir, load_moments   # noqa: E402
from pltools import GridPlt                    # noqa: E402

CASES = [("qhm", "QHM"), ("qah", "QAH"), ("chm", "CHM"), ("cah", "CAH")]
C_RE, C_IM = "C0", "C3"     # real blue, imaginary red (as in FIG0@corrmat)

## 2. Arguments
parser = argparse.ArgumentParser(
    description = "High-order moment stability figure (block_sp vs symbolic).")
parser.add_argument("-block", type = str,
                    default = "./output/data/A-base_line_hi/moments.block_sp.mat.npz")
parser.add_argument("-symbolic", type = str,
                    default = "./output/data/A-base_line_hi/moments.symbolic.mat.npz")
parser.add_argument("-out", type = str,
                    default = "./output/figures/stability@A-base_line.pdf")
args = parser.parse_args()


def collect(pattern):
    """Case-keyed moments from every archive matching ``pattern``.

    A match may be a directory (one cluster job's ``-outdir``), in which case
    its ``moments.*.npz`` archives are taken; a file is read directly.
    """
    paths = []
    for hit in sorted(glob.glob(pattern)):
        if os.path.isdir(hit):
            paths += sorted(glob.glob(os.path.join(hit, "moments.*.npz")))
        elif os.path.isfile(hit):
            paths.append(hit)
    if not paths:
        raise FileNotFoundError("no archive matches " + pattern)
    series = {}
    for path in paths:
        for key, value in load_moments(path).items():
            # an mpmath number that leaked out of the symbolic engine makes the
            # array dtype=object and only surfaces later, inside the figure
            if value.dtype not in (np.float64, np.complex128):
                raise SystemExit("%s: %s is %s, expected float64 or complex128"
                                 % (os.path.basename(path), key, value.dtype))
            series[key] = value
    return series


def errors(series):
    """Per-case (orders, relative error) across the orders both engines share."""
    out = {}
    for case, _label in CASES:
        if case not in series["block"] or case not in series["symbolic"]:
            continue
        b = np.asarray(series["block"][case], dtype = np.complex128)
        s = np.asarray(series["symbolic"][case], dtype = np.complex128)
        orders, err = [], []
        for i in range(min(len(b), len(s))):
            ref = np.linalg.norm(s[i].ravel())
            if ref == 0:
                continue
            orders.append(i + 1)
            err.append(np.linalg.norm((b[i] - s[i]).ravel()) / ref)
        out[case] = (np.asarray(orders), np.asarray(err))
    return out


## 3. Read the archives
data = {"block": collect(args.block), "symbolic": collect(args.symbolic)}
errs = errors(data)
if not errs:
    raise SystemExit("no case present in both archives")

## 4. Figure: page 1 the legend bar, page 2 the 2x2 body
ensure_dir(os.path.dirname(os.path.abspath(args.out)))
with PdfPages(args.out) as pdf:
    handles = [Line2D([], [], color = C_RE, ls = "none", marker = "o", ms = 5,
                      label = r"\ttfamily Re (even orders)"),
               Line2D([], [], color = C_IM, ls = "none", marker = "s", ms = 5,
                      label = r"\ttfamily Im (odd orders)")]
    labels = [h.get_label() for h in handles]

    # Same grid as FIG0@corrmat: shared axes, one margin set, tight gaps, so
    # the tick labels live on the left column and the bottom row only.
    # a grid of cases, not of quantities: no sharing, so each panel can hide its
    # own interior labels; the limits are set explicitly below
    fig, axs = GridPlt._new_grid(
        {'wspace': 0.1, 'hspace': 0.1,
         'left': 0.10, 'right': 0.93, 'top': 0.93, 'bottom': 0.16},
        figsize = (GridPlt.W, GridPlt.H_BODY), nrow = 2,
        share_x = False, share_y = False)
    nmax = max(len(v[0]) for v in errs.values())
    # one common error window, so a panel means the same thing in every case
    tight = [np.log10(v[1][v[1] > 0]).min() for v in errs.values()] or [-18.0]
    slopes = {c: [[], []] for c in errs}      # [Re, Im] fitted decades per order
    y_lo, y_hi = -21.0, 1.0
    badges = []
    for idx, (ax, (case, label)) in enumerate(zip(axs.ravel(), CASES)):
        # case tag in an inner corner, in the Re/Im rounded box (pltools)
        row, col = divmod(idx, 2)
        x_pos, ha = (0.96, "right") if col == 0 else (0.04, "left")
        y_pos, va = (0.00, "bottom") if row == 0 else (0.88, "top")
        corner = ("SE" if col == 0 else "SW") if row == 0 else (
                 "NE" if col == 0 else "NW")
        ax.set_title(r"\ttfamily " + label, x = x_pos, y = y_pos, ha = ha,
                     va = va, fontsize = 13, bbox = GridPlt.TAG_BBOX)
        badges.append((ax.title, ax, corner))
        if case in errs:
            n, e = errs[case]
            even = n % 2 == 0
            with np.errstate(divide = "ignore"):
                y = np.log10(np.where(e > 0, e, np.nan))
            ax.plot(n[even], y[even], ls = "none", marker = "o", ms = 4,
                    alpha = 0.6, color = C_RE)
            ax.plot(n[~even], y[~even], ls = "none", marker = "s", ms = 4,
                    alpha = 0.6, color = C_IM)
            # straight-line trend of lg(err) against the order, over every
            # finite point of the full range (an order where the two engines
            # agree bitwise has lg(0) = -inf and cannot be drawn at all)
            for mask, colour, slope in ((even, C_RE, slopes[case][0]),
                                        (~even, C_IM, slopes[case][1])):
                nn, yy = n[mask], y[mask]
                good = np.isfinite(yy)
                if good.sum() < 3:
                    continue
                b, a = np.polyfit(nn[good], yy[good], 1)
                seg = np.array([nn.min(), nn.max()])
                ax.plot(seg, a + b * seg, ls = "--", lw = 1.1, alpha = 0.6,
                        color = colour)
                slope.append(b)
        else:
            # the two engines have not both reached this case yet
            ax.text(0.5, 0.5, r"\ttfamily pending", transform = ax.transAxes,
                    ha = "center", va = "center", color = "gray",
                    fontsize = 13)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(1, nmax)
        ax.set_xticks(range(1, nmax + 1, 7))
    # interior labels off after every set_xticks: re-setting the ticks re-creates
    # the labels, so hiding them inside the loop above is undone
    # shared axes hand the same Tick object to every member of a group, so
    # ``tick_params`` cannot silence one panel; hide the whole axis object
    for row in range(2):
        for col in range(2):
            if col > 0:
                axs[row, col].set_yticklabels([])
            if row < 1:
                axs[row, col].set_xticklabels([])
    print('DEBUG visible', axs[0,1].yaxis.get_visible(), axs[0,0].yaxis.get_visible(), axs[0,1].get_yticklabels()[0].get_visible() if axs[0,1].get_yticklabels() else None)
    fig.supxlabel("Moment order", y = 0.035, fontsize = 13)
    # One label for the whole right column, pinned LABEL_BASE_PT from its
    # spine exactly as FIG4@robustness does it: a transparent overlay axes
    # spanning both right panels carries it (set_axis_off would hide the
    # label itself, so only the ticks and spines are removed).
    p0, p1 = axs[0, 1].get_position(), axs[1, 1].get_position()
    over = fig.add_axes([p1.x0, p1.y0, p0.x1 - p1.x0, p0.y1 - p1.y0],
                        frameon = False)
    over.set_xticks([])
    over.set_yticks([])
    for spine in over.spines.values():
        spine.set_visible(False)
    over.set_ylabel(r"Relative error ($\lg$)", rotation = 270, labelpad = 15)
    over.yaxis.set_label_position("right")
    GridPlt._pin_ylabel(over, "right")
    for ax in axs.ravel():
        ax.set_yticks([1, -6, -11, -16, -21])
    GridPlt._align_corner_badges(fig, badges)
    # page 1: the shared 16:1 bar, spanning the top row, written before the body
    x0, x1 = GridPlt._legend_xy([axs[0, 0], axs[0, 1]])
    GridPlt._legend_bar(handles, labels, x0, x1, pdf)
    pdf.savefig(fig)
    plt.close(fig)

## 5. Report (measured)
print("wrote " + args.out)
for case, _label in CASES:
    if case not in errs:
        continue
    n, e = errs[case]
    sr, si = slopes.get(case, ((), ()))
    print("[%s] %d orders, max rel = %.3e (order %d), last = %.3e"
          "  trend: Re %.2f, Im %.2f decades/order"
          % (case, len(n), e.max(), n[int(np.argmax(e))], e[-1],
             sr[0] if sr else float("nan"), si[0] if si else float("nan")))

# %%
