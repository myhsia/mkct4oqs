#!/usr/bin/env python
"""CPU time of the moment calculation for A-base_line (matrix projection).

Reads the ``# SECTION accumulated`` block of ``output/data/A-base_line/cpu_time.txt``
(written by ``cpu_time.py``; the per-order cost accumulated over one run, with the
one-time basis construction excluded) and draws it against the number of moments
for the four cases and the two engines.  Colour encodes the case, marker/linestyle the engine.  Like
the other figures, page 1 is the 16:1 legend bar and page 2 the 16:9 body;
the PDF is ``output/figures/cpu@A-base_line.pdf``.

Usage:
    python FIG0@cpu_time.py
"""
import os, sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import ensure_dir          # noqa: E402
from pltools import GridPlt             # noqa: E402

PREFIX = "A-base_line"
COLOR  = {"qhm": "C3", "qah": "C0", "chm": "C4", "cah": "C2"}
METHOD = {"block_sp": ("-", "o", "block-sparse"),
          "symbolic": ("--", "s", "symbolic")}
CASES  = ["qhm", "qah", "chm", "cah"]


def load(path):
    """Per-N totals: {(method, case): [(N, cpu), ...]}."""
    data, section = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("# SECTION"):
                section = line.split()[-1]
                continue
            if not line or line.startswith("#") or section != "accumulated":
                continue
            method, case, n, cpu, wall, t0, t1 = line.split()
            data.setdefault((method, case), []).append((int(n), float(cpu)))
    return data


def main():
    data = load("./output/data/" + PREFIX + "/cpu_time.txt")
    nmax = max(n for pts in data.values() for n, _ in pts)

    fig = plt.figure(figsize = (GridPlt.W, GridPlt.H_BODY))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left = 0.08, right = 0.92, bottom = 0.17, top = 0.97)
    for (method, case), pts in sorted(data.items()):
        pts.sort()
        n = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        ls, marker, _ = METHOD[method]
        ax.semilogy(n, y, color = COLOR[case], ls = ls, marker = marker,
                    ms = 5, lw = 1.5)
    ax.set_xlabel("Number of moments")
    ax.set_ylabel(r"CPU time ($\lg$)", rotation = 270, labelpad = 15)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
    ax.set_xticks(range(1, nmax + 1, 4))
    ax.set_xlim(1, nmax)

    # page 1: separate legend bar (case colours + engine styles)
    handles = [Line2D([], [], color = COLOR[c], lw = 1.5) for c in CASES]
    labels = [rf"\ttfamily {c.upper()}" for c in CASES]
    for method in ("block_sp", "symbolic"):
        ls, marker, name = METHOD[method]
        handles.append(Line2D([], [], color = "k", ls = ls, marker = marker,
                              ms = 5, lw = 1.5))
        labels.append(rf"\ttfamily {name}")
    ensure_dir("./output/figures")
    GridPlt._pin_ylabel(ax, "right")
    with PdfPages("./output/figures/cpu@" + PREFIX + ".pdf") as pdf:
        x0, x1 = GridPlt._legend_xy([ax])
        GridPlt._legend_bar(handles, labels, x0, x1, pdf,
                            legend_kwargs = {"fontsize": 11,
                                             "handlelength": 2.2,
                                             "columnspacing": 1.0})
        pdf.savefig(fig)
    print("wrote ./output/figures/cpu@" + PREFIX + ".pdf")


if __name__ == "__main__":
    main()
