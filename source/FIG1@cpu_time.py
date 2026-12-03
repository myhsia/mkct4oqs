#!/usr/bin/env python
"""CPU time of the moment calculation for A-base_line (matrix projection).

Reads the ``timing_<case>`` arrays that a run with a serial engine
(``-njobs 1``; ``-time`` forces it for a one-case run) writes into
``output/data/A-base_line/moments.<method>.mat.npz`` (per-order CPU/wall time,
order 0 the setup) and draws the accumulated iteration cost (setup excluded)
against the number of moments for the four cases and the two engines.
Colour encodes the case, marker/linestyle the engine.  One line inside the
frame, at its south-east corner, names the machine the benchmark was measured
on and the day its run began (not the finish: the four cases run in parallel
and do not stop together); both are recorded with the timing in the archive,
and ``-model`` overrides the name.  Like the other figures, page 1 is the 16:1
legend bar and page 2 the 16:9 body; the PDF is
``output/figures/cpu@A-base_line.pdf``.

Usage:
    python FIG1@cpu_time.py [-model TEXT]
"""
import argparse
import os, re, sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import (ensure_dir, moments_filename, load_timing,   # noqa: E402
                     load_bench)
from paths import cpu_model              # noqa: E402
from pltools import GridPlt             # noqa: E402

PREFIX = "A-base_line"
DATA   = "./output/data/" + PREFIX + "/"
COLOR  = {"qhm": "C3", "qah": "C0", "chm": "C4", "cah": "C2"}
METHOD = {"block_sp": ("-", "o", "block-sparse"),
          "symbolic": ("--", "s", "symbolic")}
CASES  = ["qhm", "qah", "chm", "cah"]
FS = 13                                # table font size


def _tex(s):
    """Escape the LaTeX special characters (text.usetex is active)."""
    for ch in "&%$#_{}":
        s = s.replace(ch, "\\" + ch)
    return s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")


def _clean_chip(label: str) -> str:
    """Drop what makes a recorded CPU name contradict itself.

    ``/proc/cpuinfo`` returns the SKU, which carries its own core count
    (``AMD EPYC 7502 32-Core Processor``), while the recorded count is the
    *usable* one (``8 cores`` under a Slurm allocation).  Both are true, but
    printed side by side they read as a contradiction, so the SKU's count,
    the vendor marks and a clock tail are removed before display; the usable
    count stays.
    """
    s = label
    for pat in (r"\s*\((?:R|TM|r|tm)\)", r"\s*\bCPU\b", r"\s*@\s*[\d.]+\s*GHz"):
        s = re.sub(pat, "", s)
    s = re.sub(r"\s*\b\d+-\s*[Cc]ore(?:\s+Processor)?\b", "", s)
    return re.sub(r"\s+", " ", s).strip(" ,")


def benchmark_label(model = None):
    """``(host, start)`` of the run that measured these timings.

    The archive names the machine and the finish time, so a benchmark taken on
    the cluster is not labelled with the laptop that draws it; ``-model``
    overrides the host, and an archive that predates the metadata falls back to
    this machine, which is only right when the timings were made here.
    """
    hosts, starts = set(), set()
    for method in METHOD:
        host, start = load_bench(DATA + moments_filename(method, "matrix"))
        if host or start:
            hosts.add(host)
            starts.add(start)
    if len(hosts) > 1 or len(starts) > 1:
        print("warning: the two archives were benchmarked on different runs: "
              f"{sorted(hosts)} {sorted(starts)}", flush = True)
    host = model or (sorted(hosts)[0] if hosts else "") or cpu_model()
    host = _clean_chip(host)
    start = sorted(starts)[0] if starts else ""
    return host, start


def load(data_dir = DATA):
    """Accumulated iteration CPU time: {(method, case): [(N, cpu), ...]}.

    ``timing_<case>`` is ``[order, cpu_s, wall_s]`` with order 0 the one-time
    setup, so the plotted value at N is ``cpu(N) - cpu(0)``.
    """
    data = {}
    for method in METHOD:
        for case, arr in load_timing(
                data_dir + moments_filename(method, "matrix")).items():
            arr = np.asarray(arr, dtype = float)
            body = arr[arr[:, 0] >= 1]
            cpu = body[:, 1] - arr[0, 1]
            data[(method, case)] = list(zip(body[:, 0].astype(int), cpu))
    return data


def main(model = None):
    data = load()
    host, start = benchmark_label(model)
    nmax = max(n for pts in data.values() for n, _ in pts)

    def fit(method, case):
        """Trend (block c*N^p, symbolic A*exp(bN)) fitted from N=2 for the
        harmonic cases and from N=4 for the anharmonic ones."""
        n0 = 4 if case in ("qah", "cah") else 2
        pts = [(n, y) for n, y in data[(method, case)] if n >= n0]
        n = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        if method == "block_sp":
            p, lnc = np.polyfit(np.log(n), np.log(y), 1)
            return (lambda t: np.exp(lnc) * np.asarray(t, float) ** p,
                    rf"N^{{{p:.1f}}}")
        b, lna = np.polyfit(n, np.log(y), 1)
        return (lambda t: np.exp(lna) * np.exp(b * np.asarray(t, float)),
                rf"\upe^{{{b:.2f}N}}")

    fig = plt.figure(figsize = (GridPlt.W, GridPlt.H_BODY))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(**{k: v for k, v in GridPlt.GRID_KW.items()
                             if k in ('left', 'right', 'bottom', 'top')})
    trends = {}
    # symbolic first, block-sparse on top
    for method in ("symbolic", "block_sp"):
        for case in CASES:
            pts = sorted(data[(method, case)])
            n = np.array([p[0] for p in pts])
            y = np.array([p[1] for p in pts])
            ls, marker, _ = METHOD[method]
            # markers: the measured points; lines: the per-method trend
            ax.semilogy(n, y, color = COLOR[case], ls = "none",
                        marker = marker, ms = 5, alpha = 0.6)
            trend, label = fit(method, case)
            trends[(method, case)] = label
            nt = np.arange(1, nmax + 1)
            ax.semilogy(nt, trend(nt), color = COLOR[case], ls = ls,
                        lw = 1.5, alpha = 0.6)
    # no bottom label: the x quantity joins the vertical label on the right
    ax.set_ylabel(r"CPU time ($\lg$) vs number of moments",
                  rotation = 270, labelpad = 15, fontsize = 13)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
    ax.set_xticks(range(1, nmax + 1, 4))
    ax.set_xlim(1, nmax)
    # Which machine measured this benchmark, and on what day, in one line at
    # the frame's south-east corner: right-aligned inside the axes, where the
    # block-sparse curves reach only ~0.2 of the height at N = 25.  The date is
    # the day of the run's start -- the cases stop at different times -- and it
    # is set without the time: the archive keeps the full ISO stamp.
    if start:
        day = start[:10] if len(start) >= 10 else start
        ax.text(0.99, 0.02,
                rf"Run on \underline{{\strut\texttt{{{_tex(host)}}}}} on "
                rf"\underline{{\strut\texttt{{{_tex(day)}}}}}",
                transform = ax.transAxes, ha = "right", va = "bottom",
                fontsize = 13)

    # north-west table: header text, then a case-colour dot + case row
    def _column(method, x_col):
        _, marker, name = METHOD[method]
        dots = []
        texts = [ax.text(x_col, 0.975, rf"\ttfamily {name}",
                         transform = ax.transAxes, va = "center", ha = "left",
                         fontsize = FS, zorder = 3)]
        for i, case in enumerate(CASES):
            y = 0.975 - 0.095 * (i + 1)
            dots.append(ax.add_line(Line2D(
                [x_col + 0.004], [y], transform = ax.transAxes,
                color = COLOR[case], ls = "none", marker = marker, ms = 4,
                zorder = 3)))
            label = trends[(method, case)]
            texts.append(ax.text(
                x_col + 0.020, y,
                rf"\ttfamily {case.upper()} ${label}$",
                transform = ax.transAxes, va = "center", ha = "left",
                fontsize = FS, color = COLOR[case], zorder = 3))
        return dots, texts

    x_left = 0.02
    left_dots, left_texts = _column("block_sp", x_left)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    bbs = [t.get_window_extent(rend).transformed(inv) for t in left_texts]
    x_text0 = min(b.x0 for b in bbs)
    x_text1 = max(b.x1 for b in bbs)
    y_text0 = min(b.y0 for b in bbs)
    y_text1 = max(b.y1 for b in bbs)
    mx, my = 0.008, 0.012
    bx = min(x_text0, x_left - 0.004) - mx     # box left
    sep = x_text1 + mx                          # tight after the 1st column
    cell = sep - bx                             # both cells this wide
    by, bh = y_text0 - my, (y_text1 - y_text0) + 2 * my

    right_dots, right_texts = _column("symbolic", sep + (x_left - bx))

    # leave the same top margin as the left frame margin (physical distance)
    w_ax = fig.get_size_inches()[0] * ax.get_position().width
    h_ax = fig.get_size_inches()[1] * ax.get_position().height
    top_margin = bx * w_ax / h_ax
    sh = max(0.0, (by + bh) - (1.0 - top_margin))
    if sh > 0:
        for t in left_texts + right_texts:
            x, y = t.get_position()
            t.set_position((x, y - sh))
        for ln in left_dots + right_dots:
            ln.set_ydata(np.asarray(ln.get_ydata()) - sh)
        by -= sh

    GridPlt.round_box(
        ax, (bx, by), 2 * cell, bh, rounding_size = 0.015,
        facecolor = to_rgba(GridPlt.TAG_BBOX["facecolor"],
                            GridPlt.TAG_BBOX["alpha"] / 2),
        edgecolor = to_rgba("k", GridPlt.TAG_BBOX["alpha"]),
        lw = 0.7, zorder = 2.5)
    ax.add_line(Line2D([sep, sep], [by + my, by + bh - my],
                       transform = ax.transAxes,
                       color = to_rgba("k", GridPlt.TAG_BBOX["alpha"]),
                       lw = 0.5, zorder = 2.6))

    # page 1: separate legend bar (case colours + engine styles)
    handles = [Line2D([], [], color = COLOR[c], lw = 1.5) for c in CASES]
    labels = [rf"\ttfamily {c.upper()}" for c in CASES]
    ensure_dir("./output/figures")
    GridPlt._pin_ylabel(ax, "right")
    with PdfPages("./output/figures/cpu@" + PREFIX + ".pdf") as pdf:
        x0, x1 = GridPlt._legend_xy([ax])
        GridPlt._legend_bar(handles, labels, x0, x1, pdf)
        pdf.savefig(fig)
    print("wrote ./output/figures/cpu@" + PREFIX + ".pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = __doc__)
    ap.add_argument("-model", default = None,
                    help = "override the machine named on the axis (default: "
                           "the host recorded with the benchmark)")
    args = ap.parse_args()
    main(model = args.model)
