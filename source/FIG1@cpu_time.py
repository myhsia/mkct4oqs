#!/usr/bin/env python
"""CPU time of the moment calculation for A-base_line (matrix projection).

Reads the ``timing_<case>`` arrays that a run with a serial engine
(``-njobs 1``; ``-time`` forces it for a one-case run) writes into
``output/data/A-base_line/moments.<method>.mat.npz`` (per-order CPU/wall time,
order 0 the setup) and draws the accumulated iteration cost (setup excluded)
against the number of moments for the four cases and the two engines.
Colour encodes the case, marker/linestyle the engine.  Like the other figures,
page 1 is the 16:1 legend bar and page 2 the 16:9 body; the PDF is
``output/figures/cpu@A-base_line.pdf``.

Usage:
    python FIG1@cpu_time.py
"""
import os, sys, platform, subprocess

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import ensure_dir, moments_filename, load_timing   # noqa: E402
from pltools import GridPlt             # noqa: E402

PREFIX = "A-base_line"
DATA   = "./output/data/" + PREFIX + "/"
COLOR  = {"qhm": "C3", "qah": "C0", "chm": "C4", "cah": "C2"}
METHOD = {"block_sp": ("-", "o", "block-sparse"),
          "symbolic": ("--", "s", "symbolic")}
CASES  = ["qhm", "qah", "chm", "cah"]
FS = 13                                # table font size


def _sysctl(key):
    try:
        out = subprocess.run(["sysctl", "-n", key], capture_output = True,
                             text = True, check = True).stdout
        return " ".join(out.split())
    except Exception:
        return ""


def cpu_model():
    """Chip and logical core count of the current machine, e.g.
    ``Apple M1, 8 cores``."""
    cores = os.cpu_count() or 1
    try:
        if sys.platform == "darwin":
            chip = _sysctl("machdep.cpu.brand_string") or _sysctl("hw.model")
        elif sys.platform.startswith("linux"):
            chip = ""
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        chip = line.split(":", 1)[1].strip()
                        break
            chip = " ".join(chip.split()) or platform.processor()
        else:
            chip = platform.processor() or platform.machine()
    except Exception:
        chip = platform.machine()
    return f"{chip or platform.machine()}, {cores} cores"


def _tex(s):
    """Escape the LaTeX special characters (text.usetex is active)."""
    for ch in "&%$#_{}":
        s = s.replace(ch, "\\" + ch)
    return s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")


MODEL = _tex(cpu_model())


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


def main():
    data = load()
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
    fig.subplots_adjust(left = 0.08, right = 0.92, bottom = 0.17, top = 0.97)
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
    ax.set_xlabel("Number of moments")
    ax.set_ylabel(rf"CPU time ($\lg$) on \ttfamily {MODEL}",
                  rotation = 270, labelpad = 15, fontsize = 13)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
    ax.set_xticks(range(1, nmax + 1, 4))
    ax.set_xlim(1, nmax)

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
    main()
