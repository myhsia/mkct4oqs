# %%
"""Convergence of the shared barycentric denominator: the one parameter, honestly.

Three panels, one page map:

- page 1 -- the legend bar (the house convention of the other figures);
- page 2 -- the body, three panels:
    (a) error against the denominator degree ``L`` at the full moment set.  This is
        the curve the one-parameter claim rests on, and it has a **minimum**: past it
        more poles fit the samples and extrapolate worse;
    (b) error against the number of moments consumed, with the degree the rule
        chooses printed at every depth -- the chosen degree grows with the data;
    (c) the scalar autocorrelation at ``L`` below, at and above the optimum against
        HEOM, which is the visual form of (a).

Reads ``output/bary_scan.json`` (written by ``bary_scan.py``); no solve is repeated
here.  The fitted method's error is drawn as a horizontal reference in (a) and (b)
when the archive carries its correlation matrix.

Usage:
    python bary_scan.py          # writes the cache
    python FIG8@bary_conv.py     # reads it
"""
# %%
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import ensure_dir                                   # noqa: E402

SCAN = "./output/bary_scan.json"
COLOR = {"A-base_line": "C0", "E-fast_bath": "C3", "CF-verification": "C2"}
MARK = {"A-base_line": "o", "E-fast_bath": "s", "CF-verification": "^"}
LABEL = {"A-base_line": "A-base_line",
         "E-fast_bath": "E-fast_bath",
         "CF-verification": "CF-verification"}
#: The order whose curves panel (c) draws, per configuration.
CURVE_CFG = "A-base_line"
#: Display band of the error panels.  A depth outside it is drawn clipped and
#: labelled, never silently dropped: the ladder spans ten decades at the shallow
#: end and an unclipped axis would flatten the region the figure is about.
ERR_LO, ERR_HI = 0.05, 50.0
FS = 12


def _finite(rows, key = "E"):
    return [r for r in rows if r.get(key) is not None
            and np.isfinite(r[key]) and r[key] > 0]


def _logticks(ax):
    ax.set_yscale("log")
    ax.set_ylim(ERR_LO, ERR_HI)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axhspan(ERR_LO, ERR_LO * 1.6, color = "0.6", alpha = 0.25, lw = 0)
    ax.axhspan(ERR_HI / 1.6, ERR_HI, color = "0.6", alpha = 0.25, lw = 0)


def _clipped(x, y, ax, color, marker):
    """Plot with values outside the band pinned to its edge and marked."""
    yc = np.clip(y, ERR_LO * 1.02, ERR_HI / 1.02)
    ax.plot(x, yc, "-" + marker, color = color, ms = 4, lw = 1.4)
    for xi, yi, yci in zip(x, y, yc):
        if yi > yci * 1.001 or yi < yci * 0.999:
            ax.plot([xi], [yci], marker, color = color, ms = 9,
                    markerfacecolor = "none", markeredgewidth = 1.3)
    return yc


def _reference(ax, data):
    """Horizontal mark for the fitted method's own error, per configuration."""
    for prefix, ref in data.get("reference", {}).items():
        e = ref.get("reference_E")
        if e and np.isfinite(e) and ERR_LO < e < ERR_HI:
            ax.axhline(e, color = COLOR.get(prefix, "k"), ls = ":", lw = 1.0,
                       alpha = 0.75)


def panel_ladder(ax, data):
    """(a) error against the denominator degree at the full moment set."""
    for prefix, rows in data["ladder"].items():
        good = _finite(rows)
        if not good:
            continue
        L = [r["L"] for r in good]
        E = [r["E"] for r in good]
        _clipped(L, E, ax, COLOR[prefix], MARK[prefix])
        k = int(np.argmin(E))
        ax.plot([L[k]], [max(E[k], ERR_LO * 1.02)], "*", color = COLOR[prefix],
                ms = 13, markeredgecolor = "k", markeredgewidth = 0.4, zorder = 5)
    _reference(ax, data)
    _logticks(ax)
    ax.set_xlabel("denominator degree $L$")
    ax.set_ylabel("error (%)")
    ax.set_title("(a) the ladder has an optimum", fontsize = FS)
    ax.grid(alpha = 0.25)


def panel_depth(ax, data):
    """(b) error against the moments consumed, with the chosen degree printed."""
    for prefix, rows in data["depth"].items():
        good = _finite(rows)
        if not good:
            continue
        N = [r["N_mom"] for r in good]
        E = [r["E"] for r in good]
        yc = _clipped(N, E, ax, COLOR[prefix], MARK[prefix])
        top = good[-1]
        ax.annotate(f"$L$={top['L']}", (top["N_mom"], yc[-1]),
                    textcoords = "offset points", xytext = (-4, 9),
                    ha = "right", fontsize = FS - 2, color = COLOR[prefix])

    _reference(ax, data)
    _logticks(ax)
    ax.set_xlabel("moments consumed $N_{\\rm mom}$")
    ax.set_ylabel("error (%)")
    ax.set_title("(b) the chosen degree grows with the data", fontsize = FS)
    ax.grid(alpha = 0.25)


def panel_curves(ax, data):
    """(c) the scalar autocorrelation at three orders against HEOM."""
    block = data["curves"].get(CURVE_CFG)
    if not block or not block.get("series"):
        ax.text(0.5, 0.5, "no curve cache", transform = ax.transAxes, ha = "center")
        return
    t = np.asarray(block["t"])
    heom = np.asarray(block["heom"])[:, 0]
    for k, (order, series) in enumerate(sorted(block["series"].items(),
                                               key = lambda kv: int(kv[0]))):
        y = np.asarray(series)[:, 0]
        ax.semilogy(t, np.abs(y - heom) + 1e-12, ls = ["--", "-.", ":"][k % 3],
                    lw = 1.5, color = f"C{k}", label = f"$L$ = {order}")
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$|\mathrm{Re}\,C - \mathrm{Re}\,C_{\rm HEOM}|$")
    ax.set_title(f"(c) deviation: lower, at, above the optimum", fontsize = FS)
    ax.legend(fontsize = FS - 2, frameon = False)
    ax.grid(alpha = 0.25)


def main(scan_path = SCAN):
    if not os.path.exists(scan_path):
        raise FileNotFoundError(
            f"{scan_path} is missing; run `python bary_scan.py` first (it writes "
            "the degree and depth ladders this figure reads)")
    with open(scan_path) as f:
        data = json.load(f)
    fig, axs = plt.subplots(1, 3, figsize = (16.0, 4.6), constrained_layout = True)
    panel_ladder(axs[0], data)
    panel_depth(axs[1], data)
    panel_curves(axs[2], data)

    handles = [Line2D([], [], color = COLOR[p], ls = "-", marker = MARK[p], ms = 4,
                      lw = 1.4) for p in data["ladder"]]
    labels = [LABEL.get(p, p) for p in data["ladder"]]
    handles.append(Line2D([], [], color = "k", ls = "None", marker = "*", ms = 11,
                          lw = 0))
    labels.append("ladder minimum")
    handles.append(Line2D([], [], color = "k", ls = ":", lw = 1.0))
    labels.append("fitted method (same config)")

    path = "./output/figures/bary_conv.pdf"
    ensure_dir(os.path.dirname(path))
    with PdfPages(path) as pdf:
        bar = plt.figure(figsize = (16.0, 1.1))
        bar.legend(handles, labels, loc = "center", ncol = 5, frameon = False,
                   fontsize = FS + 1)
        pdf.savefig(bar)
        plt.close(bar)
        pdf.savefig(fig)
    plt.close(fig)
    print("wrote " + path)

    # the numbers the figure encodes, so the caption can quote them
    for prefix, rows in data["ladder"].items():
        good = _finite(rows)
        if good:
            best = min(good, key = lambda r: r["E"])
            print(f"  {prefix}: best E {best['E']:.4f} % at L = {best['L']} "
                  f"(ladder {good[0]['L']}..{good[-1]['L']})")


if __name__ == "__main__":
    main()

# %%
