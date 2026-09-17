# %%
# Surface-hopping comparison figures:  sf@<prefix>.pdf  (HEOM + 4 SH cases)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from pltools import GridPlt, parse_xlims
from fsutils import load_config, ensure_dir, load_npz


CASES = ["qhm", "qah", "chm", "cah"]
VARIANTS = {
    "qhm":  ("C3", "-", 1.5, 1.0),
    "qah":  ("C0", ":", 1.5, 1.0),
    "chm":  ("C4", "-", 1.8, 0.5),
    "cah":  ("C2", ":", 1.8, 0.5),
    "heom": ("k",  "-", 1.2, 1.0),
}


def _load(prefix, method, name):
    d = "./output/data/" + prefix + "/"
    suffix = "heom" if name == "heom" else method + "_" + name
    t, pop    = load_npz(d + "pop_"   + suffix + ".npz")
    _, cohe_p = load_npz(d + "cohe_"  + suffix + ".npz")
    _, cohe_m = load_npz(d + "cohem_" + suffix + ".npz")
    _, C_mu   = load_npz(d + "corr_"  + suffix + ".npz")
    _, C_x    = load_npz(d + "xorr_"  + suffix + ".npz")
    return t, pop, {"+": cohe_p, "-": cohe_m}, C_mu, C_x


def main(prefix: str, method: str):
    params = load_config(prefix)
    xlims  = parse_xlims(params["xlims"], reorder = True)
    results = {n: _load(prefix, method, n) for n in CASES + ["heom"]}
    names = list(results)

    ensure_dir("./output/figures")
    out = "./output/figures/" + method + "@" + prefix + ".pdf"
    with PdfPages(out) as pdf:
        (x_min, x_max), x_step = xlims[-2:]
        fig = plt.figure()
        ax = fig.add_subplot(111)
        # Figure 1. Populations
        mkct = [n for n in names if n != "heom"]
        for n in names:
            t, P, _, _, _ = results[n]
            if n == "heom":
                color, ls, lw, alpha = VARIANTS[n]
                ax.plot(t, P[:, 0], color = color, ls = ls,
                        alpha = alpha, lw = lw,
                        label = r"\ttfamily " + n.upper())
                ax.plot(t, P[:, 1], color = color, ls = ls,
                        alpha = alpha / 2, lw = lw)
                continue
            p, q = mkct[mkct.index(n) % 2], mkct[2 + mkct.index(n) % 2]
            ax.plot(t, P[:, 0],
                    color = VARIANTS[n][0], ls = VARIANTS[n][1],
                    alpha = VARIANTS[p][3], lw = VARIANTS[p][2],
                    label = r"\ttfamily " + n.upper())
            ax.plot(t, P[:, 1],
                    color = VARIANTS[n][0], ls = VARIANTS[n][1],
                    alpha = VARIANTS[q][3], lw = VARIANTS[q][2])
        ax.set_xlabel(r"Time")
        ax.set_xlim(xlims[-2])
        ax.set_xticks(np.arange(x_min, x_max + (x_max - x_min) / x_step,
                                (x_max - x_min) / x_step))
        ax.set_ylabel(r"$\expval*{\kbproj0(t)}$\qquad $\expval*{\kbproj1(t)}$",
                      rotation = 270, labelpad = 15)
        ax.yaxis.set_label_position("right")
        ax.set_ylim(-.05, 1.05)
        ax.set_yticks(np.arange(0.0, 1.5, .5))
        plt.legend(mode = "expand", bbox_to_anchor = (0, 1.02, 1, 0.2),
                   loc = "lower left", borderaxespad = 0, ncol = len(VARIANTS))
        pdf.savefig(fig)
        plt.close(fig)

        # Figure 2 & 3. Autocorrelation & Crossing Correlation Function
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{S_x(t) S_x(0)}$",
                         r"$\expval*{S_x(t) S_y(0)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            plot_data = [
                [(results[n][0], results[n][3], *VARIANTS[n],
                  [-1, 1, 2], r"\ttfamily " + n.upper()) for n in names],
                [(results[n][0], results[n][4], *VARIANTS[n],
                  [-1, 1, 2], r"\ttfamily " + n.upper()) for n in names]],
            pdf = pdf, close_fig = True
        )

        # Figure 4 & 5. Coherence ±
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{S_+(t)}$", r"$\expval*{S_-(t)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            plot_data = [
                [(results[n][0], results[n][2]["+"], *VARIANTS[n],
                  [-.5, .5, 2], r"\ttfamily " + n.upper()) for n in names],
                [(results[n][0], results[n][2]["-"], *VARIANTS[n],
                  [-.5, .5, 2], r"\ttfamily " + n.upper()) for n in names]],
            pdf = pdf, close_fig = True
        )


RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-weak_tunneling",
    "E-strong_tunneling",
    "F-fast_bath",
    "G-slow_bath",
    "H-lowT",
    "I-highT",
    "J-weak_coupling",
    "K-strong_coupling",
    "L-linear_quad",
]
if __name__ == "__main__":
    methods = sys.argv[1:] or ["mash", "fssh"]
    for method in methods:
        for prefix in RUNLIST:
            main(prefix, method)

# %%
