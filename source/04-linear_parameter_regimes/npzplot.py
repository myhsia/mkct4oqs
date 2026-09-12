# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from sharecfg import load_config
from pade_mkct.runner import load_npz
from pltools import GridPlt


def main(prefix: str, variants: np.array):
    names = list(variants)
    # 2. Loading parameters and data
    params    = load_config(prefix)
    raw_xlims = params["xlims"]
    xlims     = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
    # Load the npz data saved by mkct_matrix.py
    results = {}
    for n in names:
        t, pop    = load_npz("./output/data/" + prefix + "/pop_"   + n + ".npz")
        _, cohe_p = load_npz("./output/data/" + prefix + "/cohe_"  + n + ".npz")
        _, cohe_m = load_npz("./output/data/" + prefix + "/cohem_" + n + ".npz")
        _, C_mu   = load_npz("./output/data/" + prefix + "/corr_"  + n + ".npz")
        _, C_x    = load_npz("./output/data/" + prefix + "/xorr_"  + n + ".npz")
        cohe = {"+": cohe_p, "-": cohe_m}
        results[n] = (t, pop, cohe, C_mu, C_x)
    # Plotting
    with PdfPages("./output/figures/matrix@" + prefix + ".pdf") as pdf:
        (x_min, x_max), x_step = xlims
        fig = plt.figure()
        ax = fig.add_subplot(111)
        # Figure 1. Populations
        mkct = [n for n in names if n != "heom"]
        for n in names:
            t, P, _, _, _ = results[n]
            if n == "heom":
                color, ls, lw, alpha = variants[n]
                ax.plot(t, P[:, 0],
                        color = color, ls = ls,
                        alpha = alpha, lw = lw,
                        label = r"\ttfamily " + n.upper())
                ax.plot(t, P[:, 1],
                        color = color, ls = ls,
                        alpha = alpha/2,lw = lw)
                continue
            p, q = mkct[mkct.index(n) % 2], mkct[2 + mkct.index(n) % 2]
            ax.plot(t, P[:, 0],
                    color = variants[n][0], ls = variants[n][1],
                    alpha = variants[p][3], lw = variants[p][2],
                    label = r"\ttfamily " + n.upper())
            ax.plot(t, P[:, 1],
                    color = variants[n][0], ls = variants[n][1],
                    alpha = variants[q][3], lw = variants[q][2])
        ax.set_xlabel(r"Time")
        ax.set_xlim(xlims[0])
        ax.set_xticks(np.arange(x_min, x_max + (x_max - x_min) / x_step,
                                (x_max - x_min) / x_step))
        ax.set_ylabel(r"$\expval*{\kbproj0(t)}$\qquad $\expval*{\kbproj1(t)}$",
                      rotation = 270, labelpad = 15)
        ax.yaxis.set_label_position("right")
        ax.set_ylim(-.05, 1.05)
        ax.set_yticks(np.arange(0.0, 1.5, .5))
        plt.legend(mode = "expand",     bbox_to_anchor = (0, 1.02, 1, 0.2),
                   loc  = "lower left", borderaxespad  = 0,
                   ncol = len(variants))
        pdf.savefig(fig)
        plt.close(fig)

        # Figure 2 & 3. Autocorrelation & Crossing Correlation Function
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{S_x(t) S_x(0)}$",
                         r"$\expval*{S_x(t) S_y(0)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            cut       = False,
            plot_data = [
                [(results[n][0], results[n][3], *variants[n],
                  [-1, 1, 2], r"\ttfamily " + n.upper()) for n in variants],
                [(results[n][0], results[n][4], *variants[n],
                  [-1, 1, 2], r"\ttfamily " + n.upper()) for n in variants]],
            pdf = pdf, close_fig = True
        )

        # Figure 4 & 5. Coherence ±
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{S_+(t)}$", r"$\expval*{S_-(t)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            cut       = False,
            plot_data = [
                [(results[n][0], results[n][2]["+"], *variants[n],
                  [-.5, .5, 2], r"\ttfamily " + n.upper()) for n in variants],
                [(results[n][0], results[n][2]["-"], *variants[n],
                  [-.5, .5, 2], r"\ttfamily " + n.upper()) for n in variants]],
            pdf = pdf, close_fig = True
        )


# Define the running demo list
VARIANTS = {
    "qhm":  ("C3", "-", 1.5, 1.0),
    "qah":  ("C0", ":", 1.5, 1.0),
    "chm":  ("C4", "-", 1.8, 0.5),
    "cah":  ("C2", ":", 1.8, 0.5),
    "heom": ("k",  "-", 1.2, 1.0),
}
RUNLIST = [
    "40-base_line",
    "41-slow_system",
    "42-no_bias",
    "43-weak_tunneling",
    "44-strong_tunneling",
    "45-fast_bath",
    "46-slow_bath",
    "47-lowT",
    "48-highT",
    "49-weak_coupling",
    "4X-strong_coupling",
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS)

# %%
