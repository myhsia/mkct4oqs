# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from pltools import GridPlt, parse_xlims
from fsutils import load_config, ensure_dir, load_npz


# Styling keyed by the four cases + HEOM (shared by all groups)
VARIANTS = {
    "qhm":  ("C3", "-", 1.5, 1.0),
    "qah":  ("C0", ":", 1.5, 1.0),
    "chm":  ("C4", "-", 1.8, 0.5),
    "cah":  ("C2", ":", 1.8, 0.5),
    "heom": ("k",  "-", 1.2, 1.0),
}

# Group name -> {display name: npz file suffix}
GROUPS = {
    "mkct": {"qhm": "qhm",      "qah": "qah",
             "chm": "chm",      "cah": "cah",      "heom": "heom"},
    "fssh": {"qhm": "fssh_qhm", "qah": "fssh_qah",
             "chm": "fssh_chm", "cah": "fssh_cah", "heom": "heom"},
}


def main(prefix: str, group: str = "mkct"):
    names = list(VARIANTS)
    suffix = GROUPS[group]
    # 2. Loading parameters and data
    params    = load_config(prefix)
    xlims     = parse_xlims(params["xlims"], reorder = True)
    results = {}
    for n in names:
        d = "./output/data/" + prefix + "/"
        t, pop    = load_npz(d + "pop_"   + suffix[n] + ".npz")
        _, cohe_p = load_npz(d + "cohe_"  + suffix[n] + ".npz")
        _, cohe_m = load_npz(d + "cohem_" + suffix[n] + ".npz")
        _, C_mu   = load_npz(d + "corr_"  + suffix[n] + ".npz")
        _, C_x    = load_npz(d + "xorr_"  + suffix[n] + ".npz")
        cohe = {"+": cohe_p, "-": cohe_m}
        results[n] = (t, pop, cohe, C_mu, C_x)
    # Plotting
    ensure_dir("./output/figures")
    two_windows = len(xlims) == 4
    mkct = [n for n in names if n != "heom"]
    # Population lines (P0 labelled, P1 unlabelled), shared by the standalone
    # population page and the combined page.
    pop_lines = []
    for n in names:
        t, P, _, _, _ = results[n]
        if n == "heom":
            color, ls, lw, alpha = VARIANTS[n]
            pop_lines.append((t, P[:, 0], color, ls, lw, alpha,
                              r"\ttfamily " + n.upper()))
            pop_lines.append((t, P[:, 1], color, ls, lw, alpha / 2, ""))
            continue
        p, q = mkct[mkct.index(n) % 2], mkct[2 + mkct.index(n) % 2]
        color, ls = VARIANTS[n][0], VARIANTS[n][1]
        pop_lines.append((t, P[:, 0], color, ls,
                          VARIANTS[p][2], VARIANTS[p][3],
                          r"\ttfamily " + n.upper()))
        pop_lines.append((t, P[:, 1], color, ls,
                          VARIANTS[q][2], VARIANTS[q][3], ""))
    with PdfPages("./output/figures/" + group + "@" + prefix + ".pdf") as pdf:
        # Figure 1. Populations (standalone page only for the two-window case)
        if two_windows:
            windows, wticks = GridPlt._cut_windows(xlims)
            fig, axs = plt.subplots(
                1, 2, sharey = True, figsize = (GridPlt.W, GridPlt.H_BODY),
                gridspec_kw = {'left': 0.08, 'right': 0.92, 'top': 0.96,
                               'bottom': 0.12, 'wspace': 0.05,
                               'width_ratios': [3, 2]})
            for col in range(2):
                GridPlt._plot_lines(axs[col], pop_lines, take_real = True)
                axs[col].set_xticks(wticks)
                axs[col].set_xlim(windows[col])
            axs[0].set_ylim(-.05, 1.05)
            axs[0].set_yticks(np.arange(0.0, 1.5, .5))
            axs[1].tick_params(left = False)
            fig.supxlabel("Time", y = 0)
            # Split population label, pinned by baseline on the right
            lo, hi = axs[1].get_ylim()
            yf = lambda v: (v - lo) / (hi - lo)
            t1 = axs[1].text(0.0, yf(0.75), r"$\expval*{\kbproj1(t)}$",
                             transform = axs[1].transAxes, rotation = 270,
                             va = "baseline", ha = "center")
            t0 = axs[1].text(0.0, yf(0.25), r"$\expval*{\kbproj0(t)}$",
                             transform = axs[1].transAxes, rotation = 270,
                             va = "baseline", ha = "center")
            GridPlt._pin_text(axs[1], t1, "right")
            GridPlt._pin_text(axs[1], t0, "right")
            # Legend bar (page 1) copied from this population figure, then the
            # legend-free population body (page 2).
            handles, labels = axs[0].get_legend_handles_labels()
            x0, x1 = GridPlt._legend_xy(list(axs))
            GridPlt._legend_bar(handles, labels, x0, x1, pdf)
            pdf.savefig(fig)
            plt.close(fig)

        # Figure 2 & 3. Population + Autocorrelation & Crossing Correlation
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$",
                         r"$\expval*{\sigma_x(t) \sigma_y(0)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            pop_lines = None if two_windows else pop_lines,
            plot_data = [
                [(results[n][0], results[n][3], *VARIANTS[n],
                  [-1, 1, 2], r"\ttfamily " + n.upper()) for n in VARIANTS],
                [(results[n][0], results[n][4], *VARIANTS[n],
                  [-1, 1, 2], r"\ttfamily " + n.upper()) for n in VARIANTS]],
            pdf = pdf, close_fig = True
        )

        # Figure 4 & 5. Coherence ±
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{\sigma_+(t)}$", \
                         r"$\expval*{\sigma_-(t)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            plot_data = [
                [(results[n][0], results[n][2]["+"], *VARIANTS[n],
                  [-.5, .5, 2], r"\ttfamily " + n.upper()) for n in VARIANTS],
                [(results[n][0], results[n][2]["-"], *VARIANTS[n],
                  [-.5, .5, 2], r"\ttfamily " + n.upper()) for n in VARIANTS]],
            pdf = pdf, close_fig = True
        )

        # Figure 6. Bath kernels vs n (mkct group only)
        kfile = "./output/data/" + prefix + "/bathker.npz"
        if group == "mkct" and os.path.exists(kfile):
            K = np.load(kfile)
            kn = K["n"]
            fig = plt.figure(figsize = (GridPlt.W, GridPlt.H_LEGEND))
            ax = fig.add_subplot(111)
            fig.subplots_adjust(left = 0.08, right = 0.92)
            ax.semilogy(kn, K["theta"],    color = "k",  ls = "-",  lw = 1.5,
                        marker = "o", ms = 3.5, label = r"$\theta_n(0,0)$")
            ax.semilogy(kn, K["eta_q"],    color = "C3", ls = "-",  lw = 1.5,
                        marker = "s", ms = 3.5,
                        label = r"$\eta_n^{\text{(q)}}(0,0)$")
            ax.semilogy(kn, K["eta_q_01"], color = "C0", ls = ":",  lw = 1.5,
                        marker = "^", ms = 3.5,
                        label = r"$\eta_n^{\text{(q)}}(0,1)$")
            ax.semilogy(kn, K["eta_c"],    color = "C4", ls = "--", lw = 1.5,
                        marker = "D", ms = 3.5,
                        label = r"$\eta_n^{\text{(c)}}(0,0)$")
            # Divergence of eta_n^q(0,1) at n = 0: infinite slope at n = 1
            y1   = K["eta_q_01"][1]
            ytop = ax.get_ylim()[1]
            ax.annotate("", xy = (1, ytop), xytext = (1, y1),
                        arrowprops = dict(arrowstyle = "->", color = "C0",
                                          ls = ":", lw = 1.5))
            ax.set_xlabel(r"$n$")
            ax.set_xticks(np.arange(0, int(kn[-1]) + 1, 3))
            ax.set_xlim(0, kn[-1])
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{np.log10(v):.0f}"))
            ax.set_ylabel(r"Bath kernel ($\lg$)",
                          rotation = 270, labelpad = 15)
            ax.yaxis.set_label_position("right")
            plt.legend(mode = "expand",     bbox_to_anchor = (0, 1.02, 1, 0.2),
                       loc  = "lower left", borderaxespad  = 0,
                       ncol = 4)
            GridPlt._pin_ylabel(ax, "right")
            pdf.savefig(fig)
            plt.close(fig)


# Define the running demo list
RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-strong_tunneling",
    "E-fast_bath",
    "F-slow_bath",
    "G-lowT",
    "H-highT",
    "I-weak_coupling",
    "J-strong_coupling",
    "K-linear_quad",
]
if __name__ == "__main__":
    for group in GROUPS:
        for prefix in RUNLIST:
            main(prefix = prefix, group = group)

# %%
