# %%
"""Temperature scan around the reference scenario.

Produces ``output/figures/tscan.pdf`` with three panels against ``beta``
(logarithmic x):

  population       mean over the four cases of ``max_t |P0 - P0_HEOM|``;
  autocorrelation  the same for ``C_mu``;
  equilibrium      ``P0`` at the end of the window, methods against HEOM.

One line per method, so the growth of the classical-nuclei error as the
temperature falls is directly visible.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import load_config, ensure_dir, load_npz, load_group
from pltools import parse_xlims

CASES = ("qhm", "qah", "chm", "cah")
METHODS = (("mkct", "MKCT", "C0", "-"), ("mash", "MASH", "C3", "--"),
           ("fssh", "FSSH", "C4", ":"))
# Increasing beta = lower temperature.
SCAN = [("T0-beta015", 0.15), ("T1-beta03", 0.30), ("A-base_line", 0.60),
        ("T2-beta12", 1.20), ("T3-beta24", 2.40)]


def _series(prefix, method, quantity, case):
    """``(t, y)`` of one quantity for one (method, case)."""
    d = "./output/data/" + prefix + "/"
    if method == "mkct":
        data, _ = load_group(d + quantity + "_mkct.npz")
        return data[case]
    return load_npz(d + quantity + "_" + method + "_" + case + ".npz")


def _heom(prefix, quantity):
    """``(t, y)`` of a HEOM quantity, already cut to the calculation window."""
    tf = parse_xlims(load_config(prefix)["xlims"], reorder = True)[0][1]
    t, y = load_npz("./output/data/" + prefix + "/" + quantity + "_heom.npz")
    m = t <= tf
    return t[m], y[m]


def _max_error(prefix, method, quantity, component, case):
    t, yh = _heom(prefix, quantity)
    if component is not None:
        yh = yh[:, component]
    ts, ys = _series(prefix, method, quantity, case)
    if component is not None:
        ys = ys[:, component]
    yi = np.interp(t, ts, ys.real) + 1j * np.interp(t, ts, ys.imag)
    return float(np.max(np.abs(yi - yh)))


def main():
    ensure_dir("./output/figures")
    betas = np.array([b for _, b in SCAN])
    with PdfPages("./output/figures/tscan.pdf") as pdf:
        fig, axes = plt.subplots(1, 3, figsize = (7.2, 2.6))
        for method, label, color, ls in METHODS:
            e_pop = [np.mean([_max_error(p, method, "pop", 0, c) for c in CASES])
                     for p, _ in SCAN]
            e_cor = [np.mean([_max_error(p, method, "corr", None, c) for c in CASES])
                     for p, _ in SCAN]
            eq = []
            for p, _ in SCAN:
                t, _ = _heom(p, "pop")
                ts, ps = _series(p, method, "pop", "qhm")
                eq.append(float(np.interp(t[-1], ts, ps[:, 0].real)))
            axes[0].semilogx(betas, e_pop, marker = "o", ms = 3, color = color,
                             ls = ls, label = label)
            axes[1].semilogx(betas, e_cor, marker = "o", ms = 3, color = color,
                             ls = ls, label = label)
            axes[2].semilogx(betas, eq, marker = "o", ms = 3, color = color,
                             ls = ls, label = label)
        eq_heom = [float(_heom(p, "pop")[1][-1, 0]) for p, _ in SCAN]
        axes[2].semilogx(betas, eq_heom, marker = "s", ms = 3, color = "k",
                         label = "HEOM")
        axes[0].set_ylabel(r"$\max_t |P_0 - P_0^\text{HEOM}|$")
        axes[1].set_ylabel(r"$\max_t |C_\mu - C_\mu^\text{HEOM}|$")
        axes[2].set_ylabel(r"$P_0(t_\text{end})$")
        for ax, title in zip(axes, ("Population", "Autocorrelation", "Equilibrium")):
            ax.set_title(title)
            ax.set_xlabel(r"$\beta$")
            ax.set_xticks(betas)
            ax.set_xticklabels([f"{b:g}" for b in betas])
            ax.minorticks_off()
            ax.grid(lw = 0.4, alpha = 0.4)
        axes[0].legend(frameon = False, fontsize = 7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()

# %%
