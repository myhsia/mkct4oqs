# %%
"""Accuracy of each method against HEOM for every demo scenario (A to K).

Produces ``output/figures/shgap.pdf``: two panels (population and
autocorrelation) with one bar group per scenario, one bar per method (MKCT,
MASH, FSSH).  The bar is the mean over the four cases of
``max_t |y - y_HEOM|`` on the scenario's calculation window, and the whisker
spans the four cases, so the case-to-case spread is visible.

The scenarios are the ``RUNLIST`` demos; the x tick is the scenario letter and
the parameter regime is described in the manuscript caption.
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
METHODS = (("mkct", "MKCT", "C0"), ("mash", "MASH", "C3"), ("fssh", "FSSH", "C4"))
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
QUANTITIES = [("pop", 0, "Population"),
              ("corr", None, "Autocorrelation")]


def _series(prefix: str, method: str, quantity: str, case: str):
    """``(t, y)`` for one quantity of one (method, case)."""
    d = "./output/data/" + prefix + "/"
    if method == "mkct":
        data, _ = load_group(d + quantity + "_mkct.npz")
        t, y = data[case]
        return t, y
    return load_npz(d + quantity + "_" + method + "_" + case + ".npz")


def _max_error(prefix: str, method: str, quantity: str, component, case: str) -> float:
    tf = parse_xlims(load_config(prefix)["xlims"], reorder = True)[0][1]
    th, yh = load_npz("./output/data/" + prefix + "/" + quantity + "_heom.npz")
    if component is not None:
        yh = yh[:, component]
    m = th <= tf
    t = th[m]
    ts, ys = _series(prefix, method, quantity, case)
    ys = ys[:, component] if component is not None else ys
    if np.iscomplexobj(ys) or np.iscomplexobj(yh):
        yi = np.interp(t, ts, ys.real) + 1j * np.interp(t, ts, ys.imag)
        yr = yh[m]
    else:
        yi = np.interp(t, ts, ys.real)
        yr = yh[m].real
    return float(np.max(np.abs(yi - yr)))


def main():
    ensure_dir("./output/figures")
    letters = [p.split("-")[0] for p in RUNLIST]
    with PdfPages("./output/figures/shgap.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize = (7.2, 3.0))
        for ax, (quantity, component, title) in zip(axes, QUANTITIES):
            width = 0.8 / len(METHODS)
            for j, (method, label, color) in enumerate(METHODS):
                vals, los, his = [], [], []
                for prefix in RUNLIST:
                    e = [_max_error(prefix, method, quantity, component, c)
                         for c in CASES]
                    vals.append(np.mean(e))
                    los.append(np.min(e))
                    his.append(np.max(e))
                x = np.arange(len(RUNLIST)) + (j - (len(METHODS) - 1) / 2) * width
                ax.bar(x, vals, width, color = color, label = label,
                       yerr = [np.array(vals) - np.array(los),
                               np.array(his) - np.array(vals)],
                       capsize = 1.5, error_kw = dict(lw = 0.6))
            ax.set_xticks(np.arange(len(RUNLIST)))
            ax.set_xticklabels(letters)
            ax.set_xlabel("scenario")
            ax.set_ylabel(r"$\max_t |y - y_\text{HEOM}|$")
            ax.set_title(title)
            ax.grid(axis = "y", lw = 0.4, alpha = 0.4)
        axes[0].legend(frameon = False, fontsize = 8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()

# %%
