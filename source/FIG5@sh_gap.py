# %%
"""Accuracy of each method against HEOM, as a function of the scenario.

Produces ``output/figures/shgap.pdf``: two panels (population and
autocorrelation) with one bar group per scenario (the reference scenario and
the low-/high-temperature ones), one bar per method (MKCT, MASH, FSSH).  The
bar is the mean over the four cases of ``max_t |y - y_HEOM|`` on the
scenario's calculation window and the whisker spans the four cases, so the
trend with temperature is visible without hiding the case-to-case spread.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import load_config, ensure_dir, load_npz, load_group
from pltools import parse_xlims, GridPlt

CASES = ("qhm", "qah", "chm", "cah")
METHODS = (("mkct", "MKCT", "C0"), ("mash", "MASH", "C3"), ("fssh", "FSSH", "C4"))
# scenario label -> (prefix, beta)
SCENARIOS = [("reference", "A-base_line", 0.6),
             ("high $T$",  "H-highT",    0.15),
             ("low $T$",   "G-lowT",     1.2)]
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


def _heom(prefix: str, quantity: str):
    return load_npz("./output/data/" + prefix + "/" + quantity + "_heom.npz")


def _max_error(prefix: str, method: str, quantity: str, component, case: str) -> float:
    tf = parse_xlims(load_config(prefix)["xlims"], reorder = True)[0][1]
    th, yh = _heom(prefix, quantity)
    if component is not None:
        yh = yh[:, component]
    m = th <= tf
    t = th[m]
    ts, ys = _series(prefix, method, quantity, case)
    ys = ys[:, component] if component is not None else ys
    if np.iscomplexobj(ys) or np.iscomplexobj(yh):
        yi = (np.interp(t, ts, ys.real) + 1j * np.interp(t, ts, ys.imag))
        yhr = yh[m]
    else:
        yi = np.interp(t, ts, ys.real)
        yhr = yh[m].real
    return float(np.max(np.abs(yi - yhr)))


def main():
    ensure_dir("./output/figures")
    with PdfPages("./output/figures/shgap.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize = (7.2, 3.0))
        for ax, (quantity, component, title) in zip(axes, QUANTITIES):
            width = 0.8 / len(METHODS)
            for j, (method, label, color) in enumerate(METHODS):
                vals, los, his = [], [], []
                for _, prefix, _beta in SCENARIOS:
                    e = [_max_error(prefix, method, quantity, component, c)
                         for c in CASES]
                    vals.append(np.mean(e)); los.append(np.min(e)); his.append(np.max(e))
                x = np.arange(len(SCENARIOS)) + (j - (len(METHODS) - 1) / 2) * width
                ax.bar(x, vals, width, color = color, label = label,
                       yerr = [np.array(vals) - np.array(los),
                               np.array(his) - np.array(vals)],
                       capsize = 2, error_kw = dict(lw = 0.8))
            ax.set_xticks(np.arange(len(SCENARIOS)))
            ax.set_xticklabels([f"{n}\n$\\beta={b:g}$" for n, _, b in SCENARIOS])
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
