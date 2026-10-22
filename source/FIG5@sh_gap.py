# %%
"""Mean relative error of each method against HEOM for every demo (A to K).

One bar per scenario and method, using the metric of the Padé-order scan: the
relative ``L2`` error of each of the five observables over the calculation
window, averaged over the observables (``shmre.mre``), in percent.

The scenarios are the ``RUNLIST`` demos; the x tick is the scenario letter and
the parameter regime is described in the manuscript caption.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import ensure_dir
from shmre import mre

CASES = ("qhm", "qah", "chm", "cah")
METHODS = (("mkct", "MKCT", "C0"), ("mash", "MASH", "C3"), ("fssh", "FSSH", "C4"))
RUNLIST = [
    "A-base_line", "B-slow_system", "C-no_bias", "D-strong_tunneling",
    "E-fast_bath", "F-slow_bath", "G-lowT", "H-highT", "I-weak_coupling",
    "J-strong_coupling", "K-linear_quad",
]


def main():
    letters = [p.split("-")[0] for p in RUNLIST]
    ensure_dir("./output/figures")
    with PdfPages("./output/figures/shgap.pdf") as pdf:
        fig, ax = plt.subplots(figsize = (7.2, 2.8))
        width = 0.8 / len(METHODS)
        for j, (method, label, color) in enumerate(METHODS):
            vals = []
            for prefix in RUNLIST:
                e = [100.0 * mre(prefix, method, c) for c in CASES]
                vals.append(np.mean(e))
            x = np.arange(len(RUNLIST)) + (j - (len(METHODS) - 1) / 2) * width
            ax.bar(x, vals, width, color = color, label = label)
        ax.set_xticks(np.arange(len(RUNLIST)))
        ax.set_xticklabels(letters)
        ax.set_xlabel("scenario")
        ax.set_ylabel("mean relative error (\\%)")
        ax.set_title("Accuracy against HEOM (five observables)")
        ax.grid(axis = "y", lw = 0.4, alpha = 0.4)
        ax.legend(frameon = False, fontsize = 8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()

# %%
