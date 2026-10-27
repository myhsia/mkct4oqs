# %%
"""Mean relative error of each method against the reference for every demo (A to K).

The reference is the standard HEOM for linear coupling and the extended DEOM
(dissipaton) hierarchy for the quadratic scenario.

Reads ``../sh4oqs/source/output/sh_error.json``, produced by the runner
``sh4oqs/source/sh_error.py``, which applies the shared metric of
``library/mre.py``: over each config's window ``[0, tf]``, the relative ``L2``
error of the 32 real series of the basis correlation matrix (real and imaginary
parts of its 16 elements, each weighted equally) against the reference,
averaged over the 32 (percent).
"""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import ensure_dir

JSON = "../../sh4oqs/source/output/sh_error.json"
METHODS = (("mkct", "MKCT", "C0"), ("mash", "MASH", "C3"), ("fssh", "FSSH", "C4"),
           ("ehrenfest", "Ehrenfest", "C2"), ("lsc", "spin-LSC", "C5"))
RUNLIST = ["A-base_line", "B-slow_system", "C-no_bias", "D-strong_tunneling",
           "E-fast_bath", "F-slow_bath", "G-lowT", "H-highT",
           "I-weak_coupling", "J-strong_coupling", "K-linear_quad"]


def main():
    with open(JSON) as f:
        raw = json.load(f)
    letters = [p.split("-")[0] for p in RUNLIST]
    ensure_dir("./output/figures")
    with PdfPages("./output/figures/shgap.pdf") as pdf:
        fig, ax = plt.subplots(figsize = (7.2, 2.8))
        width = 0.8 / len(METHODS)
        for j, (method, label, color) in enumerate(METHODS):
            vals = []
            for prefix in RUNLIST:
                v = raw.get(prefix, {}).get(method)
                vals.append(v["E"] if v else np.nan)
            x = np.arange(len(RUNLIST)) + (j - (len(METHODS) - 1) / 2) * width
            ax.bar(x, vals, width, color = color, label = label)
        ax.set_xticks(np.arange(len(RUNLIST)))
        ax.set_xticklabels(letters)
        ax.set_xlabel("scenario")
        ax.set_ylabel("mean relative error (\\%)")
        ax.set_yscale("log")
        ax.set_title("Accuracy against the reference (six curves, `[0, tf]`)")
        ax.grid(axis = "y", lw = 0.4, alpha = 0.4, which = "both")
        ax.legend(frameon = False, fontsize = 7, ncol = 3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()

# %%
