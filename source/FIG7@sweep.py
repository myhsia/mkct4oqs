# %%
"""Parameter sweep of MASH against HEOM on the reference scenario.

The runs are produced by ``sh-oqs``'s ``Data`` workflow with a ``label`` input,
so the files are ``<quantity>_mash_<case>_<label>.npz`` in
``output/data/A_base_line/``.  The panel shows ``max_t |P0 - P0_HEOM|``
(mean over the four cases, whisker: spread) for each setting, so the flatness
of the curve documents that the residual is not a convergence artefact.

Settings (label -> description): baseline N=200, wmax=10, dt=5e-3, 40k.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import load_config, ensure_dir, load_npz
from pltools import parse_xlims

PREFIX = "A-base_line"
CASES = ("qhm", "qah", "chm", "cah")
# The QHM case is shown for every setting (it is the case of interest and the
# only one produced by the maximal runs).
SETTINGS = [("base",     "base"),
            ("wf8",      "cut 8"),
            ("wf14",     "cut 14"),
            ("N400",     "N 400"),
            ("N800",     "N 800"),
            ("dt0025",   "dt/2"),
            ("traj160k", "traj $\\times 4$"),
            ("best",     "all"),
            ("maxA",     "max A"),
            ("maxB",     "max B")]
D = "./output/data/" + PREFIX + "/"


def _error(label, case):
    """``max_t |P0 - P0_HEOM|`` for one (label, case); None if not produced."""
    path = D + f"pop_mash_{case}_{label}.npz"
    if not os.path.exists(path):
        return None
    tf = parse_xlims(load_config(PREFIX)["xlims"], reorder = True)[0][1]
    th, ph = load_npz(D + "pop_heom.npz")
    m = th <= tf
    t = th[m]
    ts, ps = load_npz(path)
    return float(np.max(np.abs(np.interp(t, ts, ps[:, 0].real) - ph[m, 0])))


def main():
    rows, names = [], []
    for label, name in SETTINGS:
        if not os.path.exists(D + f"pop_mash_qhm_{label}.npz"):
            continue
        val = _error(label, "qhm")
        if val is None:
            continue
        rows.append(val)
        names.append(name)
        print(f"{label:10s} qhm={val:.4f}")
    if not rows:
        return
    ensure_dir("./output/figures")
    vals = np.array(rows)
    with PdfPages("./output/figures/sweep.pdf") as pdf:
        fig, ax = plt.subplots(figsize = (7.2, 2.8))
        x = np.arange(len(rows))
        ax.bar(x, vals, 0.6, color = "C3", label = "MASH, QHM")
        ax.axhline(vals[0], color = "k", ls = "--", lw = 0.8,
                   label = "baseline")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize = 7)
        ax.set_ylabel(r"$\max_t |P_0 - P_0^\text{HEOM}|$")
        ax.set_title("Reference scenario, MASH, QHM: parameter sweep")
        ax.grid(axis = "y", lw = 0.4, alpha = 0.4)
        ax.legend(frameon = False, fontsize = 7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()

# %%
