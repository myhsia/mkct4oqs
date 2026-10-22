# %%
"""MASH parameter sweep of the reference scenario (mean relative error).

Reads ``../../sh4oqs/source/output/sh_error.json`` (runner ``sh_error.py``,
metric from ``library/mre.py``): ``mash[<label>]`` entries give the mean
relative error over ``[0, tf]`` of the six curves.  The first eight settings
are the mean over the four cases.  The two maximal runs (``maxA``/``maxB``,
QHM only) are tabulated in ``sh_error.md`` instead, since they are not
comparable with a four-case mean.
"""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import ensure_dir

JSON = "../../sh4oqs/source/output/sh_error.json"
PREFIX = "A-base_line"
SETTINGS = [("base", "base"), ("wf8", "cut 8"), ("wf14", "cut 14"),
            ("N400", "N 400"), ("N800", "N 800"), ("dt0025", "dt/2"),
            ("traj160k", "traj $\\times 4$"), ("best", "all"),
            ("maxA", "max A"), ("maxB", "max B"),
            ("maxC", "max C"), ("maxD", "max D"), ("maxE", "max E"),
            ("maxF", "max F"), ("maxG", "max G")]


def main():
    with open(JSON) as f:
        raw = json.load(f)[PREFIX]
    x, vals, names = [], [], []
    for label, name in SETTINGS:
        key = f"mash[{label}]"
        if key not in raw:
            continue
        x.append(len(x))
        row = raw[key]
        vals.append(row.get("cases", {}).get("qhm", row["E"]))
        names.append(name)
    if not vals:
        return
    ensure_dir("./output/figures")
    with PdfPages("./output/figures/sweep.pdf") as pdf:
        fig, ax = plt.subplots(figsize = (7.2, 2.8))
        vals = np.array(vals)
        ax.bar(x, vals, 0.6, color = "C3", label = "MASH")
        ax.axhline(vals[0], color = "k", ls = "--", lw = 0.8, label = "baseline")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize = 7)
        ax.set_ylabel("mean relative error (\\%)")
        ax.set_ylim(0, vals.max() * 1.25)
        ax.set_title("Reference scenario, MASH: parameter sweep (QHM)")
        ax.grid(axis = "y", lw = 0.4, alpha = 0.4)
        ax.legend(frameon = False, fontsize = 7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        print(" ".join(f"{n}:{v:.1f}" for n, v in zip(names, vals)))


if __name__ == "__main__":
    main()

# %%
