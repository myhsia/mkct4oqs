# %%
from matplotlib.backends.backend_pdf import PdfPages
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from pltools import GridPlt, parse_xlims
from fsutils import load_config, ensure_dir, load_npz, load_group


# Styling keyed by the four cases + the reference (shared by all groups).  The
# reference is the standard HEOM for linear coupling and the extended DEOM for
# polynomial coupling, so its label depends on the config (see ``labels``).
VARIANTS = {
    "qhm":  ("C3", "-", 1.5, 1.0),
    "qah":  ("C0", ":", 1.5, 1.0),
    "chm":  ("C4", "-", 1.8, 0.5),
    "cah":  ("C2", ":", 1.8, 0.5),
    "heom": ("k",  "-", 1.2, 1.0),
}

# Groups drawn per prefix.  MKCT reads the grouped ``<quantity>_mkct.npz``
# archives (one array per case); FSSH, MASH and HEOM keep per-case files,
# selected by display name -> npz file suffix.
GROUPS = ["mkct", "fssh", "mash"]
SUFFIX = {
    "fssh": {"qhm": "fssh_qhm", "qah": "fssh_qah",
             "chm": "fssh_chm", "cah": "fssh_cah", "heom": "heom"},
    "mash": {"qhm": "mash_qhm", "qah": "mash_qah",
             "chm": "mash_chm", "cah": "mash_cah", "heom": "heom"},
    "heom": {"heom": "heom"},
}

# Fixed y-limits for the observables (the same for the matrix and scalar rows).
YLIMS = {"corr": [-1, 1, 2], "xorr": [-1, 1, 2],
         "cohe+": [-.5, .5, 2], "cohe-": [-.5, .5, 2]}


def _load(d: str, group: str, names: list) -> dict:
    """Load the observables that exist for one group, per case.

    Returns ``{name: {quantity: (t, y, ylim)}}`` (``pop`` as ``(t, y)``).
    The MKCT group reads the four ``<quantity>_mkct.npz`` archives (one
    ``(t, y)`` pair per case, each with its own ``t``); the HEOM reference
    (drawn with both groups) and the FSSH data keep one file per case
    (``<quantity>_heom.npz`` and ``<quantity>_fssh_<case>.npz``).
    """
    out = {n: {} for n in names}
    if group == "mkct":
        series = {}
        for q in ("pop", "cohe", "corr", "xorr"):
            path = d + q + "_mkct.npz"
            if not os.path.exists(path):
                continue
            data, _ = load_group(path)
            for n, pair in data.items():
                series.setdefault(n, {})[q] = pair
        for n in names:
            rec = series.get(n, {})
            if "xorr" in rec:
                out[n]["xorr"] = (*rec["xorr"], YLIMS["xorr"])
            if "cohe" in rec:
                t, cohe = rec["cohe"]
                out[n]["cohe+"] = (t, cohe[0], YLIMS["cohe+"])
                out[n]["cohe-"] = (t, cohe[1], YLIMS["cohe-"])
            if "corr" in rec:
                out[n]["corr"] = (*rec["corr"], YLIMS["corr"])
            if "pop" in rec:
                out[n]["pop"] = rec["pop"]
        # The HEOM reference stays one file per quantity.
        names, group = ["heom"], "heom"

    # Merged archives: one file per quantity and method, one array per case
    # (HEOM keeps its per-quantity file).
    for n in names:
        if n == "heom":
            for stem, key in (("xorr", "xorr"), ("cohe", "cohe+"),
                              ("cohem", "cohe-"), ("corr", "corr"), ("pop", "pop")):
                q = d + stem + "_heom.npz"
                if not os.path.exists(q):
                    continue
                t, y = load_npz(q)
                out[n][key] = (t, y) if key == "pop" else (t, y, YLIMS[key])
            continue
        for q, key in (("xorr", "xorr"), ("corr", "corr")):
            path = d + q + "_" + group + ".npz"
            if not os.path.exists(path):
                continue
            series, _ = load_group(path)
            if n in series:
                t, y = series[n]
                out[n][key] = (t, y, YLIMS[key])
        path = d + "cohe_" + group + ".npz"
        if os.path.exists(path):
            series, _ = load_group(path)
            if n in series:
                t, y = series[n]
                out[n]["cohe+"] = (t, y[0], YLIMS["cohe+"])
                out[n]["cohe-"] = (t, y[1], YLIMS["cohe-"])
        path = d + "pop_" + group + ".npz"
        if os.path.exists(path):
            series, _ = load_group(path)
            if n in series:
                out[n]["pop"] = series[n]
    return out


def main(prefix: str, group: str = "mkct"):
    names  = list(VARIANTS)
    cases  = [n for n in names if n != "heom"]
    obs    = _load("./output/data/" + prefix + "/", group, names)

    # A quantity is drawn when every case has it (HEOM is optional, added when
    # present); each row is built only from the cases that carry the data.
    def have(key):
        return all(key in obs[n] for n in cases)
    if not any(have(q) for q in ("corr", "xorr", "cohe+", "cohe-")):
        return

    params = load_config(prefix)
    xlims  = parse_xlims(params["xlims"], reorder = True)
    # A two-window config (K) keeps the cut only for the population page; its
    # correlation/coherence pages use the standard single-window 4-grid over
    # [0, 24] with ticks every 6 (xlims[0][1]/xlims[1]*2 in config order).
    two_windows = len(xlims) == 4
    std_xlims   = [[0, 24], 4] if two_windows else xlims

    # Linear coupling is compared against the standard HEOM; the quadratic case
    # against the extended DEOM (dissipaton) hierarchy.
    ref_label = r"\ttfamily extDEOM" if params["quadratic"] else r"\ttfamily HEOM"
    labels = {n: (ref_label if n == "heom" else r"\ttfamily " + n.upper())
              for n in names}

    def row(key):
        out = []
        for n in names:
            if key not in obs[n]:
                continue
            t, y, ylim = obs[n][key]
            spec = (t, y, *VARIANTS[n])
            spec += (ylim,) if ylim is not None else ()
            out.append(spec + (labels[n],))
        return out

    # Population lines (P0 labelled, P1 unlabelled)
    pop_lines = None
    if have("pop"):
        pop_lines = []
        for n in names:
            if "pop" not in obs[n]:
                continue
            t, P = obs[n]["pop"]
            if n == "heom":
                color, ls, lw, alpha = VARIANTS[n]
                pop_lines.append((t, P[:, 0], color, ls, lw, alpha,
                                  labels[n]))
                pop_lines.append((t, P[:, 1], color, ls, lw, alpha / 2, ""))
                continue
            p, q = cases[cases.index(n) % 2], cases[2 + cases.index(n) % 2]
            color, ls = VARIANTS[n][0], VARIANTS[n][1]
            pop_lines.append((t, P[:, 0], color, ls,
                              VARIANTS[p][2], VARIANTS[p][3],
                              labels[n]))
            pop_lines.append((t, P[:, 1], color, ls,
                              VARIANTS[q][2], VARIANTS[q][3], ""))

    rows = [row(q) for q in ("corr", "xorr") if have(q)]
    biy  = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$",
            r"$\expval*{\sigma_x(t) \sigma_y(0)}$"][:len(rows)]

    ensure_dir("./output/figures")
    with PdfPages("./output/figures/" + group + "@" + prefix + ".pdf") as pdf:
        # Figures 1-3. Population (two-window cut) + autocorrelation &
        # cross-correlation (standard single-window 4-grid).
        if two_windows and pop_lines is not None:
            GridPlt.reim4gridplt(
                biylabel  = biy,
                supxlabel = "Time",
                xlims     = xlims,
                pop_lines = pop_lines,
                plot_data = [],
                pdf = pdf, close_fig = True
            )
        if rows:
            GridPlt.reim4gridplt(
                biylabel  = biy,
                supxlabel = "Time",
                xlims     = std_xlims,
                pop_lines = None if two_windows else pop_lines,
                plot_data = rows,
                pdf = pdf, close_fig = True
            )
        # Figure 4 & 5. Coherence ±
        if have("cohe+") and have("cohe-"):
            GridPlt.reim4gridplt(
                biylabel  = [r"$\expval*{\sigma_+(t)}$",
                             r"$\expval*{\sigma_-(t)}$"],
                supxlabel = "Time",
                xlims     = std_xlims,
                plot_data = [row("cohe+"), row("cohe-")],
                pdf = pdf, close_fig = True
            )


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
    # The reference scenario (A-base_line) is consolidated into the single
    # compare@ PDF produced by FIG3@reference.py, so it is skipped here.
    for group in GROUPS:
        for prefix in [p for p in RUNLIST if p != "A-base_line"]:
            main(prefix = prefix, group = group)
    # MASH is drawn as its own PDF for the reference scenario for now (HEOM
    # overlaid), instead of entering the consolidated compare@ figure.
    main(prefix = "A-base_line", group = "mash")

# %%
