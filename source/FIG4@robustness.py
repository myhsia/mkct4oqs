# %%
from matplotlib.backends.backend_pdf import PdfPages
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from pltools import GridPlt, parse_xlims
from corrmat import observables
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

# Groups drawn per prefix.  MKCT and HEOM are rebuilt from their ``corrmat_*``
# archives; FSSH and MASH keep per-quantity group archives, selected by display
# name -> npz file suffix.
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
    The MKCT group reads ``corrmat_mkct.npz`` and the HEOM reference
    ``corrmat_heom.npz`` (one physical reference, drawn for every case), both
    contracted to the five observables with ``corrmat.observables``; the FSSH
    and MASH data keep one archive per quantity (``<quantity>_<group>.npz``).
    """
    out = {n: {} for n in names}
    if group == "mkct":
        path = d + "corrmat_mkct.npz"
        if os.path.exists(path):
            series, _ = load_group(path)
            for n, (t, C) in series.items():
                obs = observables(C)
                out[n]["xorr"] = (t, obs["xorr"], YLIMS["xorr"])
                out[n]["cohe+"] = (t, obs["cohe+"], YLIMS["cohe+"])
                out[n]["cohe-"] = (t, obs["cohe-"], YLIMS["cohe-"])
                out[n]["corr"] = (t, obs["corr"], YLIMS["corr"])
                out[n]["pop"] = (t, obs["pop"].real)
        # The HEOM reference stays one archive of the shared reference.
        names, group = ["heom"], "heom"

    for n in names:
        if n == "heom":
            path = d + "corrmat_heom.npz"
            if not os.path.exists(path):
                continue
            th, Ch = load_group(path)[0]["qhm"]
            obs = observables(Ch)
            out[n]["xorr"] = (th, obs["xorr"], YLIMS["xorr"])
            out[n]["cohe+"] = (th, obs["cohe+"], YLIMS["cohe+"])
            out[n]["cohe-"] = (th, obs["cohe-"], YLIMS["cohe-"])
            out[n]["corr"] = (th, obs["corr"], YLIMS["corr"])
            out[n]["pop"] = (th, obs["pop"].real)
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
