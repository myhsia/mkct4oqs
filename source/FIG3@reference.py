# %%
"""Consolidated reference-scenario comparison figure.

Unlike the per-method PDFs of ``FIG4@robustness.py``, the reference scenario is drawn
as one figure comparing the methods within each bath family:

  page 1  the quantum-bath legend bar  (QHM/QAH for MKCT and FSSH, plus HEOM);
  page 2  the classical-bath legend bar (CHM/CAH for MKCT and FSSH);
  page 3  the quantum-family body  (HEOM plus MKCT and FSSH for QHM/QAH);
  page 4  the classical-family body (MKCT and FSSH for CHM/CAH);
  pages 5-6  the two coherence +/- bodies;
  page 7  the bath kernels.

Colour encodes the case and linestyle the method (MKCT solid, FSSH dashed,
HEOM black solid).  The manuscript interleaves the pages as
legend / quantum body / classical body / legend and includes page 7 in the
appendix.
"""
import os, sys
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from pltools import GridPlt, parse_xlims
from fsutils import load_config, ensure_dir, load_npz, load_group


# Case style (colour, linewidth, alpha) and method style (linestyle).  The
# four case colours mirror ``FIG4@robustness.py``'s VARIANTS; the linestyle is the method.
CASE_STYLE = {
    "qhm":  ("C3", 1.5, 1.0),
    "qah":  ("C0", 1.5, 1.0),
    "chm":  ("C4", 1.8, 0.5),
    "cah":  ("C2", 1.8, 0.5),
    "heom": ("k",  1.2, 1.0),
}
METHOD_LS = {"mkct": "-", "fssh": "--", "heom": "-"}
# Each body overlays one bath family across the available methods; the reference
# exists for the quantum harmonic case only, so it enters the quantum body alone.
# (This figure covers the linear reference scenario, so its reference is the
# standard HEOM; the quadratic K panel legend is built by ``FIG4@robustness.py``.)
COMPARE_GROUPS = [
    ("quantum",   [("heom", "qhm"),
                   ("mkct", "qhm"), ("mkct", "qah"),
                   ("fssh", "qhm"), ("fssh", "qah")]),
    ("classical", [("mkct", "chm"), ("mkct", "cah"),
                   ("fssh", "chm"), ("fssh", "cah")]),
]
# Legend entries per family: (colour, linestyle, label).
LEGEND_QUANTUM = [
    ("C3", "-",  "QHM (MKCT)"),
    ("C0", "-",  "QAH (MKCT)"),
    ("C3", "--", "QHM (FSSH)"),
    ("C0", "--", "QAH (FSSH)"),
    ("k",  "-",  "HEOM"),
]
LEGEND_CLASSICAL = [
    ("C4", "-",  "CHM (MKCT)"),
    ("C2", "-",  "CAH (MKCT)"),
    ("C4", "--", "CHM (FSSH)"),
    ("C2", "--", "CAH (FSSH)"),
]
# Left/right margins of the bodies, matched by the standalone legend bars.
X0, X1 = 0.08, 0.92
RUNLIST = ["A-base_line"]


def _suffix(method: str, case: str) -> str:
    """npz suffix for one ``(method, case)`` pair."""
    if method == "mkct":
        return case
    if method == "fssh":
        return "fssh_" + case
    if method == "heom":
        return "heom"
    raise ValueError(f"unknown method {method!r}")


def _load_case(d: str, method: str, case: str) -> dict:
    """Load the five observables of a per-case pair (FSSH or HEOM).

    Returns ``{quantity: (t, y)}`` with ``pop`` as ``(t, (nt, 2))``.
    """
    if method == "heom":
        t, pop = load_npz(d + "pop_heom.npz")
        _, cohe_p = load_npz(d + "cohe_heom.npz")
        _, cohe_m = load_npz(d + "cohem_heom.npz")
        t_c, C_mu = load_npz(d + "corr_heom.npz")
        t_x, C_x = load_npz(d + "xorr_heom.npz")
    else:
        # Merged archives: one file per quantity and method (keys = cases).
        pop_s, _ = load_group(d + "pop_" + method + ".npz")
        co_s, _ = load_group(d + "cohe_" + method + ".npz")
        c_s, _ = load_group(d + "corr_" + method + ".npz")
        x_s, _ = load_group(d + "xorr_" + method + ".npz")
        t, pop = pop_s[case]
        _, co = co_s[case]
        cohe_p, cohe_m = co[0], co[1]
        t_c, C_mu = c_s[case]
        t_x, C_x = x_s[case]
    return {"pop": (t, pop), "cohe+": (t, cohe_p), "cohe-": (t, cohe_m),
            "corr": (t_c, C_mu), "xorr": (t_x, C_x)}


MKCT_QUANTITIES = ("pop", "cohe", "corr", "xorr")


def _load_mkct(d: str) -> dict:
    """Read the MKCT group archives as ``{case: {quantity: (t, y)}}``.

    Each archive holds one ``(t, y)`` pair per case under the case name
    (``cohe`` as ``(nt,)`` and ``(2, nt)``, ``+`` on the leading row).
    """
    out = {}
    for q in MKCT_QUANTITIES:
        path = d + q + "_mkct.npz"
        if not os.path.exists(path):
            continue
        series, _ = load_group(path)
        for case, pair in series.items():
            out.setdefault(case, {})[q] = pair
    return out


def _has(d: str, method: str, case: str, mkct: dict) -> bool:
    """Whether one ``(method, case)`` pair carries its five observables."""
    if method == "mkct":
        return all(q in mkct.get(case, {}) for q in MKCT_QUANTITIES)
    if method == "heom":
        return all(os.path.exists(d + q + "_heom.npz")
                   for q in ("pop", "cohe", "cohem", "corr", "xorr"))
    return all(os.path.exists(d + q + "_" + method + ".npz")
               for q in ("pop", "cohe", "corr", "xorr"))


def _autocorr(mkct: dict, case: str):
    """``(t, C)`` of a case's MKCT autocorrelation, if present."""
    return mkct.get(case, {}).get("corr")


def main(prefix: str = "A-base_line"):
    """Write ``compare@<prefix>.pdf`` (see the module docstring for the pages)."""
    d = "./output/data/" + prefix + "/"
    entries = [e for _, es in COMPARE_GROUPS for e in es]
    mkct    = _load_mkct(d)
    params  = load_config(prefix)
    xlims   = parse_xlims(params["xlims"], reorder = True)
    ensure_dir("./output/figures")
    if not all(_has(d, m, c, mkct) for m, c in entries):
        # No full comparison: a scalar-only prefix carries just the MKCT
        # autocorrelation (``corr_mkct.npz``) for the four cases.
        lines = []
        for case in ("qhm", "qah", "chm", "cah"):
            got = _autocorr(mkct, case)
            if got is None:
                continue
            t, C = got
            color, lw, alpha = CASE_STYLE[case]
            lines.append((t, C, color, METHOD_LS["mkct"], lw, alpha,
                          [-1, 1, 2], r"\ttfamily " + case.upper()))
        if lines:
            with PdfPages("./output/figures/compare@" + prefix + ".pdf") as pdf:
                GridPlt.reim4gridplt(
                    biylabel  = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$"],
                    supxlabel = "Time",
                    xlims     = xlims,
                    plot_data = [lines],
                    pdf = pdf, close_fig = True,
                )
        return
    results = {}
    for m, c in entries:
        if m == "mkct":
            rec      = mkct[c]
            t_c, coh = rec["cohe"]
            results[(m, c)] = {"pop":   rec["pop"],
                               "corr":  rec["corr"],
                               "xorr":  rec["xorr"],
                               "cohe+": (t_c, coh[0]),
                               "cohe-": (t_c, coh[1])}
        else:
            results[(m, c)] = _load_case(d, m, c)
    _draw(prefix, d, xlims, results)


def _bar(entries):
    """Proxy legend handles/labels for one family's ``(colour, ls, label)``."""
    handles = [Line2D([], [], color = c, ls = ls, lw = 1.5)
               for c, ls, _ in entries]
    labels  = [r"\ttfamily " + t for _, _, t in entries]
    return handles, labels


def _bath_kernel_page(pdf, kfile):
    """Content spec for the bath-kernel page: the four ``bathker.npz`` families."""
    if not os.path.exists(kfile):
        return
    K  = np.load(kfile)
    kn = K["n"]
    lines = [
        (kn, K["theta"],    "k",  "-",  1.5, "o", 3.5, r"$\theta_n(0,0)$"),
        (kn, K["eta_q"],    "C3", "-",  1.5, "s", 3.5,
         r"$\eta_n^{\text{(q)}}(0,0)$"),
        (kn, K["eta_q_01"], "C0", ":",  1.5, "^", 3.5,
         r"$\eta_n^{\text{(q)}}(0,1)$"),
        (kn, K["eta_c"],    "C4", "--", 1.5, "D", 3.5,
         r"$\eta_n^{\text{(c)}}(0,0)$"),
    ]
    def decorate(ax):
        # eta_n^q(0,1) diverges at n = 0: mark the infinite slope at n = 1
        ax.annotate("", xy = (1, ax.get_ylim()[1]),
                    xytext = (1, K["eta_q_01"][1]),
                    arrowprops = dict(arrowstyle = "->", color = "C0",
                                      ls = ":", lw = 1.5))
    GridPlt.semilog_page(
        pdf, lines, xlabel = r"$n$", ylabel = r"Bath kernel ($\lg$)",
        x_ticks = np.arange(0, int(kn[-1]) + 1, 3),
        legend_kwargs = {"ncol": 4}, decorate = decorate)


def _draw(prefix: str, d: str, xlims, results: dict):
    """Render the seven pages of ``compare@<prefix>.pdf``."""

    def lines(grp, which):
        out = []
        for method, case in grp:
            t, y = results[(method, case)][which]
            color, lw, alpha = CASE_STYLE[case]
            ls    = METHOD_LS[method]
            label = r"\ttfamily " + case.upper()
            if which == "pop":
                out.append((t, y[:, 0], color, ls, lw, alpha, label))
                out.append((t, y[:, 1], color, ls, lw, alpha / 2, ""))
            elif which == "corr":
                out.append((t, y, color, ls, lw, alpha, [-1, 1, 2], label))
            elif which == "xorr":
                out.append((t, y, color, ls, lw, alpha, [-1, 1, 2], label))
            elif which == "cohe+":
                out.append((t, y, color, ls, lw, alpha,
                            [-.5, .5, 2], label))
            elif which == "cohe-":
                out.append((t, y, color, ls, lw, alpha,
                            [-.5, .5, 2], label))
        return out

    biylabel   = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$",
                  r"$\expval*{\sigma_x(t) \sigma_y(0)}$"]
    biylabel_c = [r"$\expval*{\sigma_+(t)}$", r"$\expval*{\sigma_-(t)}$"]

    with PdfPages("./output/figures/compare@" + prefix + ".pdf") as pdf:
        # Pages 1-2: the two family legends, each on its own 16:1 strip.
        legend_kw = {'handlelength': 0.9, 'handletextpad': 0.3,
                     'columnspacing': 1.0, 'fontsize': 14}
        GridPlt._legend_bar(*_bar(LEGEND_QUANTUM), X0, X1, pdf,
                            legend_kwargs = legend_kw)
        GridPlt._legend_bar(*_bar(LEGEND_CLASSICAL), X0, X1, pdf,
                            legend_kwargs = legend_kw)
        # Pages 3-4: the two bodies (their legends stand alone above).
        for _, grp in COMPARE_GROUPS:
            GridPlt.reim4gridplt(
                biylabel  = biylabel,
                supxlabel = "Time",
                xlims     = xlims,
                pop_lines = lines(grp, "pop"),
                plot_data = [lines(grp, "corr"), lines(grp, "xorr")],
                pdf       = pdf, close_fig = True, emit_bar = False,
            )
        # Pages 5-6: the two coherence +/- bodies.
        for _, grp in COMPARE_GROUPS:
            GridPlt.reim4gridplt(
                biylabel  = biylabel_c,
                supxlabel = "Time",
                xlims     = xlims,
                plot_data = [lines(grp, "cohe+"), lines(grp, "cohe-")],
                pdf       = pdf, close_fig = True,
            )
        # Page 7: the bath kernels.
        _bath_kernel_page(pdf, "./output/data/" + prefix + "/bathker.npz")


if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix)

# %%
