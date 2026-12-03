# %%
"""Consolidated reference-scenario comparison figure.

Unlike the per-method PDFs of ``FIG4@robustness.py``, the reference scenario is drawn
as one figure comparing the methods within each bath family:

  page 1  the quantum-bath legend bar  (QHM/QAH for MKCT and FSSH, plus HEOM);
  page 2  the classical-bath legend bar (CHM/CAH for MKCT and FSSH);
  page 3  the quantum-family body  (HEOM plus the MKCT/FSSH archives present, QHM/QAH);
  page 4  the classical-family body (the same archives present, CHM/CAH);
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
from pltools import GridPlt, parse_xlims, parse_xlims_plot
from fsutils import load_config, ensure_dir, load_npz, load_group
from corrmat import observables, load_corrmat


# Case style (colour, linewidth, alpha) and method style (linestyle).  The
# four case colours mirror ``FIG4@robustness.py``'s VARIANTS; the linestyle is the method.
CASE_STYLE = {
    "qhm":  ("C3", 1.5, 1.0),
    "qah":  ("C0", 1.5, 1.0),
    "chm":  ("C4", 1.8, 0.5),
    "cah":  ("C2", 1.8, 0.5),
    "heom": ("k",  1.2, 1.0),
}
METHOD_LS = {"pade": "-", "bary": (0, (4, 1)), "fssh": "--", "heom": "-"}
# The surface-hopping matrices of this repository's reference scenario live in
# the sibling ``sh4oqs`` checkout (no links in ``output/data``).
SH_DATA = os.environ.get("SH_REF_DATA", "../../sh4oqs/source/output/data")
# Each body overlays one bath family across the available methods; the reference
# exists for the quantum harmonic case only, so it enters the quantum body alone.
# (This figure covers the linear reference scenario, so its reference is the
# standard HEOM; the quadratic K panel legend is built by ``FIG4@robustness.py``.)
COMPARE_GROUPS = [
    ("quantum",   [("heom", "qhm"),
                   ("pade", "qhm"), ("pade", "qah"),
                   ("fssh", "qhm"), ("fssh", "qah")]),
    ("classical", [("pade", "chm"), ("pade", "cah"),
                   ("fssh", "chm"), ("fssh", "cah")]),
]
# The legend names the *case*, never the method: the colour is the case and the
# linestyle the method, and the caption states that key once.  Building the bar
# from the series that are drawn keeps it true by construction, so there is no
# static list to fall out of step with the data.
CASE_COLOR = {"qhm": "C3", "qah": "C0", "chm": "C4", "cah": "C2",
              "heom": "k"}
CASE_LABEL = {"qhm": "QHM", "qah": "QAH", "chm": "CHM", "cah": "CAH",
              "heom": "HEOM"}
# Left/right margins of the bodies, matched by the standalone legend bars.
X0, X1 = 0.08, 0.92
RUNLIST = ["A-base_line"]


def _suffix(method: str, case: str) -> str:
    """npz suffix for one ``(method, case)`` pair."""
    if method == "pade":
        return case
    if method == "fssh":
        return "fssh_" + case
    if method == "heom":
        return "heom"
    raise ValueError(f"unknown method {method!r}")


def _load_case(d: str, method: str, case: str) -> dict:
    """Load the five observables of a per-case pair (FSSH or HEOM).

    Returns ``{quantity: (t, y)}`` with ``pop`` as ``(t, (nt, 2))``.  The
    HEOM reference is one physical object for every case, rebuilt from
    ``corrmat_heom.npz``; the surface-hopping matrices are read from this
    directory when present and otherwise from the sibling ``sh4oqs`` checkout
    (``SH_DATA``), grouped or per case (``corrmat.load_corrmat``).
    """
    if method == "heom":
        t, C = load_corrmat(d, "heom")["qhm"]
    else:
        prefix = os.path.basename(d.rstrip("/"))
        got = load_corrmat(d, method, case).get(case)
        if got is None:
            got = load_corrmat(os.path.join(SH_DATA, prefix), method,
                               case).get(case)
        if got is None:
            raise FileNotFoundError(
                f"no corrmat_{method} for {prefix}/{case} in {d} or {SH_DATA}")
        t, C = got
    obs = observables(C)
    return {"pop": (t, obs["pop"].real), "cohe+": (t, obs["cohe+"]),
            "cohe-": (t, obs["cohe-"]), "corr": (t, obs["corr"]),
            "xorr": (t, obs["xorr"])}


MKCT_QUANTITIES = ("pop", "cohe+", "cohe-", "corr", "xorr")


def _load_method(d: str, method: str = "pade") -> dict:
    """Rebuild a matrix method's observables from ``corrmat_<method>.npz``.

    Returns ``{case: {quantity: (t, y)}}`` with each case's own ``t``.  The
    matrix methods (``pade``, ``bary``) share the archive layout.
    """
    out = {}
    path = d + f"corrmat_{method}.npz"
    if not os.path.exists(path):
        return out
    series, _ = load_group(path)
    for case, (t, C) in series.items():
        obs = observables(C)
        out[case] = {"pop": (t, obs["pop"].real),
                     "cohe+": (t, obs["cohe+"]),
                     "cohe-": (t, obs["cohe-"]),
                     "corr": (t, obs["corr"]),
                     "xorr": (t, obs["xorr"])}
    return out


def _has(d: str, method: str, case: str, loaded: dict) -> bool:
    """Whether one ``(method, case)`` pair carries its five observables."""
    if method in ("pade", "bary"):
        return all(q in loaded[method].get(case, {}) for q in MKCT_QUANTITIES)
    if method == "heom":
        return bool(load_corrmat(d, "heom"))
    prefix = os.path.basename(d.rstrip("/"))
    return (case in load_corrmat(d, method)
            or case in load_corrmat(os.path.join(SH_DATA, prefix), method))


def _autocorr(pade: dict, case: str):
    """``(t, C)`` of a case's Pade autocorrelation, if present."""
    return pade.get(case, {}).get("corr")


def main(prefix: str = "A-base_line"):
    """Write ``compare@<prefix>.pdf`` (see the module docstring for the pages)."""
    d = "./output/data/" + prefix + "/"
    loaded   = {m: _load_method(d, m)
                for m in ("pade", "bary")}
    pade     = loaded["pade"]
    # Draw the methods a directory actually holds: a group keeps only its
    # available (method, case) pairs, so adding a method to COMPARE_GROUPS does
    # not degrade the figure while its archive is absent.
    groups   = [(name, [(m, c) for m, c in grp
                        if _has(d, m, c, loaded)])
                for name, grp in COMPARE_GROUPS]
    entries  = [e for _, es in groups for e in es]
    params  = load_config(prefix)
    xlims   = parse_xlims(params["xlims_calc"], reorder = True)
    # Plotting windows: the population may show its own span (xlims_plot
    # group 1); the grid uses group 2, and the columns scale with the spans.
    pop_xlims, cor_xlims = parse_xlims_plot(params)
    ensure_dir("./output/figures")
    if not entries:
        # No full comparison: a scalar-only prefix carries just the Pade
        # autocorrelation (``corr_pade.npz``) for the four cases.
        lines = []
        for case in ("qhm", "qah", "chm", "cah"):
            got = _autocorr(pade, case)
            if got is None:
                continue
            t, C = got
            color, lw, alpha = CASE_STYLE[case]
            lines.append((t, C, color, METHOD_LS["pade"], lw, alpha,
                          [-1, 1, 2], r"\ttfamily " + case.upper()))
        if lines:
            with PdfPages("./output/figures/compare@" + prefix + ".pdf") as pdf:
                GridPlt.reim4gridplt(
                    biylabel  = [r"$\expval*{\sigma_x(t) \sigma_x(0)}$"],
                    supxlabel = None,
                    xlims     = xlims,
                    plot_data = [lines],
                    pdf = pdf, close_fig = True,
                )
        return
    results = {}
    for m, c in entries:
        if m in ("pade", "bary"):
            results[(m, c)] = dict(loaded[m][c])
        else:
            results[(m, c)] = _load_case(d, m, c)
    _draw(prefix, d, cor_xlims, results, groups, pop_xlims)


def _case_legend(grp):
    """One bar row per case drawn in a family, colour = case, reference last.

    The method is not in the label: colour carries the case and linestyle the
    method, and the caption states that key once.  Deriving the rows from the
    drawn ``(method, case)`` pairs is what keeps the bar honest -- a static list
    with a parenthesised method token (the retired ``_filter_legend``) had to be
    parsed back out, and stopped working the moment the label named only the case.
    """
    seen = []
    for method, case in grp:
        if method != "heom" and case not in seen:
            seen.append(case)
    rows = [(CASE_COLOR[c], "-", CASE_LABEL[c]) for c in seen]
    if any(method == "heom" for method, _ in grp):
        # The reference is a method, not a case: it gets the black row, last.
        rows.append(("k", "-", "HEOM"))
    return rows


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
        x_ticks = np.arange(0, int(kn[-1]) + 1, 3),   # 0, 3, ..., 24
        legend_kwargs = {"ncol": 4}, decorate = decorate)


def _draw(prefix: str, d: str, xlims, results: dict, groups: list,
          pop_xlims = None):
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
        bars = {name: _case_legend(grp) for name, grp in groups}
        GridPlt._legend_bar(*_bar(bars.get("quantum", [])),
                            X0, X1, pdf, legend_kwargs = legend_kw)
        GridPlt._legend_bar(*_bar(bars.get("classical", [])),
                            X0, X1, pdf, legend_kwargs = legend_kw)
        # Pages 3-4: the two bodies (their legends stand alone above).
        for _, grp in groups:
            if not grp:
                continue
            GridPlt.reim4gridplt(
                biylabel  = biylabel,
                supxlabel = None,
                xlims     = xlims,
                pop_lines = lines(grp, "pop"),
                pop_xlims = pop_xlims,
                plot_data = [lines(grp, "corr"), lines(grp, "xorr")],
                pdf       = pdf, close_fig = True, emit_bar = False,
            )
        # Pages 5-6: the two coherence +/- bodies.
        for _, grp in groups:
            if not grp:
                continue
            GridPlt.reim4gridplt(
                biylabel  = biylabel_c,
                supxlabel = None,
                xlims     = xlims,
                plot_data = [lines(grp, "cohe+"), lines(grp, "cohe-")],
                pdf       = pdf, close_fig = True,
            )
        # Page 7: the bath kernels.
        _bath_kernel_page(pdf, "./output/data/" + prefix + "/bathker.npz")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description = "Consolidated reference-scenario figure.")
    ap.add_argument("-sh", type = str, default = SH_DATA,
                    help = "surface-hopping data directory (default: the "
                           "sibling sh4oqs checkout)")
    ap.add_argument("-prefix", type = str, default = None,
                    help = "single config (default: every prefix of RUNLIST)")
    args = ap.parse_args()
    SH_DATA = args.sh
    for prefix in ([args.prefix] if args.prefix else RUNLIST):
        main(prefix = prefix)

# %%
