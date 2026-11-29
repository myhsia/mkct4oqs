# %%
"""The depth ladder in the ``corrmat`` page format: one page per case.

Three figures carry the story, each with exactly one thing moving.  The key lives on
its own page (``pltools.GridPlt._legend_bar``, the house 16:1 bar) and the **control
is the page tag**:

    page 1  legend bar: entries ``N = 16`` ... ``N = 24``, and ``HEOM`` for qhm
    page 2+ one body page per case, tagged ``qah · L = 13``

The four cases are the physical ones (quantum/classical x harmonic/anharmonic), not
four methods.  ``corrmat_heom.npz`` holds only ``qhm`` -- ``reference.py`` computes
the quantum-harmonic matrix and nothing else -- so the ``HEOM`` overlay and the error
``E`` exist on the ``qhm`` page only; the other three carry the five curves alone and
their table column is the **self-consistency** (the relative change of ``C`` between
consecutive depths), which is reference-free and is not an error.

- default (controlled): ``N`` runs, the denominator is held at ``-fixed-l`` (13).
- ``-rule`` (coupled, shipped): ``N`` runs and ``L`` follows ``L = N - 11``.

Usage:
    python bary.py -depths 16 18 20 22 24 25 -fixed-l 13 -prefix A-base_line
    python FIG9@bary_depth.py -prefix A-base_line
    python FIG9@bary_depth.py -prefix A-base_line -rule
"""
# %%
import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from corrmat_page import page
from fsutils import ensure_dir, load_config, load_group, parse_xlims
from mkct_rational.baryfit import default_degree
from mkct_rational.algebra import kernel_series
from pltools import GridPlt
import mre as core

#: One colour and one line style per series, fixed so two runs are comparable.
STYLE = [("C0", "-"), ("C1", "-"), ("C2", "-"), ("C4", "-"), ("C5", "-")]
#: The five depths a body page draws; the table also carries ``N = 25``.
PICKS = 5
CASES = ("qhm", "qah", "chm", "cah")
#: The only case with a reference (``reference.py`` is quantum-harmonic).
REF_CASE = "qhm"
MD = "./output/bary_depth@{prefix}.md"
MD_RULE = "./output/bary_depth_rule@{prefix}.md"


def load_series(prefix, rule: bool):
    """``{case: [(depth, t, C)]}`` ascending, from the coupled or the controlled cache."""
    name = "corrmat_bary_orders.npz" if rule else "corrmat_bary_fixedL.npz"
    path = f"./output/data/{prefix}/{name}"
    if not os.path.exists(path):
        flag = "" if rule else "-fixed-l 13 "
        raise FileNotFoundError(
            f"{path} is missing; run `python bary.py -depths 16 18 20 22 24 25 "
            f"{flag}-prefix {prefix}`")
    raw = load_group(path)[0]
    out = {}
    for key, (t, C) in raw.items():
        case, tag = key.split(":")
        out.setdefault(case, []).append((int(tag[1:]), t, C))
    for case in out:
        out[case].sort(key = lambda item: item[0])
    return {case: out[case] for case in CASES if case in out}


def rule_degrees(prefix, depths):
    """The degree the rule picks at each depth, from the archive alone."""
    d = f"./output/data/{prefix}/"
    method = "block_sp" if os.path.exists(d + "moments.block_sp.mat.npz") \
        else "symbolic"
    mom = np.load(d + f"moments.{method}.mat.npz")["qhm"]
    return {n: int(default_degree(kernel_series(mom[:n]).shape[0]))
            for n in depths}


def reference(prefix, tf):
    """The HEOM matrix on the window, or ``None`` when absent."""
    path = f"./output/data/{prefix}/corrmat_heom.npz"
    if not os.path.exists(path):
        return None
    t_ref, c_ref = load_group(path)[0][REF_CASE]
    win = t_ref <= tf * (1.0 + 1e-9)
    return (t_ref[win], c_ref[win])


def self_consistency(rows, tf):
    """Relative change of ``C`` between consecutive cached depths (reference-free).

    The later, finer solution is interpolated onto the earlier grid and compared
    element by element, so the two are read on one axis.  It is a convergence
    witness, not an error: it says the reconstruction stopped moving, nothing about
    how far it is from the truth.
    """
    out = [None]
    for a, b in zip(rows, rows[1:]):
        ta, Ca = a[1], a[2]
        tb, Cb = b[1], b[2]
        win = tb <= tf * (1.0 + 1e-9)
        tb_w, Cb_w = tb[win], Cb[win]
        flat_b = Cb_w.reshape(tb_w.size, -1)
        on_a = np.stack([np.interp(ta, tb_w, flat_b[:, k].real)
                         + 1j * np.interp(ta, tb_w, flat_b[:, k].imag)
                         for k in range(flat_b.shape[1])], axis = 1)
        on_a = on_a.reshape(Ca.shape)
        num = float(np.linalg.norm(Ca - on_a))
        den = float(np.linalg.norm(on_a))
        out.append(num / den if den else None)
    return out


def write_markdown(prefix, per_case, fixed_l, rule: bool):
    """Per-case tables; ``E`` only where a reference exists."""
    head = (f"# Barycentric depth ladder, `{prefix}` -- "
            + ("`L = N - 11` (coupled)" if rule else f"`L = {fixed_l}`"))
    lines = [head, "",
             ("`N` varies and `L` follows the rule, so both move: this is the shipped"
              " behaviour, not a controlled comparison." if rule else
              f"`N` varies, the denominator is held at `L = {fixed_l}`."),
             "",
             "`E` is the matrix Frobenius error in percent against HEOM, which exists",
             f"for `{REF_CASE}` only (`reference.py` is quantum-harmonic).  The other",
             "cases carry `sc`, the relative change of `C` between consecutive",
             "depths: a reference-free convergence witness, **not** an error.", ""]
    for case, rows in per_case.items():
        if rule:
            lines += ["", f"## `{case}`", "", "| N_mom | L | " +
                      ("E (%) |" if case == REF_CASE else "sc |"),
                      "|---:|---:|" + ("---:|" if case == REF_CASE else "---:|")]
            for r in rows:
                tail = (f"{r['E']:.4g}" if r.get("E") is not None
                        else ("--" if r.get("sc") is None else f"{r['sc']:.2e}"))
                lines.append(f"| {r['N_mom']} | {r['L']} | {tail} |")
        else:
            lines += ["", f"## `{case}`", "", "| N_mom | " +
                      ("E (%) |" if case == REF_CASE else "sc |"),
                      "|---:|" + ("---:|" if case == REF_CASE else "---:|")]
            for r in rows:
                tail = (f"{r['E']:.4g}" if r.get("E") is not None
                        else ("--" if r.get("sc") is None else f"{r['sc']:.2e}"))
                lines.append(f"| {r['N_mom']} | {tail} |")
    path = (MD_RULE if rule else MD).format(prefix = prefix)
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE", path, flush = True)


def main(prefix = "A-base_line", tmax = None, rule: bool = False,
         fixed_l: int = 13):
    params = load_config(prefix)
    tf = (parse_xlims(params["xlims_calc"], reorder = True)[0][1]
          if tmax is None else float(tmax))
    d = f"./output/data/{prefix}/"
    by_case = load_series(prefix, rule)
    ref_all = reference(prefix, tf)
    degrees_map = rule_degrees(prefix, [x[0] for x in next(iter(by_case.values()))]) \
        if rule else {}

    per_case = {}
    for case, orders in by_case.items():
        sc = self_consistency(orders, tf)
        ref = ref_all if case == REF_CASE else None
        rows = []
        for k, (depth, t, C) in enumerate(orders):
            err = None
            if ref is not None:
                err = 100.0 * core._corrmat_error(
                    C, core._interp_mat(ref[1], ref[0], t))
            rows.append({"N_mom": depth, "L": degrees_map.get(depth),
                         "E": (float(err) if err is not None else None),
                         "sc": sc[k]})
        per_case[case] = rows

    # the key is one page; the control is the page tag
    first = next(iter(by_case.values()))
    drawn = first[:PICKS]
    handles = [Line2D([], [], color = STYLE[k % len(STYLE)][0], ls = "-", lw = 1.4)
               for k in range(len(drawn))]
    labels = [f"$N$ = {depth}" for (depth, _t, _C) in drawn]
    handles.append(Line2D([], [], color = "k", ls = "--", lw = 1.4))
    labels.append(r"{\ttfamily HEOM}")

    name = "corrmat-bary-depth-rule@" if rule else "corrmat-bary-fixedL@"
    path = f"./output/figures/{name}{prefix}.pdf"
    ensure_dir("./output/figures")
    with PdfPages(path) as pdf:
        body = None
        bodies = []
        for case, orders in by_case.items():
            series = []
            for k, (depth, t, C) in enumerate(orders[:PICKS]):
                color, ls = STYLE[k % len(STYLE)]
                series.append((t, C, color, ls, f"$N$ = {depth}"))
            control = ("$L$ = $N-11$" if rule else f"$L$ = {fixed_l}")
            # usetex has no unicode middle dot; the separator is math mode
            tag = rf"\texttt{{{case}}} $\cdot$ {control}"
            fig = page("qhm", series, tf,
                       ref = ref_all if case == REF_CASE else None,
                       tag = tag, legend = False, fade_imag = True)
            bodies.append(fig)
        x0, x1 = GridPlt._legend_xy(bodies[0].axes)
        GridPlt._legend_bar(handles, labels, x0, x1, pdf,
                            legend_kwargs = {"fontsize": 11,
                                             "handlelength": 1.2,
                                             "columnspacing": 1.0})
        for fig in bodies:
            pdf.savefig(fig)
    print("wrote " + path + f"  ({len(bodies)} case pages + 1 bar)")
    write_markdown(prefix, per_case, fixed_l, rule)
    for case, rows in per_case.items():
        if any(r.get("E") is not None for r in rows):
            best = min((r for r in rows if r.get("E") is not None),
                       key = lambda r: r["E"])
            print(f"  {case}: best E {best['E']:.4g} % at N={best['N_mom']}")
        else:
            tail = rows[-1].get("sc")
            print(f"  {case}: no reference; sc at the deepest = "
                  + ("--" if tail is None else f"{tail:.2e}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description = "Depth ladder in the corrmat page format.")
    ap.add_argument("-prefix", type = str, default = "A-base_line",
                    help = "config to draw (default: %(default)s)")
    ap.add_argument("-tmax", type = float, default = None,
                    help = "window upper limit (default: the config tf)")
    ap.add_argument("-rule", action = "store_true",
                    help = "draw the coupled case (L = N - 11)")
    ap.add_argument("-fixed-l", type = int, default = 13,
                    help = "the degree held in the controlled case "
                           "(default: %(default)s)")
    args = ap.parse_args()
    main(prefix = args.prefix, tmax = args.tmax, rule = args.rule,
         fixed_l = args.fixed_l)

# %%
