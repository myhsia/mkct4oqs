# %%
"""The degree ladder in the ``corrmat`` page format: an optimum, not a trend.

``FIG9`` varies the information (``N``, one control) and this varies the **model
size at fixed information** -- the full moment set, one curve per denominator degree
``L`` -- on the same 4x4 ``C_ij(t)`` grid.  It is the counterpart of ``FIG9`` and it
says the opposite thing on purpose: the error falls to a minimum in ``L`` and rises
again, because too few poles cannot represent the kernel and too many fit the samples
and extrapolate worse (the moment Hankel's effective rank is only 5-9).

The key is its own page (``pltools.GridPlt._legend_bar``) with no title -- the house
16:1 height -- and the **control is the page tag**:

    page 1  legend bar: entries ``L = 12`` ... ``L = 20`` and ``\ttfamily HEOM``
    page 2  the 4x4 grid: Re solid, Im at 45 % opacity, tagged ``\texttt{N = 25}``

Reads ``corrmat_bary_degrees.npz`` (``bary.py -degrees ...``); repeats no solve.
Writes ``output/bary_degree@<prefix>.md`` with the error table.

Usage:
    python bary.py -degrees 12 13 14 18 20 -prefix A-base_line
    python FIG10@bary_degree.py -prefix A-base_line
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
from pltools import GridPlt
import mre as core

#: One colour and one line style per degree, fixed so two runs are comparable.
STYLE = [("C0", "-"), ("C1", "-"), ("C2", "-"), ("C4", "-"), ("C5", "-")]
MD = "./output/bary_degree@{prefix}.md"


#: The four physical cases, in the canonical order.
CASES = ("qhm", "qah", "chm", "cah")
#: The only case with a reference (``reference.py`` is quantum-harmonic).
REF_CASE = "qhm"


def load_degrees(prefix):
    """``{case: [(degree, t, C)]}`` ascending, from the cache."""
    path = f"./output/data/{prefix}/corrmat_bary_degrees.npz"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing; run `python bary.py -degrees 12 13 14 18 20 "
            f"-prefix {prefix}`")
    raw = load_group(path)[0]
    out = {}
    for key, (t, C) in raw.items():
        case, tag = key.split(":")
        out.setdefault(case, []).append((int(tag[1:]), t, C))
    for case in out:
        out[case].sort(key = lambda item: item[0])
    return {case: out[case] for case in CASES if case in out}


def self_consistency(rows, tf):
    """Relative change of ``C`` between consecutive degrees (reference-free)."""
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


def write_markdown(prefix, per_case, n_mom, fixed_l = None,
                   fixed_degree = 13, path = None):
    """Per-case tables; ``E`` only where a reference exists."""
    path = path or MD.format(prefix = prefix)
    lines = [f"# Barycentric degree ladder, `{prefix}` -- `N = {n_mom}`", "",
             f"`L` varies, the information is held at `N = {n_mom}`.  The ladder has",
             "a minimum: this is why `L` is not a knob and `L = N - 11` places it.",
             "",
             "`E` is the matrix Frobenius error in percent against HEOM, which exists",
             f"for `{REF_CASE}` only.  The other cases carry `sc`, the relative change",
             "of `C` between consecutive degrees: a reference-free witness, **not**",
             "an error.", ""]
    for case, rows in per_case.items():
        lines += [f"## `{case}`", "", "| L | " +
                  ("E (%) |" if case == REF_CASE else "sc |"),
                  "|---:|" + ("---:|" if case == REF_CASE else "---:|")]
        for r in rows:
            tail = (f"{r['E']:.4g}" if r.get("E") is not None
                    else ("--" if r.get("sc") is None else f"{r['sc']:.2e}"))
            lines.append(f"| {r['L']} | {tail} |")
    if fixed_l:
        lines += ["", "## The same held the other way round: `L` fixed, `N` varies", "",
                  f"`E` for a fixed denominator degree `L = {fixed_degree}` with the",
                  "moments growing, so the information is the only thing changing.", "",
                  "| N_mom | E (%) |", "|---:|---:|"]
        for r in fixed_l:
            lines.append(f"| {r['N_mom']} | {r['E']:.4g} |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE", path, flush = True)


def main(prefix = "A-base_line", tmax = None, fixed_l = 13):
    params = load_config(prefix)
    tf = (parse_xlims(params["xlims_calc"], reorder = True)[0][1]
          if tmax is None else float(tmax))
    d = f"./output/data/{prefix}/"
    by_case = load_degrees(prefix)
    ref = None
    if os.path.exists(d + "corrmat_heom.npz"):
        t_ref, c_ref = load_group(d + "corrmat_heom.npz")[0][REF_CASE]
        win = t_ref <= tf * (1.0 + 1e-9)
        ref = (t_ref[win], c_ref[win])

    per_case = {}
    for case, orders in by_case.items():
        sc = self_consistency(orders, tf)
        rows = []
        for k, (degree, t, C) in enumerate(orders):
            err = None
            if ref is not None and case == REF_CASE:
                err = 100.0 * core._corrmat_error(
                    C, core._interp_mat(ref[1], ref[0], t))
            rows.append({"L": degree,
                         "E": (float(err) if err is not None else None),
                         "sc": sc[k]})
        per_case[case] = rows

    orders = next(iter(by_case.values()))
    series = []
    for k, (degree, t, C) in enumerate(orders):
        color, ls = STYLE[k % len(STYLE)]
        series.append((t, C, color, ls, f"$L$ = {degree}"))

    # the same ladder held the other way round: L fixed, N varying (cached)
    # the fixed-L ladder of the reference case, for the same table
    fixed_rows = []
    fpath = d + "corrmat_bary_fixedL.npz"
    if os.path.exists(fpath) and ref is not None:
        raw = load_group(fpath)[0]
        picks = [(k, v) for k, v in raw.items() if k.startswith(REF_CASE + ":N")]
        for key, (t, C) in sorted(picks, key = lambda kv: int(kv[0].split("N")[1])):
            fixed_rows.append({"N_mom": int(key.split("N")[1]),
                            "E": float(100.0 * core._corrmat_error(
                                C, core._interp_mat(ref[1], ref[0], t)))})

    # the fixed value of the control, read from the archive the cache came from
    method = "block_sp" if os.path.exists(d + "moments.block_sp.mat.npz") \
        else "symbolic"
    n_mom = int(np.load(d + f"moments.{method}.mat.npz")["qhm"].shape[0])
    tag_tpl = r"\texttt{%s} $\cdot$ $N$ = %d"

    handles = [Line2D([], [], color = c, ls = ls, lw = 1.4)
               for (_t, _C, c, ls, _lab) in series]
    labels = [lab for (_t, _C, _c, _ls, lab) in series]
    handles.append(Line2D([], [], color = "k", ls = "--", lw = 1.4))
    labels.append(r"{\ttfamily HEOM}")

    ensure_dir("./output/figures")
    path = f"./output/figures/corrmat-bary-degree@{prefix}.pdf"
    with PdfPages(path) as pdf:
        bodies = []
        for case in by_case:
            bodies.append(page("qhm", series, tf,
                               ref = ref if case == REF_CASE else None,
                               tag = tag_tpl % (case, n_mom), legend = False,
                               fade_imag = True))
        x0, x1 = GridPlt._legend_xy(bodies[0].axes)
        # six entries need a smaller key than the three of the other figures;
        # the bar height is fixed by figsize, so this does not change it
        GridPlt._legend_bar(handles, labels, x0, x1, pdf,
                            legend_kwargs = {"fontsize": 11,
                                             "handlelength": 1.2,
                                             "columnspacing": 1.0})
        for fig in bodies:
            pdf.savefig(fig)
    print("wrote " + path + f"  ({len(bodies)} case pages + 1 bar)")
    write_markdown(prefix, per_case, n_mom, fixed_l = fixed_rows,
                   fixed_degree = fixed_l)
    for case, rows in per_case.items():
        best = min((r for r in rows if r.get("E") is not None),
                   key = lambda r: r["E"], default = None)
        if best:
            print(f"  {case}: best L={best['L']} E={best['E']:.4g} %")
        else:
            print(f"  {case}: sc " + " ".join(
                "--" if r.get("sc") is None else f"{r['sc']:.1e}" for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description = "Degree ladder in the corrmat page format.")
    ap.add_argument("-prefix", type = str, default = "A-base_line",
                    help = "config to draw (default: %(default)s)")
    ap.add_argument("-tmax", type = float, default = None,
                    help = "window upper limit (default: the config tf)")
    ap.add_argument("-fixed-l", type = int, default = 13,
                    help = "degree the cached fixed-L archive was made with "
                           "(bary.py -depths ... -fixed-l L; default: %(default)s)")
    args = ap.parse_args()
    main(prefix = args.prefix, tmax = args.tmax, fixed_l = args.fixed_l)

# %%
