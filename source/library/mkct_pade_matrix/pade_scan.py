"""Pade-order scan for MKCT: score every admissible (m, n) for QHM vs HEOM.

For each config, scan all Pade orders (m, n) with m, n >= 2 and m + n <= N - 2
(N = number of moments), reconstruct the QHM observables with
``MKCT_solver.solve_pade``, and score them against the HEOM reference with the
relative L2 error

    E(m, n) = sum_obs || y_obs - y'_obs ||_2 / || y_obs ||_2

over ``obs = {population, cohe+, cohe-, C_mu, C_x}`` on the full ``[0, tf]``
grid.  Every pair is ranked, and the script writes

    output/pade_scan_results.json   all pairs (infeasible pairs as ``null``)
    output/pade_scan.md             the full worst-to-best ranking per config
    output/figures/pade_scan.pdf    the error matrix over the admissible grid

reporting the mean relative error ``(E / N_OBS) * 100 %``.

Run from anywhere::

    python source/library/mkct_pade_matrix/pade_scan.py            # scan (or reuse cache)
    python source/library/mkct_pade_matrix/pade_scan.py --rescan   # force a fresh scan
"""

import contextlib, io, json, math, os, sys, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(SOURCE_DIR, "library"))

from qutils import Pauli, basis, qubit, get_expval_ABrho0          # noqa: E402
from fsutils import load_config, load_npz, load_moments, ensure_dir, moments_filename  # noqa: E402
from pltools import parse_xlims                                    # noqa: E402
from mkct_pade_matrix.mkct_solver import MKCT_solver               # noqa: E402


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

N_OBS = 5            # population, cohe+, cohe-, C_mu, C_x
DECADES = 3.0        # colour-bar span (decades of the mean relative error)
OUT_DIR = os.path.join(SOURCE_DIR, "output")
FIG_DIR = os.path.join(OUT_DIR, "figures")
MD_PATH = os.path.join(OUT_DIR, "pade_scan.md")
JSON_PATH = os.path.join(OUT_DIR, "pade_scan_results.json")
HEATMAP_PATH = os.path.join(FIG_DIR, "pade_scan.pdf")

X, Y = Pauli("x"), Pauli("y")
P_list = [basis(2, 0, kind = "ketbra"), basis(2, 1, kind = "ketbra")]
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
rho0 = {"0": basis(2, 0, kind = "ketbra"),
        "x": qubit(theta = 2 * np.pi / 3, kind = "ketbra")}
A = {"pop": P_list, "+": Pauli("+"), "-": Pauli("-"), "corr": X, "xorr": X}
Brho0 = {"pop": rho0["0"], "+": rho0["0"], "-": rho0["0"],
         "corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}


def _rnorm(y):
    return float(np.sqrt(np.sum(np.abs(y) ** 2)))


def _interp(yh, th, t):
    """Resample the HEOM reference ``yh(th)`` onto the MKCT times ``t``."""
    return np.interp(t, th, yh.real) + 1j * np.interp(t, th, yh.imag)


def scan_config(prefix):
    """Return ``[{'m','n','Nmax','E'}]`` over all admissible Pade orders."""
    params = load_config(prefix)
    rescale = params["scale"]
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    mom = load_moments(os.path.join(SOURCE_DIR, "output", "moments",
                                    prefix, moments_filename("qhm", "matrix")))
    N = mom.shape[0]
    Mmax = N - 2
    d = os.path.join(SOURCE_DIR, "output", "data", prefix) + os.sep
    th, ph = load_npz(d + "pop_heom.npz")
    _, cph = load_npz(d + "cohe_heom.npz")
    _, cmh = load_npz(d + "cohem_heom.npz")
    _, Cmuh = load_npz(d + "corr_heom.npz")
    _, Cxh = load_npz(d + "xorr_heom.npz")

    solver = MKCT_solver.init(mom, rescale = rescale)
    res = []
    t0 = time.time()
    for m in range(2, Mmax - 1):
        for n in range(2, Mmax - m + 1):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    t, Ct = solver.solve_pade(
                        tf = 20 * tf, tfout = tf, dt = 0.01, kernel_order = 1,
                        pade_order = (m, n), conv_domain = "time",
                        pade_backend = "scipy", rtol = 1e-8)
                pop = np.zeros((len(t), 2), complex)
                for i in range(2):
                    pop[:, i] = get_expval_ABrho0(
                        Ct, A["pop"][i], Brho0["pop"], basis_list)
                cp = get_expval_ABrho0(Ct, A["+"], Brho0["+"], basis_list)
                cm = get_expval_ABrho0(Ct, A["-"], Brho0["-"], basis_list)
                Cmu = get_expval_ABrho0(Ct, A["corr"], Brho0["corr"], basis_list)
                Cmu = Cmu / Cmu[0]
                Cx = get_expval_ABrho0(Ct, A["xorr"], Brho0["xorr"], basis_list)
                phi = np.stack([np.interp(t, th, ph[:, i]) for i in range(2)], axis = 1)
                E = (_rnorm(pop.real - phi) / _rnorm(ph)
                     + _rnorm(cp - _interp(cph, th, t)) / _rnorm(cph)
                     + _rnorm(cm - _interp(cmh, th, t)) / _rnorm(cmh)
                     + _rnorm(Cmu - _interp(Cmuh, th, t)) / _rnorm(Cmuh)
                     + _rnorm(Cx - _interp(Cxh, th, t)) / _rnorm(Cxh))
                E = float(E)
                if not np.isfinite(E):
                    E = np.inf
            except Exception:
                E = np.inf
            res.append({"m": m, "n": n, "Nmax": m + n + 2, "E": E})
    feas = sorted([r for r in res if np.isfinite(r["E"])], key = lambda r: r["E"])
    print(f"[{prefix}] N={N} pairs={len(res)} feasible={len(feas)} "
          f"time={time.time()-t0:.0f}s argmin=({feas[0]['m']},{feas[0]['n']}) "
          f"N{feas[0]['Nmax']} E={feas[0]['E']:.4e}", flush = True)
    return res


def write_markdown(raw, path = MD_PATH):
    """Full worst-to-best ranking of every feasible pair, per config."""
    lines = [
        "# Pade-order scan (QHM vs HEOM)", "",
        "Error metric: `E = sum_obs ||y_obs - y'_obs||_2 / ||y_obs||_2` over the "
        "full `[0, tf]` (complex), QHM vs HEOM; the tables report the **mean "
        "relative error** `(E/5)*100%` (obs: population, cohe+, cohe-, C_mu, "
        "C_x).",
        "`Nmax = m + n + 2`; pairs satisfy `m, n >= 2` and singular/infeasible "
        "pairs are excluded. Each config lists **every feasible pair**, ordered "
        "from **largest (#1)** to **smallest** error.", "",
        "| config | best (m, n) | Nmax | mean error (%) | feasible pairs |",
        "|---|---|---:|---:|---:|",
    ]
    for prefix in RUNLIST:
        feas = sorted([r for r in raw[prefix] if np.isfinite(r["E"])],
                      key = lambda r: r["E"])
        b = feas[0]
        lines.append(f"| {prefix} | ({b['m']}, {b['n']}) | {b['Nmax']} | "
                     f"{b['E'] / N_OBS * 100:.4g} | {len(feas)} |")
    for prefix in RUNLIST:
        feas = sorted([r for r in raw[prefix] if np.isfinite(r["E"])],
                      key = lambda r: r["E"])
        lines += ["", f"## {prefix}", "",
                  "| # | m | n | Nmax | mean error (%) |",
                  "|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(reversed(feas), start = 1):
            lines.append(f"| {i} | {r['m']} | {r['n']} | {r['Nmax']} | "
                         f"{r['E'] / N_OBS * 100:.4g} |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE", path, flush = True)


def _matrix_values(rows):
    """Dense ``[n, m]`` mean-error array (%) and its ``m``/``n`` maxima."""
    mmax = max(r["m"] for r in rows)
    nmax = max(r["n"] for r in rows)
    Er = np.full((nmax + 1, mmax + 1), np.nan)
    for r in rows:
        if np.isfinite(r["E"]):
            Er[r["n"], r["m"]] = r["E"] / N_OBS * 100.0
    return Er, mmax, nmax


def log_range(rows):
    """Colour limits ``(vmin, vmax)`` for the ``log10`` mean error (%).

    The window starts at the smallest finite error and spans ``DECADES``
    decades; larger (divergent) errors saturate at the top of the scale.
    """
    vals = [np.log10(r["E"] / N_OBS * 100.0) for r in rows
            if np.isfinite(r["E"]) and r["E"] > 0]
    vmin = float(min(vals))
    return vmin, vmin + DECADES


def matrix_panel(ax, rows, vmin, vmax, marks = (), xmax = None):
    """Draw the ``E(m, n)`` matrix on ``ax`` (the axes are the two orders).

    The best pair is starred (sized to the grid cell) and each pair in ``marks``
    (other than the best) is ringed; returns the mappable for a shared colour
    bar.  ``xmax`` overrides the right x-limit (to crop saturated columns).
    """
    Er, mmax, nmax = _matrix_values(rows)
    Z = np.clip(np.log10(Er), vmin, vmax)
    pcm = ax.pcolormesh(np.arange(mmax + 2) - 0.5, np.arange(nmax + 2) - 0.5,
                        Z, cmap = "viridis", vmin = vmin, vmax = vmax, shading = "flat")
    # Admissible orders have m, n >= 2; crop the empty 0/1 columns and tick
    # every sixth order (2, 8, 14, 20, ...).
    xhi = xmax if xmax is not None else mmax + 0.5
    ax.set_xlim(1.5, xhi)
    ax.set_ylim(1.5, nmax + 0.5)
    ax.set_xticks(np.arange(2, xhi, 6))
    ax.set_yticks(np.arange(2, nmax + 0.5, 6))
    best = min((r for r in rows if np.isfinite(r["E"])), key = lambda r: r["E"])
    # Star sized to the grid cell (one data unit in x/y, in points); with a
    # fixed aspect this is the smaller dimension of the cell.
    p0 = ax.transData.transform((0.5, 0.5))
    ux = abs(ax.transData.transform((1.5, 0.5))[0] - p0[0])
    uy = abs(ax.transData.transform((0.5, 1.5))[1] - p0[1])
    ms = 0.9 * min(ux, uy) * 72.0 / ax.figure.dpi
    ax.plot(best["m"], best["n"], marker = "*", ms = ms,
            mfc = plt.cm.viridis(1.0), mec = "none")
    for (m, n) in marks:
        if (m, n) != (best["m"], best["n"]):
            ax.plot(m, n, marker = "o", ms = 9, mfc = "none", mec = "white", mew = 1.6)
    return pcm


def draw_heatmaps(raw, path = HEATMAP_PATH):
    """Error matrix ``E(m, n)`` over the admissible grid, one panel per config."""
    vmin, vmax = log_range([r for rows in raw.values() for r in rows])
    ncol = 3
    nrow = math.ceil(len(RUNLIST) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize = (11.0, 8.5), squeeze = False)
    pcm = None
    for ax, prefix in zip(axs.flat, RUNLIST):
        pcm = matrix_panel(ax, raw[prefix], vmin, vmax)
        b = min((r for r in raw[prefix] if np.isfinite(r["E"])),
                key = lambda r: r["E"])
        ax.set_title(f"{prefix}\nbest ({b['m']}, {b['n']}) "
                     f"{b['E'] / N_OBS * 100:.2f}%", fontsize = 11)
    for ax in axs.flat[len(RUNLIST):]:
        ax.axis("off")
    fig.subplots_adjust(left = 0.06, right = 0.90, top = 0.94, bottom = 0.07,
                        hspace = 0.60, wspace = 0.30)
    cax = fig.add_axes([0.915, 0.15, 0.015, 0.7])
    fig.colorbar(pcm, cax = cax,
                 label = r"$\lg$ mean relative error (\%)")
    ensure_dir(FIG_DIR)
    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print("WROTE", path, flush = True)


def _to_jsonable(raw):
    """Replace non-finite ``E`` (infeasible) with JSON ``null``."""
    out = {}
    for p, rows in raw.items():
        out[p] = []
        for r in rows:
            r = dict(r)
            if not np.isfinite(r["E"]):
                r["E"] = None
            out[p].append(r)
    return out


def _from_jsonable(raw):
    """Restore JSON ``null`` back to ``float('inf')`` for the report logic."""
    for rows in raw.values():
        for r in rows:
            if r["E"] is None:
                r["E"] = float("inf")
    return raw


def main(rescan: bool = False):
    ensure_dir(OUT_DIR)
    if rescan or not os.path.exists(JSON_PATH):
        raw = {p: scan_config(p) for p in RUNLIST}
        print("scanned", len(RUNLIST), "configs", flush = True)
    else:
        with open(JSON_PATH) as f:
            raw = _from_jsonable(json.load(f))
        print("loaded", JSON_PATH, flush = True)
    with open(JSON_PATH, "w") as f:
        json.dump(_to_jsonable(raw), f, indent = 2)
    print("WROTE", JSON_PATH, flush = True)
    write_markdown(raw)
    draw_heatmaps(raw)


if __name__ == "__main__":
    main(rescan = "--rescan" in sys.argv)
