"""Pade-order scan for MKCT: score every admissible (m, n) for QHM vs HEOM.

For each config, scan all Pade orders (m, n) with m, n >= 2 and m + n <= N - 2
(N = number of moments), reconstruct the QHM observables with
``MKCT_solver.solve_pade``, and score them against the HEOM reference with the
relative L2 error

    E(m, n) = sum_obs || y_obs - y'_obs ||_2 / || y_obs ||_2

over six observables on the full ``[0, tf]`` grid: the real parts of the two
populations and of the auto-/cross-correlation functions, and the imaginary
parts of the latter two, i.e. ``{Re P0, Re P1, Re C_xx, Re C_xy, Im C_xx,
Im C_xy}``.  Every pair is ranked, and the script writes

    output/pade_scan_results.json   all pairs (infeasible pairs as ``null``),
                                    each row carrying its metric window ``tf``
    output/pade_scan.md             the worst-to-best ranking per config, above
                                    ``MAX_ERR_PCT`` (the JSON keeps all pairs)

reporting the mean relative error ``(E / N_OBS) * 100 %``.

Run from anywhere::

    python source/library/mkct_pade/pade_scan.py            # scan (or reuse cache)
    python source/library/mkct_pade/pade_scan.py --rescan   # force a fresh scan
"""

import contextlib, io, json, os, sys, time, warnings
import numpy as np
import matplotlib.pyplot as plt

SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(SOURCE_DIR, "library"))

from qutils import Pauli, basis, qubit, get_expval_ABrho0          # noqa: E402
from fsutils import load_config, load_npz, load_moments, ensure_dir, moments_filename  # noqa: E402
from pltools import parse_xlims                                    # noqa: E402
from mkct_pade.mkct_solver import MKCT_solver               # noqa: E402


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

N_OBS = 6            # Re P0, Re P1, Re C_xx, Re C_xy, Im C_xx, Im C_xy
MAX_ERR_PCT = 1e3    # omit markdown rows whose mean relative error exceeds this (%)
DECADES = 3.0        # colour-bar span (decades of the mean relative error)
OUT_DIR = os.path.join(SOURCE_DIR, "output")
MD_PATH = os.path.join(OUT_DIR, "pade_scan.md")
JSON_PATH = os.path.join(OUT_DIR, "pade_scan_results.json")

X, Y = Pauli("x"), Pauli("y")
P_list = [basis(2, 0, kind = "ketbra"), basis(2, 1, kind = "ketbra")]
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
rho0 = {"0": basis(2, 0, kind = "ketbra"),
        "x": qubit(theta = 2 * np.pi / 3, kind = "ketbra")}
A = {"pop": P_list, "+": Pauli("+"), "-": Pauli("-"), "corr": X, "xorr": X}
Brho0 = {"pop": rho0["0"], "+": rho0["0"], "-": rho0["0"],
         "corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}


def pade_key(m, n):
    """Group-file key of the Padé order ``(m, n)``, e.g. ``"2/3"``."""
    return f"{m}/{n}"


def _rnorm(y):
    return float(np.sqrt(np.sum(np.abs(y) ** 2)))


def _rel(a, b):
    """Relative ``L2`` error ``||a - b||_2 / ||b||_2`` (0 if ``b`` vanishes)."""
    den = _rnorm(b)
    return _rnorm(a - b) / den if den > 0 else 0.0


def _interp(yh, th, t):
    """Resample the HEOM reference ``yh(th)`` onto the MKCT times ``t``."""
    return np.interp(t, th, yh.real) + 1j * np.interp(t, th, yh.imag)


def scan_config(prefix):
    """Return ``[{'m','n','Nmax','E'}]`` over all admissible Pade orders."""
    params = load_config(prefix)
    rescale = params["scale"]
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    mom = load_moments(os.path.join(SOURCE_DIR, "output", "data",
                                    prefix, moments_filename("matrix")))["qhm"]
    N = mom.shape[0]
    Mmax = N - 2
    d = os.path.join(SOURCE_DIR, "output", "data", prefix) + os.sep
    th, ph = load_npz(d + "pop_heom.npz")
    _, Cmuh = load_npz(d + "corr_heom.npz")
    _, Cxh = load_npz(d + "xorr_heom.npz")
    if th[-1] > tf * (1.0 + 1e-6):
        warnings.warn(
            f"[{prefix}] HEOM reference reaches t={th[-1]:g} but the metric "
            f"window is [0, {tf:g}] (config xlims); the extra range is ignored.",
            stacklevel = 2)
    # Keep only the calculation window: numerator and denominator both use it.
    win = th <= tf * (1.0 + 1e-9)
    thw, phw, Cmw, Cxw = th[win], ph[win], Cmuh[win], Cxh[win]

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
                Cmu = get_expval_ABrho0(Ct, A["corr"], Brho0["corr"], basis_list)
                Cmu = Cmu / Cmu[0]
                Cx = get_expval_ABrho0(Ct, A["xorr"], Brho0["xorr"], basis_list)
                phi = np.stack([np.interp(t, thw, phw[:, i]) for i in range(2)], axis = 1)
                Cmu_i = _interp(Cmw, thw, t)
                Cx_i = _interp(Cxw, thw, t)
                E = (_rel(pop[:, 0].real, phi[:, 0])
                     + _rel(pop[:, 1].real, phi[:, 1])
                     + _rel(Cmu.real, Cmu_i.real)
                     + _rel(Cx.real, Cx_i.real)
                     + _rel(Cmu.imag, Cmu_i.imag)
                     + _rel(Cx.imag, Cx_i.imag))
                E = float(E)
                if not np.isfinite(E):
                    E = np.inf
            except Exception:
                E = np.inf
            res.append({"m": m, "n": n, "Nmax": m + n + 2, "E": E,
                        "tf": float(tf)})
    feas = sorted([r for r in res if np.isfinite(r["E"])], key = lambda r: r["E"])
    print(f"[{prefix}] N={N} pairs={len(res)} feasible={len(feas)} "
          f"time={time.time()-t0:.0f}s argmin=({feas[0]['m']},{feas[0]['n']}) "
          f"N{feas[0]['Nmax']} E={feas[0]['E']:.4e}", flush = True)
    return res


def write_markdown(raw, path = MD_PATH):
    """Worst-to-best ranking of the feasible pairs, above the error cutoff."""
    lines = [
        "# Pade-order scan (QHM vs HEOM)", "",
        "Error metric: `E = sum_obs ||y_obs - y'_obs||_2 / ||y_obs||_2` over the "
        "full `[0, tf]` (the config's window from `xlims`, listed per config), "
        "QHM vs HEOM; the tables report the **mean relative "
        f"error** `(E/{N_OBS})*100%` over the six observables (the real parts of "
        "P0, P1, C_xx, C_xy and the imaginary parts of C_xx, C_xy).",
        "`Nmax = m + n + 2`; pairs satisfy `m, n >= 2` and singular/infeasible "
        f"pairs are excluded. Pairs with a mean error above `{MAX_ERR_PCT:g}%` are "
        "omitted from the tables (the JSON keeps them); each config lists the "
        "remaining pairs ordered from **largest (#1)** to **smallest** error.", "",
        "| config | best (m, n) | Nmax | mean error (%) | tf | feasible pairs |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for prefix in RUNLIST:
        feas = sorted([r for r in raw[prefix] if np.isfinite(r["E"])],
                      key = lambda r: r["E"])
        b = feas[0]
        lines.append(f"| {prefix} | ({b['m']}, {b['n']}) | {b['Nmax']} | "
                     f"{b['E'] / N_OBS * 100:.4g} | {b['tf']:g} | {len(feas)} |")
    for prefix in RUNLIST:
        feas = sorted([r for r in raw[prefix] if np.isfinite(r["E"])],
                      key = lambda r: r["E"])
        shown = [r for r in feas if r["E"] / N_OBS * 100 <= MAX_ERR_PCT]
        lines += ["", f"## {prefix} ({len(shown)} of {len(feas)} shown)", "",
                  "| # | m | n | Nmax | mean error (%) |",
                  "|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(reversed(shown), start = 1):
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
    # Admissible orders have m, n >= 2; crop the empty 0/1 columns and mark
    # only the end orders (2 and the maximum).
    xhi = xmax if xmax is not None else mmax + 0.5
    ax.set_xlim(1.5, xhi)
    ax.set_ylim(1.5, nmax + 0.5)
    ax.set_xticks([2, xhi - 0.5])
    ax.set_yticks([2, nmax])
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


if __name__ == "__main__":
    main(rescan = "--rescan" in sys.argv)
