"""Pade-order scan for MKCT: score every admissible (m, n) for QHM vs HEOM.

For each config, scan all Pade orders (m, n) with m, n >= 2 and m + n <= N - 2
(N = number of moments), reconstruct the QHM observables with
``MKCT_solver.solve_pade``, and score them against the HEOM reference with the
relative L2 error

    E(m, n) = sum_obs || y_obs - y'_obs ||_2 / || y_obs ||_2

over ``obs = {population, cohe+, cohe-, C_mu, C_x}`` on the full ``[0, tf]``
grid.  The script ranks the pairs and writes a markdown table (under
``./output``) of the ``K_TOP`` smallest-error pairs per config, reporting the
mean relative error ``(E / N_OBS) * 100 %``.

Run from anywhere::

    python source/library/mkct_pade_matrix/pade_scan.py            # scan (or reuse cache)
    python source/library/mkct_pade_matrix/pade_scan.py --rescan   # force a fresh scan
"""

import contextlib, io, json, os, sys, time
import numpy as np

SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(SOURCE_DIR, "library"))

from qutils import Pauli, basis, qubit, get_expval_ABrho0          # noqa: E402
from fsutils import load_config, load_npz, load_moments_mat, ensure_dir, moments_filename  # noqa: E402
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
K_TOP = 20           # how many smallest-error pairs to report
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


def _rnorm(y):
    return float(np.sqrt(np.sum(np.abs(y) ** 2)))


def _interp(yh, th, t):
    x = np.linspace(0, 1, len(t))
    xh = np.linspace(0, 1, len(th))
    return np.interp(x, xh, yh.real) + 1j * np.interp(x, xh, yh.imag)


def scan_config(prefix):
    """Return ``[{'m','n','Nmax','E'}]`` over all admissible Pade orders."""
    params = load_config(prefix)
    rescale = params["scale"]
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    mom = load_moments_mat(os.path.join(SOURCE_DIR, "output", "moments",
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


def _fmt(r):
    return f"N{r['Nmax']} = ({r['m']}, {r['n']}) + 2: {r['E'] / N_OBS * 100:.4g}%"


def write_markdown(raw, k = K_TOP, path = MD_PATH):
    header = ["config"] + [f"#{i + 1}" for i in range(k)]
    lines = [
        "# Pade-order scan (QHM vs HEOM)", "",
        "Error metric: `E = sum_obs ||y_obs - y'_obs||_2 / ||y_obs||_2` over the "
        "full `[0, tf]` (complex), QHM vs HEOM; tabulated as the **mean relative "
        "error** `(E/5)*100%` (obs: population, cohe+, cohe-, C_mu, C_x).",
        f"Each row lists the **{k} smallest-error** valid pairs, ordered by error "
        "from **largest (#1) to smallest (#k)**.",
        "`Nmax = m + n + 2`; pairs `m, n >= 2`; infeasible (singular) pairs "
        "excluded.", "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for prefix in RUNLIST:
        feas = sorted([r for r in raw[prefix] if np.isfinite(r["E"])],
                      key = lambda r: r["E"])[:k]
        cells = [_fmt(r) for r in reversed(feas)]
        lines.append("| " + prefix + " | " + " | ".join(cells) + " |")
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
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


if __name__ == "__main__":
    main(rescan = "--rescan" in sys.argv)
