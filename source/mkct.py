# %%
"""MKCT driver: matrix correlations and dynamics when the matrix moments exist,
otherwise the scalar autocorrelation when only the scalar moments exist.

For each prefix the mode is chosen by ``resolve_mode``: the matrix GQME when
``moments.<method>.mat.npz`` holds any case (matrix, or both), otherwise the
scalar path when only ``moments.<method>.scl.npz`` holds any case.  With
neither, the mode falls back to matrix so the moment load raises naturally.
``-method`` selects the moment engine (default ``block_sp``).
"""
# 1. Requirements
import numpy as np
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from mkct_pade.mkct_solver import MKCT_solver
from qutils import Pauli, basis, qubit, get_expval_ABrho0
from pltools import parse_xlims
from fsutils import load_config, save_group, load_moments, moments_filename


# 2. Common configurations
## 2.1 Matrix path: basis operators
X, Y       = Pauli("x"), Pauli("y")
P_list     = [basis(2, 0, kind = "ketbra"),
              basis(2, 1, kind = "ketbra")]
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
BASIS      = ("00", "01", "10", "11")   # labels of basis_list, both axes of C_ij
## 2.2 Matrix path: initial system density matrices
rho0       = {"0": basis(2, 0, kind = "ketbra"),
              "x": qubit(theta = 2 * np.pi/3, kind = "ketbra")}
## 2.3 Matrix path: measured operator A and time-zero state Brho0  ->  <A(t) B(0)>
A          = {"pop": P_list, "+": Pauli("+"), "-": Pauli("-"),
              "corr": X,     "xorr": X}
Brho0      = {"pop": rho0["0"], "+": rho0["0"], "-": rho0["0"],
              "corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}
## 2.4 Solver settings: a shared time step and calculation-time factor, plus the
## per-projection engine kwargs.
DT = 1e-3
TF = 20
METHOD = "block_sp"    # moment engine read by default; -method overrides
MATRIX_SOLVE = dict(conv_domain = "time", pade_backend = "scipy", rtol = 1e-8)
SCALAR_SOLVE = dict(conv_domain = "frequency")


def load_and_solve(params, prefix, name, projection, tf, tfout, dt, method,
                   **solve_kwargs):
    """Load the ``projection`` moments for ``name`` and solve the MKCT GQME.

    ``tf`` is the calculation end (the solver runs through it so the result can
    settle) and ``tfout`` the output end; both are handed to ``solve_pade``,
    whose engine truncates the returned ``(t, C)`` to ``t <= tfout``.
    """
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(method, projection))[name]
    solver = MKCT_solver.init(moments, rescale = params["scale"])
    t, C = solver.solve_pade(
        tf           = tf,
        tfout        = tfout,
        dt           = dt,
        kernel_order = 1,
        pade_order   = (params["Pade_m"], params["Pade_n"]),
        **solve_kwargs,
    )
    return t, C


def resolve_mode(prefix: str, cases, method: str = METHOD) -> str:
    """Return ``"matrix"`` if any matrix moments exist, else ``"scalar"``.

    Both projections of ``method`` live in ``moments.<method>.mat.npz`` /
    ``moments.<method>.scl.npz`` keyed by case.  With neither projection
    present, return ``"matrix"`` so the moment load raises ``FileNotFoundError``.
    """
    dirname = "./output/data/" + prefix
    for projection in ("matrix", "scalar"):
        path = dirname + "/" + moments_filename(method, projection)
        if os.path.exists(path):
            with np.load(path) as f:
                if any(c in f.files for c in cases):
                    return projection
    return "matrix"


def run(prefix: str, names: list, params: dict, T: float, projection: str,
        method: str = METHOD):
    """Solve each case and save its observables in the per-prefix group files.

    Both projections save the autocorrelation in ``corr_mkct.npz``; the matrix
    projection additionally saves the populations, the two coherences, the
    cross-correlation, and the full basis correlation matrix in ``pop_mkct.npz``,
    ``cohe_mkct.npz``, ``xorr_mkct.npz`` and ``corrmat_mkct.npz``.  Each file
    holds one ``(t, y)`` pair per case under the case name, so every case keeps
    its own time axis.
    """
    solve = MATRIX_SOLVE if projection == "matrix" else SCALAR_SOLVE
    corr, pop, cohe, xorr, cmat = {}, {}, {}, {}, {}
    for name in names:
        t, C = load_and_solve(params, prefix, name, projection,
                              TF * T, T, DT, method, **solve)
        # Auto correlation (scalar projection: C is the autocorrelation)
        C_mu = C
        if projection == "matrix":
            # Full basis correlation matrix C_ij(t) in the basis_list order
            cmat[name] = (t, C)
            # Populations: via autocorrelation C(t)
            P = np.zeros((len(t), 2), dtype = np.complex128)
            for i in range(2):
                P[:, i] = get_expval_ABrho0(C, A["pop"][i], Brho0["pop"],
                                            basis_list)
            pop[name] = (t, P.real)
            # Coherence: the two branches, stacked on the leading axis
            cohe[name] = (t, np.stack([
                get_expval_ABrho0(C, A["+"], Brho0["+"], basis_list),
                get_expval_ABrho0(C, A["-"], Brho0["-"], basis_list)]))
            # Auto correlation (Matrix projection)
            C_mu = get_expval_ABrho0(C, A["corr"], Brho0["corr"], basis_list)
            C_mu = C_mu / C_mu[0]
            # Cross correlation
            xorr[name] = (t, get_expval_ABrho0(C, A["xorr"], Brho0["xorr"],
                                               basis_list))
        corr[name] = (t, C_mu)
    d = "./output/data/" + prefix
    save_group(corr, d, "corr_mkct.npz", identifier = "⟨μ(t)μ(0)⟩",
               compress = True)
    if projection == "matrix":
        save_group(pop,  d, "pop_mkct.npz",  identifier = "P",
                   component = ("P0", "P1"), compress = True)
        save_group(cohe, d, "cohe_mkct.npz", identifier = "S",
                   branch = ("+", "-"), compress = True)
        save_group(xorr, d, "xorr_mkct.npz",
                   identifier = "⟨Sx(t)Sy(0)⟩", compress = True)
        save_group(cmat, d, "corrmat_mkct.npz",
                   identifier = r"$\mathcal{C}(t)$",
                   branch = BASIS, component = BASIS, compress = True)


def main(prefix: str, variants: np.array, method: str = METHOD):
    names  = list(variants)
    params = load_config(prefix)
    T      = parse_xlims(params["xlims"], reorder = True)[0][1]
    run(prefix, names, params, T, resolve_mode(prefix, names, method), method)


# Define the running demo list
VARIANTS = {
    "qhm": ("C3", "-", 1.5, 1.0),
    "qah": ("C0", ":", 1.5, 1.0),
    "chm": ("C4", "-", 1.8, 0.5),
    "cah": ("C2", ":", 1.8, 0.5),
}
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
    ap = argparse.ArgumentParser(description = "MKCT solver.")
    ap.add_argument("-method", type = str, default = METHOD,
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    args = ap.parse_args()
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS, method = args.method)

# %%
