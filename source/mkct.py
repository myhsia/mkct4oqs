# %%
"""MKCT driver: matrix correlations and dynamics when the matrix moments exist,
otherwise the scalar autocorrelation when only the scalar moments exist.

For each prefix the mode is chosen by ``resolve_mode``: the matrix GQME when
``moments_<case>.mat.npz`` exists for any case (matrix, or both), otherwise the
scalar path when only ``moments_<case>.scl.npz`` exists.  With neither, the mode
falls back to matrix so the moment load raises naturally.
"""
# 1. Requirements
import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from mkct_pade_matrix.mkct_solver import MKCT_solver
from qutils import Pauli, basis, qubit, get_expval_ABrho0
from pltools import parse_xlims
from fsutils import load_config, save_time, load_moments, moments_filename


# 2. Common configurations
## 2.1 Matrix path: basis operators
X, Y       = Pauli("x"), Pauli("y")
P_list     = [basis(2, 0, kind = "ketbra"),
              basis(2, 1, kind = "ketbra")]
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
## 2.2 Matrix path: initial system density matrices
rho0  = {"0": basis(2, 0, kind = "ketbra"),
         "x": qubit(theta = 2 * np.pi/3, kind = "ketbra")}
## 2.3 Matrix path: measured operator A and time-zero state Brho0  ->  <A(t) B(0)>
A     = {"pop": P_list, "+": Pauli("+"), "-": Pauli("-"),
         "corr": X,     "xorr": X}
Brho0 = {"pop": rho0["0"], "+": rho0["0"], "-": rho0["0"],
         "corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}
## 2.4 Solver settings: a shared time step and calculation-time factor, plus the
## per-projection engine kwargs.
DT = 1e-3
TF = 20
MATRIX_SOLVE = dict(conv_domain = "time", pade_backend = "scipy", rtol = 1e-8)
SCALAR_SOLVE = dict(conv_domain = "frequency")


def load_and_solve(params, prefix, name, projection, tf, tfout, dt, **solve_kwargs):
    """Load the ``projection`` moments for ``name`` and solve the MKCT GQME.

    ``tf`` is the calculation end (the solver runs through it so the result can
    settle) and ``tfout`` the output end; both are handed to ``solve_pade``,
    whose engine truncates the returned ``(t, C)`` to ``t <= tfout``.
    """
    moments = load_moments("./output/moments/" + prefix + "/" +
                           moments_filename(name, projection))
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


def resolve_mode(prefix: str, cases) -> str:
    """Return ``"matrix"`` if any matrix moments exist, else ``"scalar"``.

    With neither projection present, return ``"matrix"`` so the moment load
    raises ``FileNotFoundError``.
    """
    dirname = "./output/moments/" + prefix
    if any(os.path.exists(dirname + "/" + moments_filename(c, "matrix"))
           for c in cases):
        return "matrix"
    if any(os.path.exists(dirname + "/" + moments_filename(c, "scalar"))
           for c in cases):
        return "scalar"
    return "matrix"


def run_matrix(prefix: str, variants: np.array):
    names  = list(variants)
    params = load_config(prefix)
    xlims  = parse_xlims(params["xlims"], reorder = True)
    T      = xlims[0][1]
    for name in names:
        t, Ct = load_and_solve(params, prefix, name, "matrix",
                               TF * T, T, DT, **MATRIX_SOLVE)
        # Populations: via autocorrelation C(t)
        pop = np.zeros((len(t), 2), dtype = np.complex128)
        for i in range(2):
            pop[:, i] = get_expval_ABrho0(Ct, A["pop"][i], Brho0["pop"],
                                          basis_list)
        # Coherence
        cohe = {}
        cohe["+"] = get_expval_ABrho0(Ct, A["+"], Brho0["+"], basis_list)
        cohe["-"] = get_expval_ABrho0(Ct, A["-"], Brho0["-"], basis_list)
        # Auto correlation
        C_mu = get_expval_ABrho0(Ct, A["corr"], Brho0["corr"], basis_list)
        C_mu /= C_mu[0]
        # Cross correlation
        C_x  = get_expval_ABrho0(Ct, A["xorr"], Brho0["xorr"], basis_list)
        # Save to npz
        save_time(t, pop.real,
                  "./output/data/" + prefix, "pop_" + name + ".npz",
                  identifier = "P", compress = True)
        save_time(t, cohe["+"],
                  "./output/data/" + prefix, "cohe_" + name + ".npz",
                  identifier = "S+", compress = True)
        save_time(t, cohe["-"],
                  "./output/data/" + prefix, "cohem_" + name + ".npz",
                  identifier = "S-", compress = True)
        save_time(t, C_mu,
                  "./output/data/" + prefix, "corr_" + name + ".npz",
                  identifier = "⟨μ(t)μ(0)⟩", compress = True)
        save_time(t, C_x,
                  "./output/data/" + prefix, "xorr_" + name + ".npz",
                  identifier = "⟨Sx(t)Sy(0)⟩", compress = True)


def run_scalar(prefix: str, variants: np.array):
    names  = list(variants)
    params = load_config(prefix)
    T      = parse_xlims(params["xlims"], reorder = True)[0][1]
    # Calculation and output: autocorrelation
    for name in names:
        t, C = load_and_solve(params, prefix, name, "scalar",
                              TF * T, T, DT, **SCALAR_SOLVE)
        save_time(t, C,
                  "./output/data/" + prefix, "Cμ_" + name + ".npz",
                  identifier = "⟨μ(t)μ(0)⟩", compress = True)


def main(prefix: str, variants: np.array):
    if resolve_mode(prefix, list(variants)) == "scalar":
        run_scalar(prefix, variants)
    else:
        run_matrix(prefix, variants)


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
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS)

# %%
