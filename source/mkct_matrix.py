# %%
import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from mkct_pade_matrix.mkct_solver import MKCT_solver
from fsutils import load_config, save_time, load_moments_mat
from pltools import parse_xlims
from qutils import Pauli, basis, qubit, get_expval_ABrho0


# 2. Common Configurations
## 2.1 Basis operators
X, Y       = Pauli("x"), Pauli("y")
P_list     = [basis(2, 0, kind = "ketbra"),
              basis(2, 1, kind = "ketbra")]
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
## 2.2 Initial system density matrices
rho0  = {"0": basis(2, 0, kind = "ketbra"),
         "x": qubit(theta = 2 * np.pi/3, kind = "ketbra")}
## 2.3 Measured operator A and time-zero state Brho0  ->  <A(t) B(0)>
A     = {"pop": P_list, "+": Pauli("+"), "-": Pauli("-"),
         "corr": X,     "xorr": X}
Brho0 = {"pop": rho0["0"], "+": rho0["0"], "-": rho0["0"],
         "corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}


def main(prefix: str, variants: np.array):
    names = list(variants)
    # 2. Loading parameters and data
    params    = load_config(prefix)
    pade_m    = params["Pade_m"]
    pade_n    = params["Pade_n"]
    rescale   = params["scale"]
    xlims     = parse_xlims(params["xlims"], reorder = True)
    dt        = 0.01
    # Parepare the solver
    # solve the MKCT equations and save
    for name in names:
        moments = load_moments_mat("./output/moments/" + prefix + "/" +
                                   "pop_moments_" + name + ".dat")
        solver = MKCT_solver.init(moments, rescale = rescale)
        t, Ct = solver.solve_pade(
            tf           = 20 * xlims[0][1],
            tfout        = xlims[0][1],
            dt           = dt,
            kernel_order = 1,
            pade_order   = (pade_m, pade_n),
            conv_domain  = 'time',
            pade_backend = 'scipy',
            rtol         = 1e-8
        )
        # Allocate the result for populations over time
        pop = np.zeros((len(t), 2), dtype = np.complex128)
        # Populations: via autocorrelation C(t)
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
        # Xing correlation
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
    "D-weak_tunneling",
    "E-strong_tunneling",
    "F-fast_bath",
    "G-slow_bath",
    "H-lowT",
    "I-highT",
    "J-weak_coupling",
    "K-strong_coupling",
    "L-linear_quad",
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS)

# %%
