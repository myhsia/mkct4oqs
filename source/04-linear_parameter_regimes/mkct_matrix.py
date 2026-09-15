# %%
import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from sharecfg import load_config
from mkct_pade_matrix.mkct_solver import MKCT_solver
from pade_mkct.runner import save_time
from matools import Pauli, basis, load_moments_mat, get_expval_ABrho0


# 2. Common Configurations
## 2.1 Basis operators
X, Y = Pauli("x"), Pauli("y")
S_plus, S_minus = 0.5 * (X + 1j * Y), 0.5 * (X - 1j * Y)
P_list     = [basis(2, 0, kind = "ketbra"),
              basis(2, 1, kind = "ketbra")]
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
## 2.2 Initial system density matrix
chi       = 0.5 * basis(2, 0, "ket") + np.sqrt(3)/2 * basis(2, 1, "ket")
rho0      = basis(2, 0, kind = "ketbra")
rho0_xorr = chi @ chi.conj().T
## 2.3 Measured operator A and time-zero state B*rho0  ->  <A(t) B(0)>
A     = {"pop": P_list, "cohe": S_plus, "cohem": S_minus,
         "corr": X,     "xorr": X}
Brho0 = {"pop": rho0, "cohe": rho0, "cohem": rho0,
         "corr": X @ rho0, "xorr": Y @ rho0_xorr}


def main(prefix: str, variants: np.array):
    names = list(variants)
    # 2. Loading parameters and data
    params    = load_config(prefix)
    pade_m    = params["Pade_m"]
    pade_n    = params["Pade_n"]
    rescale   = params["scale"]
    raw_xlims = params["xlims"]
    xlims     = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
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
        cohe["+"] = get_expval_ABrho0(Ct, A["cohe"],  Brho0["cohe"],
                                      basis_list)
        cohe["-"] = get_expval_ABrho0(Ct, A["cohem"], Brho0["cohem"],
                                      basis_list)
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
    "40-base_line",
    "41-slow_system",
    "42-no_bias",
    "43-weak_tunneling",
    "44-strong_tunneling",
    "45-fast_bath",
    "46-slow_bath",
    "47-lowT",
    "48-highT",
    "49-weak_coupling",
    "4X-strong_coupling",
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS)

# %%
