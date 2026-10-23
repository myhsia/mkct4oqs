# %%
"""Pade-order scan driver: score every admissible (m, n) for QHM against HEOM.

For each prefix in ``RUNLIST`` the scan reconstructs the quantum-harmonic
observables at every Pade order and scores them against the HEOM reference:
the real parts of the two populations and of the auto-/cross-correlation
functions, plus the imaginary parts of the latter two.  The core lives in
``library/mre.py``; the run list, the operator tables, the solver
settings and the output paths are kept explicit here.

Writes ``output/pade_scan.md`` (ranked pairs above ``MAX_ERR_PCT``) and
``output/pade_scan_results.json`` (every pair, infeasible ones as null).
"""
# 1. Requirements
import numpy as np
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
import mre as core
from qutils import Pauli, basis, qubit


# 2. Common configurations
## 2.1 Metric normaliser and display cutoff
N_OBS       = 6                 # Re P0, Re P1, Re C_xx, Re C_xy, Im C_xx, Im C_xy
MAX_ERR_PCT = 1e3               # omit markdown rows above this mean error (%)
## 2.2 Basis operators and the initial system density matrix
X, Y       = Pauli("x"), Pauli("y")
P_list     = [basis(2, 0, kind = "ketbra"),
              basis(2, 1, kind = "ketbra")]
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
rho0  = {"0": basis(2, 0, kind = "ketbra"),
         "x": qubit(theta = 2 * np.pi/3, kind = "ketbra")}
## 2.3 Measured operator A and time-zero state Brho0  ->  <A(t) B(0)>
A     = {"pop": P_list, "+": Pauli("+"), "-": Pauli("-"),
         "corr": X,     "xorr": X}
Brho0 = {"pop": rho0["0"], "+": rho0["0"], "-": rho0["0"],
         "corr": X @ rho0["0"], "xorr": Y @ rho0["x"]}
OBSERVABLES = dict(A = A, Brho0 = Brho0, basis_list = basis_list)
## 2.4 Solver settings and output paths
DT    = 1e-2                    # output time step
TF    = 20                      # solve to TF * tfout so the result settles
SOLVE = dict(conv_domain = "time", pade_backend = "scipy", rtol = 1e-8)
JSON  = "./output/pade_scan_results.json"
MD    = "./output/pade_scan.md"


def main(rescan = False, method = "block_sp"):
    core.run(RUNLIST, OBSERVABLES, JSON, MD,
             n_obs = N_OBS, max_pct = MAX_ERR_PCT, rescan = rescan,
             dt = DT, tf_factor = TF, solve = SOLVE, method = method)


# Define the running demo list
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
    ap = argparse.ArgumentParser(description = "Pade-order scan (QHM vs HEOM).")
    ap.add_argument("--rescan", action = "store_true",
                    help = "rescan instead of reusing the JSON cache")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    args = ap.parse_args()
    main(rescan = args.rescan, method = args.method)

# %%
