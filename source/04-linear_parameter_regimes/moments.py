# %%
# 1. Requirements
import mpmath as mp
mp.dps = 31
import numpy as np
import yaml, os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from models import spin_boson
from matools import Pauli, basis
from symb_moments.poly_moments import poly_moments, parse_coeffs
from symb_moments.expval_bath_poly import expval_BathPoly
from symb_moments.memory import memory_cache


## 2. Arguments for joblib
parser = argparse.ArgumentParser(
    description = "Parse command-line arguments for job settings.")
# Define expected arguments
parser.add_argument("-njobs", type = int, default = -1,
                    help = "Number of jobs to run in parallel")
parser.add_argument("-inner_max_num_threads", type = int, default = 1,
                    help = "Max number of threads per job")
args = parser.parse_args()
njobs = args.njobs
inner_max_num_threads = args.inner_max_num_threads


# 3. Common Configurations
## 3.1 Basis operators: single
A_mono = Pauli("x")
## 3.2 Basis operators: spans the entire 2x2 space
A_list = np.zeros((4, 2, 2), dtype = np.float64)
A_list[0, 0, 0] = 1
A_list[1, 0, 1] = 1
A_list[2, 1, 0] = 1
A_list[3, 1, 1] = 1
n = A_list.shape[0]
## 3.3 Initial system density matrix: single
# This basically assmues the initial time density matrix is ρ = σ_0 ⊗ ρ_B
# σ_0 is the initial system density matrix and ρ_B is the bath density matrix
sigma_0_mono = basis(2, 0, kind = "ketbra")
## 3.4 Initial system density matrix: spans the entire 2x2 space
sigma_0_list = np.einsum('iyk,jxk->ijxy', A_list, A_list.conj())


def main(prefix: str):
    # 4. Parameter & Model
    ## 4.1 Loading parameters from YAML
    with open(os.path.join("./config/", prefix + ".yaml"), "r") as f:
        params        = yaml.safe_load(f)
        linear        = params["linear"]
        quadratic     = params["quadratic"]
        Nmax_Omega    = params["Pade_m"] + params["Pade_n"] + 2
        Nmax_auxOmega = params["Nmax_auxOmega"]
        rescale       = params["scale"]
        lambd         = params["lambd"]
        _eta          = params["eta"]
        theta_B       = params["theta_B"]
        wB            = params["wB"]
        wC            = params["wC"]
        Omega         = params["Omega"]
        ws            = params["ws"]
        beta          = params["beta"]
        anharmon      = float(params["anharmon"] * mp.sqrt(7/6))
    ## 4.2 Rescale the parameters to avoid numerical issues
    beta /= rescale
    wC, Omega, ws, _eta, wB, anharmon = [x * rescale \
                               for x in [wC, Omega, ws, _eta, wB, anharmon]]
    ## 4.3 System Hamiltonian, Interaction Operator, and Coupling Coefficients
    Hs, V = spin_boson(
        model = "QSBM" if quadratic else "LSBM",
        ws    = ws, Omega = Omega, nohalf = True)
    #### a. Linear coupling
    ####    In the convention of this file, `poly_coeffs` are dimensionless
    #### b. Quadratic coupling
    ####    Parameters adapted from https://doi.org/10.1063/5.0134700.
    # In the convention of this file, poly_coeffs has the dimension of energy,
    # hence the J(w) will have the dimension of 1/[w], so we rescaled it here.
    alp0          = _eta * theta_B**2
    alp1          = -(2.0 * _eta * wB)**0.5 * theta_B**2
    alp2          = 0.5 * wB * (theta_B**2 - 1.0)
    poly_coeffs   = parse_coeffs([alp2, alp1, alp0],
                                 linear = linear, quadratic = quadratic)
    # 4.4 Spectral Density and Memory Cache
    def J_mp(w):
        return 2.0   * lambd * w * mp.exp(-w / wC)
    def J_mp(w):
        return np.pi * lambd * w * mp.exp(-w / wC) / wC
    theta, eta, expval_BathPoly_wrapper = memory_cache(
        J_mp            = J_mp,
        rescale         = rescale,
        beta            = beta,
        expval_BathPoly = expval_BathPoly,
        quadratic       = quadratic,
        cache_dir       = "./output/cache/" + prefix,
    )


    # 5. Calculation Cases
    cases = [
        # (True,  0.0,      A_mono, sigma_0_mono, "scalar"),
        # (True,  anharmon, A_mono, sigma_0_mono, "scalar"),
        # (False, 0.0,      A_mono, sigma_0_mono, "scalar"),
        # (False, anharmon, A_mono, sigma_0_mono, "scalar"),
        (True,  0.0,      A_list, sigma_0_list, "matrix"),
        (True,  anharmon, A_list, sigma_0_list, "matrix"),
        (False, 0.0,      A_list, sigma_0_list, "matrix"),
        (False, anharmon, A_list, sigma_0_list, "matrix"),
    ]
    for _quantum, _anharmon, _A, _sigma_0, _projection in cases:
        poly_moments(
            poly_coeffs,
            Nmax_Omega, Nmax_auxOmega,
            Hs, V, _A, _sigma_0,
            lambda n: theta(n),
            lambda n: eta(n, quantum = _quantum),
            lambda bp_str: expval_BathPoly_wrapper(bp_str, quantum = _quantum),
            njobs = njobs, innermax = inner_max_num_threads,
            quantum = _quantum, anharmon = _anharmon, beta = beta,
            projection = _projection,
            dir = "./output/moments/" + prefix)


# Define the running demo list
RUNLIST = [
    "40-base_line",
    "41-slow_system",
    "42-no_bias",
    "43-fast_bath",
    "44-slow_bath",
    "45-lowT",
    "46-highT",
    "47-weak_coupling",
    "48-strong_coupling"
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix)

# %%
