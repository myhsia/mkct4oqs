# %%
# 1. Requirements
import mpmath as mp
mp.dps = 31
import numpy as np
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import load_config, ensure_dir
from qutils import spin_boson, Pauli, basis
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
basis_mono = Pauli("x")
## 3.2 Basis operators: spans the entire 2x2 space
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
## 3.3 Initial system density matrix: single
# This basically assmues the initial time density matrix is ρ = σ_0 ⊗ ρ_B
# σ_0 is the initial system density matrix and ρ_B is the bath density matrix
sigma_0_mono = basis(2, 0, kind = "ketbra")
## 3.4 Initial system density matrix: spans the entire 2x2 space
sigma_0_list = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)


def main(prefix: str):
    # 4. Parameter & Model
    ## 4.1 Loading parameters from YAML
    params        = load_config(prefix)
    linear        = params["linear"]
    quadratic     = params["quadratic"]
    Nmax_Omega    = params["Pade_m"] + params["Pade_n"] + 2
    Nmax_auxOmega = params["Nmax_auxOmega"]
    rescale       = params["scale"]
    lambd         = params["lambd"]
    theta_B       = params["theta_B"]
    wB            = params["wB"]
    wC            = params["wC"]
    Omega         = params["Omega"]
    ws            = params["ws"]
    beta          = params["beta"]
    anharmon      = float(params["anharmon"] * mp.sqrt(7/6))
    ## 4.2 Rescale the parameters to avoid numerical issues
    beta /= rescale
    wC, Omega, ws, lambd, wB, anharmon = [x * rescale \
                                for x in [wC, Omega, ws, lambd, wB, anharmon]]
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
    alp0          = lambd * theta_B**2
    alp1          = -(2.0 * lambd * wB)**0.5 * theta_B**2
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
        # (True,  0.0,      basis_mono, sigma_0_mono, "scalar"),
        # (True,  anharmon, basis_mono, sigma_0_mono, "scalar"),
        # (False, 0.0,      basis_mono, sigma_0_mono, "scalar"),
        # (False, anharmon, basis_mono, sigma_0_mono, "scalar"),
        (True,  0.0,      basis_list, sigma_0_list, "matrix"),
        (True,  anharmon, basis_list, sigma_0_list, "matrix"),
        (False, 0.0,      basis_list, sigma_0_list, "matrix"),
        (False, anharmon, basis_list, sigma_0_list, "matrix"),
    ]
    for _quantum, _anharmon, _A, _sigma_0, _projection in cases:
        poly_moments(
            poly_coeffs,
            Nmax_Omega, Nmax_auxOmega,
            Hs, V, _A, _sigma_0,
            lambda n, fa = 0, fb = 0: theta(n, fa, fb),
            lambda n, fa = 0, fb = 0: eta(n, quantum = _quantum,
                                          fa = fa, fb = fb),
            lambda bp_str: expval_BathPoly_wrapper(bp_str, quantum = _quantum),
            njobs = njobs, innermax = inner_max_num_threads,
            quantum = _quantum, anharmon = _anharmon, beta = beta,
            projection = _projection,
            dir = "./output/moments/" + prefix)


    # 6. Bath kernels (already evaluated incidentally above; kept for reference
    #    and plotting). Only the range used by the moment hierarchy is stored.
    ns       = np.arange(Nmax_Omega)
    theta_k  = np.array([theta(n, 0, 0) for n in ns])
    etaq_k   = np.array([eta(n, quantum = True,  fa = 0, fb = 0) for n in ns])
    etaq01_k = np.array([eta(n, quantum = True,  fa = 0, fb = 1) if n >= 1 else np.nan
                         for n in ns])
    etac_k   = np.array([eta(n, quantum = False, fa = 0, fb = 0) for n in ns])
    outdir = "./output/data/" + prefix
    ensure_dir(outdir)
    np.savez(outdir + "/bathker.npz", n = ns, theta = theta_k,
             eta_q = etaq_k, eta_q_01 = etaq01_k, eta_c = etac_k)


# Define the running demo list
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
        main(prefix = prefix)

# %%
