#!/usr/bin/env python
"""Block-sparse moments: scalar and tensorial, the four cases.

Model: two-level system, coupling ``H_SB = V (a0 + a1 q + ...)`` (linear by
default), Drude spectral density ``J(w) = 2 lambd w exp(-w / wC)``.  Computes
``Omega_1 .. Omega_Nmax`` with ``./library/block_sparse`` (a block-sparse
Liouvillian: Wick expectation values plus a global scipy CSR matrix for
``x <- L x``).

Like ``moments.py`` it runs the four cases (quantum/classical x harmonic/
anharmonic, i.e. qhm/qah/chm/cah) for both projections: the scalar cases use
``basis_mono``/``sigma_0_mono`` and the tensorial cases the four matrix units
``E_ij`` (``block_moments`` infers the projection from the shape).  For each
prefix the moments go to
``output/moments/<prefix>/moments_<case>.{scl,mat}.npz`` (the canonical fsutils
schema); validate with ``python check.py``.

Usage:
    python run.py [--nmax N] [--depth K]
"""
# %%
# 1. Requirements
import mpmath as mp
mp.dps = 31
import numpy as np
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import load_config
from qutils import Pauli, basis, parse_coeffs
from symb_moments.memory import memory_cache
from block_sparse.expval_bath_poly import expval_BathPoly
from block_sparse.block_moments import block_moments


## 2. Arguments
parser = argparse.ArgumentParser(description = "Block-sparse moments.")
parser.add_argument("--nmax", type = int, default = None,
                    help = "number of moments (default: params['Nmax_Omega'])")
parser.add_argument("--depth", type = int, default = None,
                    help = "bath-string truncation K_max "
                         "(default: params['depth'] or deg*Nmax_Omega)")
args = parser.parse_args()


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
    params      = load_config(prefix)
    linear      = params["linear"]
    quadratic   = params["quadratic"]
    Nmax_Omega  = args.nmax if args.nmax is not None else params["Nmax_Omega"]
    rescale     = params["scale"]
    lambd       = params["lambd"]
    theta_B     = params["theta_B"]
    wB          = params["wB"]
    wC          = params["wC"]
    Delta       = params["Delta"]
    epsilon     = params["epsilon"]
    beta        = params["beta"]
    anharmon    = float(params["anharmon"] * mp.sqrt(7/6))
    ## 4.2 Rescale the parameters to avoid numerical issues
    ##     The Drude density has no 1/wC prefactor that would cancel a lambd
    ##     rescale (unlike ohmic_J), so lambd stays physical.
    beta /= rescale
    wC, Delta, epsilon, wB, anharmon = [x * rescale \
                                for x in [wC, Delta, epsilon, wB, anharmon]]
    ## 4.3 System Hamiltonian, Interaction Operator, and Coupling Coefficients
    Hs = epsilon / 2 * Pauli("z") + Delta / 2 * Pauli("x")
    V  = Pauli("z") / 2
    #### a. Linear coupling
    ####    In the convention of this file, `poly_coeffs` are dimensionless
    #### b. Quadratic coupling
    ####    Parameters adapted from https://doi.org/10.1063/5.0134700.
    alp0          = lambd * theta_B**2
    alp1          = -(2.0 * lambd * wB)**0.5 * theta_B**2
    alp2          = 0.5 * wB * (theta_B**2 - 1.0)
    poly_coeffs   = parse_coeffs([alp2, alp1, alp0],
                                 linear = linear, quadratic = quadratic)
    ## 4.4 Spectral Density and Memory Cache
    theta, eta, expval_BathPoly_wrapper = memory_cache(
        J_mp            = lambda w: 2 * lambd * w * mp.exp(-w / wC),
        rescale         = rescale,
        beta            = beta,
        expval_BathPoly = expval_BathPoly,
        quadratic       = False,
        cache_dir       = "./output/cache/" + prefix,
    )

    # 5. Calculation Cases
    deg = len(poly_coeffs) - 1
    # precedence: CLI --depth  >  params['depth']  >  deg*Nmax_Omega
    kmax = (args.depth if args.depth is not None
            else params.get("depth", deg * Nmax_Omega))
    # The projection mode is inferred from the shapes of _A and _sigma_0.
    cases = [
        (True,  0.0,      basis_mono, sigma_0_mono),
        (True,  anharmon, basis_mono, sigma_0_mono),
        (False, 0.0,      basis_mono, sigma_0_mono),
        (False, anharmon, basis_mono, sigma_0_mono),
        (True,  0.0,      basis_list, sigma_0_list),
        (True,  anharmon, basis_list, sigma_0_list),
        (False, 0.0,      basis_list, sigma_0_list),
        (False, anharmon, basis_list, sigma_0_list),
    ]
    for _quantum, _anharmon, _A, _sigma_0 in cases:
        block_moments(
            poly_coeffs,
            Nmax_Omega,
            Hs, V, _A, _sigma_0,
            lambda n, fa = 0, fb = 0: theta(n, fa, fb),
            lambda n, fa = 0, fb = 0: eta(n, quantum = _quantum,
                                          fa = fa, fb = fb),
            lambda bp_str: expval_BathPoly_wrapper(bp_str, quantum = _quantum),
            quantum = _quantum, anharmon = _anharmon, beta = beta,
            dir = "./output/moments/" + prefix,
            K_max = kmax)


# 6. Running list
RUNLIST = [
    "scalar",
    "tensorial",
]

if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix)

# %%
