#!/usr/bin/env python
"""Block-sparse moments: scalar and tensorial, the four cases.

Model: two-level system, coupling ``H_SB = V (a0 + a1 q + ...)`` (linear by
default), Drude spectral density.  Computes ``Omega_1 .. Omega_Nmax`` with
``./library/block_sparse`` (a block-sparse Liouvillian: Wick expectation values
plus a global scipy CSR matrix for ``x <- L x``).

Like ``moments.py`` it runs the four cases (quantum/classical x harmonic/
anharmonic, i.e. qhm/qah/chm/cah) for both projections: the scalar cases use
``basis_mono``/``sigma_0_mono`` and the tensorial cases the four matrix units
``E_ij`` (``block_moments`` infers the projection from the shape).  For each prefix the
moments go to ``output/moments/<prefix>/moments_<case>.{scl,mat}.npz`` (the
canonical fsutils schema); validate with ``python check.py``.

Usage:
    python run.py [--nmax N] [--depth K]
"""
import argparse
import os, sys, time

import mpmath as mp
mp.dps = 31
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import load_config                                 # noqa: E402
from qutils import Pauli, basis                                 # noqa: E402
from symb_moments.memory import memory_cache                    # noqa: E402
from block_sparse.expval_bath_poly import expval_BathPoly       # noqa: E402
from block_sparse.block_moments import block_moments            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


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
basis_mono = Pauli("x") / 2
## 3.2 Basis operators: spans the entire 2x2 space
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
## 3.3 Initial system density matrix: single
sigma_0_mono = basis(2, 0, kind = "ketbra")
## 3.4 Initial system density matrix: spans the entire 2x2 space
sigma_0_list = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)


def _case_tag(quantum, anharmon):
    return ("qah" if quantum and anharmon != 0 else "qhm" if quantum
            else "cah" if anharmon != 0 else "chm")


def main(prefix: str):
    # 4. Parameter & Model
    ## 4.1 Loading parameters from YAML
    params      = load_config(prefix, config_dir = os.path.join(HERE, "config"))
    rescale     = params["scale"]
    lambd       = params["lambd"]
    wD          = params["wD"]
    Delta       = params["Delta"]
    Omega       = params["Omega"]
    beta        = params["beta"]
    anharmon    = float(params["anharmon"] * mp.sqrt(7 / 6))
    ## 4.2 Rescale the parameters.  The Drude density has no 1/wC prefactor
    ##     that would cancel a lambd rescale (unlike ohmic_J), so lambd stays
    ##     physical.
    beta /= rescale
    wD, Delta, Omega, anharmon = [x * rescale for x in [wD, Delta, Omega, anharmon]]
    ## 4.3 System Hamiltonian and interaction operator
    Hs = Delta / 2 * Pauli("z") + Omega / 2 * Pauli("x")
    V  = Pauli("z") / 2
    ## 4.4 Spectral density and memory cache
    theta, eta, expval_bath_poly_wrapper = memory_cache(
        J_mp            = lambda w: 2 * lambd * w * mp.exp(-w / wD),
        rescale         = rescale,
        beta            = beta,
        expval_BathPoly = expval_BathPoly,
        quadratic       = False,
        cache_dir       = os.path.join(HERE, "output", "cache", prefix),
    )

    # 5. Calculation Cases
    nmax        = args.nmax if args.nmax is not None else params["Nmax_Omega"]
    poly_coeffs = params.get("poly_coeffs", [1, 0])  # H_SB = V (a0 + a1 q + ...)
    deg         = len(poly_coeffs) - 1
    # precedence: CLI --depth  >  params['depth']  >  deg*Nmax_Omega
    kmax = (args.depth if args.depth is not None
            else params.get("depth", deg * nmax))
    outdir = os.path.join(HERE, "output", "moments", prefix)
    print(f"[{prefix}] K_max={kmax}, Nmax_Omega={nmax}, deg(poly)={deg}, "
          f"anharmon={anharmon:.4g} -> {outdir}")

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
        tag = _case_tag(_quantum, _anharmon)
        t0 = time.perf_counter()
        moments = block_moments(
            K_max = kmax, Nmax_Omega = nmax, Hs = Hs, V = V,
            A = _A, sigma_0 = _sigma_0,
            theta_func = theta, eta_func = eta,
            expval_func = lambda bp_str, _q = _quantum:
                expval_bath_poly_wrapper(bp_str, _q),
            poly_coeffs = poly_coeffs, dir = outdir,
            quantum = _quantum, anharmon = _anharmon, beta = beta, verbose = True,
        )
        print(f"[{prefix}] {tag}: {len(moments)} moments in "
              f"{time.perf_counter() - t0:.2f} s")


# 6. Running list
RUNLIST = ["scalar", "tensorial"]

if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix)
