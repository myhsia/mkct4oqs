#!/usr/bin/env python
"""Tensorial (matrix) moments from the block-sparse Liouvillian (demo).

Same machinery as ``run_scl.py``, but the initial condition is the natural
Liouville-space basis (the four matrix units E_ij), so each order is a
``dim x dim`` matrix Omega_n[j, i] = sum_alpha <alpha> Tr(X_alpha[j] A_i^dag).

Uses ``../library/block_sparse``:
  * ``block_tensor_moments``       block-sparse Liouvillian, stacked state,
  * ``expval_bath_poly``           bath expectation values by Wick's theorem,
  * ``BlockLiouvillian.to_sparse`` global scipy CSR matrix for X <- L X.

Writes ``moments_<case>.mat.npz`` (the canonical ``fsutils`` schema) under
``--dir``; validate it with ``python check.py``.

Usage:
    python run_mat.py [--nmax N] [--depth K] [--case CASE] [--dir DIR]
"""
import argparse
import hashlib
import json, os, sys, time
from functools import lru_cache

import mpmath as mp
mp.dps = 31

import numpy as np
import yaml
from joblib import Memory

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "../library"))
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))

from block_sparse.expval_bath_poly import expval_BathPoly       # noqa: E402
from block_sparse.block_moments import block_tensor_moments     # noqa: E402


# ----------------------------------------------------------------------
# parameters, model, bath integrals.
#
# Everything below is defined at module level (not inside a factory) so that
# theta / eta / expval stay picklable by reference -- the legacy
# run_legacy.py hands them to joblib's process pool.
# ----------------------------------------------------------------------
def _load_params():
    with open(os.path.join(HERE, "tensorial.yaml")) as f:
        return yaml.safe_load(f)


def _physics(p):
    """Rescaled physical parameters (see the original main_tensor.py)."""
    s = p["scale"]
    return {
        "lambd": p["lambd"],
        "wD": p["wD"] * s,
        "beta": p["beta"] / s,
        "Omega": p["Omega"] * s,
        "Delta": p["Delta"] * s,
        "scale": s,
    }


PARAMS = _load_params()
PH = _physics(PARAMS)

# joblib disk cache keyed on the physics parameters, so editing params.yaml can
# never silently reuse stale integrands.
_cache_key = json.dumps(PH, sort_keys = True) + "|wick"
cache_dir = os.path.join(
    HERE, "cache", hashlib.sha1(_cache_key.encode()).hexdigest()[:12])
memory = Memory(location = cache_dir, verbose = 0)


def J_mp(w):
    return 2 * PH["lambd"] * w * mp.exp(-w / PH["wD"])


@lru_cache(maxsize = None)
@memory.cache
def theta(n: int):
    return float(mp.quad(lambda w: 2 / mp.pi * J_mp(w) * w ** n,
                         [0, mp.inf]))


@lru_cache(maxsize = None)
@memory.cache
def eta(n: int):
    return float(mp.quad(
        lambda w: 1 / mp.pi * J_mp(w) * w ** n / mp.tanh(PH["beta"] * w / 2),
        [0, mp.inf]))


@memory.cache
def expval_bath_poly_wrapper(bp_str: str) -> complex:
    return expval_BathPoly(bp_str, theta, eta)


def build_model():
    """Return (Hs, V, A_list) with A_list = the 4 matrix units E_ij."""
    sx = np.array([[0, 1], [1, 0]], dtype = np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype = np.complex128)
    Hs = PH["Delta"] / 2 * sz + PH["Omega"] / 2 * sx
    V = sz / 2
    A_list = np.zeros((4, 2, 2), dtype = np.complex128)
    A_list[0, 0, 0] = 1
    A_list[1, 0, 1] = 1
    A_list[2, 1, 0] = 1
    A_list[3, 1, 1] = 1
    return Hs, V, A_list


def main():
    ap = argparse.ArgumentParser(description = "Tensorial block-sparse moments.")
    ap.add_argument("--nmax", type = int, default = None,
                    help = "number of moments (default: params['Nmax_Omega'])")
    ap.add_argument("--depth", type = int, default = None,
                    help = "bath-string truncation K_max "
                         "(default: params['depth'] or deg*Nmax_Omega)")
    ap.add_argument("--case", type = str, default = "qhm",
                    help = "case tag in the npz filename (default: qhm)")
    ap.add_argument("--dir", type = str, default = HERE,
                    help = "output directory for the npz (default: this dir)")
    args = ap.parse_args()

    nmax = args.nmax if args.nmax is not None else PARAMS["Nmax_Omega"]
    poly_coeffs = PARAMS.get("poly_coeffs", [1, 0])  # H_SB = V (a0 + a1 q + ...)
    deg = len(poly_coeffs) - 1
    # precedence: CLI --depth  >  params['depth']  >  deg*Nmax_Omega
    kmax = (args.depth if args.depth is not None
            else PARAMS.get("depth", deg * nmax))

    Hs, V, A_list = build_model()

    print(f"[tensor/block_sparse] K_max={kmax}, Nmax_Omega={nmax}, "
          f"deg(poly)={deg}, dim={len(A_list)}")
    t0 = time.perf_counter()
    moments = block_tensor_moments(
        K_max = kmax,
        Nmax_Omega = nmax,
        Hs = Hs, V = V, A_list = A_list,
        theta_func = theta, eta_func = eta,
        expval_func = expval_bath_poly_wrapper,
        poly_coeffs = poly_coeffs,
        dir = args.dir, case = args.case,
        verbose = True,
    )
    out = os.path.join(args.dir, f"moments_{args.case}.mat.npz")
    print(f"[tensor/block_sparse] {len(moments)} moments in "
          f"{time.perf_counter() - t0:.2f} s -> {out}")


if __name__ == "__main__":
    main()
