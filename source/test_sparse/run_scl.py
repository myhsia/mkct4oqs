#!/usr/bin/env python
"""Scalar moments from the block-sparse Liouvillian (self-contained demo).

Model: two-level system, linear bath coupling H_SB = V q, Drude spectral
density.  Computes Omega_1 .. Omega_Nmax with ``../library/block_sparse``,
which uses

  * ``block_moments``              block-sparse Liouvillian (bath-string basis),
  * ``expval_bath_poly``           bath expectation values by Wick's theorem,
  * ``BlockLiouvillian.to_sparse`` a global scipy CSR matrix for x <- L x.

Writes ``moments_<case>.scl.npz`` (the canonical ``fsutils`` schema) under
``--dir``; validate it with ``python check.py``.

Usage:
    python run_scl.py [--nmax N] [--depth K] [--case CASE] [--dir DIR]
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

from block_sparse.expval_bath_poly import expval_BathPoly   # noqa: E402
from block_sparse.block_moments import block_moments        # noqa: E402


# ----------------------------------------------------------------------
# parameters, model, bath integrals.
#
# Everything below is defined at module level (not inside a factory) so that
# theta / eta / expval stay picklable by reference -- the legacy
# run_legacy.py hands them to joblib's process pool.
# ----------------------------------------------------------------------
def _load_params():
    with open(os.path.join(HERE, "scalar.yaml")) as f:
        return yaml.safe_load(f)


def _physics(p):
    """Rescaled physical parameters (see the original main.py)."""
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
    """Return (Hs, V, mu, sigma_0) for the two-level spin-boson model."""
    sx = np.array([[0, 1], [1, 0]], dtype = np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype = np.complex128)
    Hs = PH["Delta"] / 2 * sz + PH["Omega"] / 2 * sx
    V = sz / 2
    mu = sx / 2
    sigma_0 = np.diagflat([1 + 0j, 0])
    return Hs, V, mu, sigma_0


def main():
    ap = argparse.ArgumentParser(description = "Scalar block-sparse moments.")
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

    Hs, V, mu, sigma_0 = build_model()

    print(f"[scalar/block_sparse] K_max={kmax}, Nmax_Omega={nmax}, "
          f"deg(poly)={deg}")
    t0 = time.perf_counter()
    moments = block_moments(
        K_max = kmax,
        Nmax_Omega = nmax,
        Hs = Hs, V = V, mu = mu, sigma_0 = sigma_0,
        theta_func = theta, eta_func = eta,
        expval_func = expval_bath_poly_wrapper,
        poly_coeffs = poly_coeffs,
        dir = args.dir, case = args.case,
        verbose = True,
    )
    out = os.path.join(args.dir, f"moments_{args.case}.scl.npz")
    print(f"[scalar/block_sparse] {len(moments)} moments in "
          f"{time.perf_counter() - t0:.2f} s -> {out}")


if __name__ == "__main__":
    main()
