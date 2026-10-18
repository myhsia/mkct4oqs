#!/usr/bin/env python
"""Legacy jcp2025 (sparse-dictionary) scalar runner, kept for comparison.

This is the old ``main.py --method jcp2025`` path: the sparse-dictionary
``poly_moments`` from ``src_block_sparse``, parallelised with joblib.  It
writes ``moments.dat`` and ``tilde_moments.dat`` here, so ``check.py`` can
validate either driver against the same reference.

Usage:
    python run_legacy.py [--nmax N] [-njobs J] [-inner_max_num_threads T]
"""
import argparse
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "src_block_sparse"))
sys.path.insert(0, HERE)

import run  # noqa: E402  (module-level theta/eta/expval, picklable for joblib)
from block_sparse.poly_moments import poly_moments  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description = "Legacy scalar poly_moments.")
    ap.add_argument("--nmax", type = int, default = None)
    ap.add_argument("-njobs", type = int, default = -1)
    ap.add_argument("-inner_max_num_threads", type = int, default = 1)
    args = ap.parse_args()

    nmax = args.nmax if args.nmax is not None else run.PARAMS["Nmax_Omega"]
    nmax_tilde = run.PARAMS.get("Nmax_tilde_Omega", 1)

    Hs, V, mu, sigma_0 = run.build_model()
    poly_coeffs = run.PARAMS.get("poly_coeffs", [1, 0])

    os.chdir(HERE)  # poly_moments writes moments.dat / tilde_moments.dat to cwd

    print(f"[scalar/jcp2025] Nmax_Omega={nmax}, njobs={args.njobs}")
    t0 = time.perf_counter()
    poly_moments(
        poly_coeffs,
        nmax, nmax_tilde,
        Hs, V, mu, sigma_0,
        run.theta, run.eta, run.expval_bath_poly_wrapper,
        njobs = args.njobs, innermax = args.inner_max_num_threads,
    )
    print(f"[scalar/jcp2025] done in {time.perf_counter() - t0:.2f} s -> "
          f"{os.path.join(HERE, 'moments.dat')}")


if __name__ == "__main__":
    main()
