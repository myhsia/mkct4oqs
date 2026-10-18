#!/usr/bin/env python
"""Legacy jcp2025 (sparse-dictionary) tensorial runner, kept for comparison.

This is the old ``main_tensor.py --method jcp2025`` path: the *tensorial*
``poly_moments`` living in 17-matrix_mkct_formalism/src.  The shared helpers
(bath_mode, bath_polynomial, utils, writer, expval_bath_poly) come from
``src_block_sparse``; they are loaded first so that only the tensorial
``apply_iLv`` / ``sb_general_term`` are taken from the legacy tree.

Writes ``moments.dat`` (and ``tilde_moments.dat``) here, so ``check.py`` can
validate either driver against the same reference.

Usage:
    python run_legacy.py [--nmax N] [-njobs J] [-inner_max_num_threads T]
"""
import argparse
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "src_block_sparse"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import run  # noqa: E402  (module-level theta/eta/expval, picklable for joblib)

LEGACY_SRC = os.path.abspath(os.path.join(
    HERE, os.pardir, os.pardir, os.pardir, "17-matrix_mkct_formalism", "src"))


def sigma_0_list_from_A(A):
    n = A.shape[0]
    sig = np.zeros((n, n, A.shape[1], A.shape[2]), dtype = np.complex128)
    for i in range(n):
        for j in range(n):
            sig[i, j] = np.dot(A[i], A[j].T.conj()).T
    return sig


def main():
    ap = argparse.ArgumentParser(description = "Legacy tensorial poly_moments.")
    ap.add_argument("--nmax", type = int, default = None)
    ap.add_argument("-njobs", type = int, default = -1)
    ap.add_argument("-inner_max_num_threads", type = int, default = 1)
    args = ap.parse_args()

    nmax = args.nmax if args.nmax is not None else run.PARAMS["Nmax_Omega"]
    nmax_tilde = run.PARAMS.get("Nmax_tilde_Omega", 0)

    Hs, V, A_list = run.build_model()
    poly_coeffs = run.PARAMS.get("poly_coeffs", [1, 0])

    # The legacy tensorial solver is imported only now: the shared helpers are
    # already in sys.modules, so only apply_iLv / sb_general_term resolve to the
    # legacy tree.
    sys.path.insert(0, LEGACY_SRC)
    from block_sparse.poly_moments import poly_moments as legacy_poly_moments

    os.chdir(HERE)  # poly_moments writes moments.dat / tilde_moments.dat to cwd

    print(f"[tensor/jcp2025] Nmax_Omega={nmax}, njobs={args.njobs}")
    t0 = time.perf_counter()
    legacy_poly_moments(
        poly_coeffs,
        nmax, nmax_tilde,
        Hs, V, A_list, sigma_0_list_from_A(A_list),
        run.theta, run.eta, run.expval_bath_poly_wrapper,
        njobs = args.njobs, innermax = args.inner_max_num_threads,
    )
    print(f"[tensor/jcp2025] done in {time.perf_counter() - t0:.2f} s -> "
          f"{os.path.join(HERE, 'moments.dat')}")


if __name__ == "__main__":
    main()
