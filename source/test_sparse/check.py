#!/usr/bin/env python
"""Compare the produced moments against the reference, and (optionally)
cross-check the four cases against the former symbolic method.

Default mode: compare the produced ``moments_<case>.{scl,mat}.npz`` against
``reference/moments.{scl,mat}.npz`` (npz against npz).  Both use the canonical
``fsutils`` schema (key ``moments``, native shape ``(N,)`` or ``(N, d, d)``);
the first N orders are compared (N = number of orders produced).  The reference
was stored with 10 significant decimals, so the tolerance has an absolute floor
of 1e-11 to absorb the print quantisation.

``--cross-check`` instead recomputes the four cases (qhm/qah/chm/cah, scalar and
matrix) with both ``block_sparse`` and ``symb_moments`` at a small order and
compares them (an independent-implementation check).

Exit code 0 on PASS, 1 on FAIL.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "library"))

from fsutils import load_moments  # noqa: E402

RTOL, ATOL = 1.0e-8, 1.0e-11


def compare(prod_npz, ref_npz, label):
    if not os.path.exists(prod_npz):
        print(f"[{label}] skipped: missing {prod_npz}")
        return None
    if not os.path.exists(ref_npz):
        print(f"[{label}] skipped: missing reference {ref_npz}")
        return None

    prod = load_moments(prod_npz)
    ref = load_moments(ref_npz)
    if prod.shape[1:] != ref.shape[1:]:
        print(f"[{label}] shape mismatch: {prod.shape} vs reference {ref.shape}")
        return False

    n = min(len(prod), len(ref))
    print(f"[{label}] comparing {n} orders against {ref_npz}")
    ok = True
    max_abs = max_rel = 0.0
    for i in range(n):
        pi, ri = np.atleast_1d(prod[i]), np.atleast_1d(ref[i])
        d = np.abs(pi - ri)
        tol = ATOL + RTOL * np.abs(ri)
        bad = d > tol
        mask = np.abs(ri) > ATOL
        rel = float((d[mask] / np.abs(ri)[mask]).max()) if mask.any() else 0.0
        max_abs = max(max_abs, float(d.max()))
        max_rel = max(max_rel, rel)
        ok &= not bad.any()

    print(f"[{label}] max abs diff = {max_abs:.3e}, "
          f"max rel diff (|ref|>1e-11) = {max_rel:.3e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def _import_runner(name):
    import importlib.util
    path = os.path.join(HERE, name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tag(quantum, anharmon):
    return ("qah" if quantum and anharmon != 0 else "qhm" if quantum
            else "cah" if anharmon != 0 else "chm")


def cross_check(nmax):
    """Recompute qhm/qah/chm/cah (scalar + matrix) with block_sparse and
    symb_moments using the same kernels/model, then compare."""
    import tempfile
    from block_sparse.block_moments import block_moments, block_tensor_moments
    from symb_moments.poly_moments import poly_moments as sym_poly

    rs, rm = _import_runner("run_scl"), _import_runner("run_mat")
    ok = True
    for mod, proj, kernel in [(rs, "scl", block_moments),
                              (rm, "mat", block_tensor_moments)]:
        PH = mod.PH
        theta, eta = mod.theta, mod.eta
        poly = mod.PARAMS.get("poly_coeffs", [1, 0])
        ah = PH["anharmon"]
        if proj == "mat":
            Hs, V, A = rm.build_model()
            sigma0 = np.einsum("iyk,jxk->ijxy", A, A)
        else:
            Hs, V, A, sigma0 = rs.build_model()
        for q, a in [(True, 0.0), (True, ah), (False, 0.0), (False, ah)]:
            tag = _tag(q, a)
            ev = lambda s, _q=q: mod.expval_bath_poly_wrapper(s, _q)
            d_blk, d_sym = tempfile.mkdtemp(), tempfile.mkdtemp()
            extra = (dict(A_list = A) if proj == "mat"
                     else dict(mu = A, sigma_0 = sigma0))
            mb = np.asarray(kernel(
                K_max = nmax, Nmax_Omega = nmax, Hs = Hs, V = V, theta_func = theta,
                eta_func = eta, expval_func = ev, poly_coeffs = poly, dir = d_blk,
                quantum = q, anharmon = a, beta = PH["beta"], verbose = False, **extra))
            sym_poly(poly, nmax, 1, Hs, V, A, sigma0, theta, eta, ev,
                     njobs = 1, innermax = 1, quantum = q, anharmon = a,
                     beta = PH["beta"], dir = d_sym)
            fs = load_moments(os.path.join(d_sym, f"moments_{tag}.{proj}.npz"))
            diff = float(np.max(np.abs(mb - fs)))
            good = diff < 1.0e-10
            ok &= good
            print(f"[cross {proj}] {tag}: max|block - symb| = {diff:.3e}"
                  f"{'' if good else '   <-- FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description = "Check block-sparse moments.")
    ap.add_argument("--case", type = str, default = "qhm",
                    help = "case tag of the produced npz (default: qhm)")
    ap.add_argument("--projection", choices = ["scl", "mat", "both"],
                    default = "both",
                    help = "which projection(s) to check against the reference")
    ap.add_argument("--cross-check", action = "store_true",
                    help = "recompute the four cases with block_sparse and "
                         "symb_moments and compare (no reference needed)")
    ap.add_argument("--nmax", type = int, default = 6,
                    help = "order for --cross-check (default: 6)")
    args = ap.parse_args()

    if args.cross_check:
        ok = cross_check(args.nmax)
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1

    projections = ["scl", "mat"] if args.projection == "both" \
        else [args.projection]
    results = [
        compare(
            os.path.join(HERE, f"moments_{args.case}.{proj}.npz"),
            os.path.join(HERE, "reference", f"moments.{proj}.npz"),
            proj,
        )
        for proj in projections
    ]
    checked = [r for r in results if r is not None]
    if not checked:
        print("nothing to compare; run the runner first")
        return 1
    ok = all(checked)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
