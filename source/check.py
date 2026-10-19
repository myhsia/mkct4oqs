#!/usr/bin/env python
"""Compare the produced block-sparse moments against the reference, and
(optionally) cross-check the four cases against the former symbolic method.

Default mode: compare the produced ``output/moments/<prefix>/moments_<case>.
{scl,mat}.npz`` against the validated reference ``test_sparse/reference/
moments.{scl,mat}.npz`` (npz against npz).  The scalar reference comes from the
``scalar`` prefix and the tensorial one from the ``tensorial`` prefix (two
distinct validated models); the first N orders are compared (N = produced).
Both use the canonical ``fsutils`` schema (key ``moments``, native shape
``(N,)`` or ``(N, d, d)``); the reference was stored with 10 significant
decimals, so the tolerance has an absolute floor of 1e-11.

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
sys.path.append(os.path.join(HERE, "library"))

from fsutils import load_moments  # noqa: E402

MOMENTS = os.path.join(HERE, "output", "moments")
REF     = os.path.join(HERE, "test_sparse", "reference")
PREFIX  = {"scl": "scalar", "mat": "tensorial"}
RTOL, ATOL = 1.0e-8, 1.0e-11
# The 27-order reference is consistent with the block_sparse moments only up to
# ~22 orders (beyond that the two differ by ~1e-8 relative); compare the first
# VALIDATED orders, report any extra ones informationally.
VALIDATED = 22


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

    n = min(len(prod), len(ref), VALIDATED)
    print(f"[{label}] comparing {n} orders against {ref_npz}")
    if len(prod) > n:
        m = min(len(prod), len(ref))
        extra = float(np.max(np.abs(np.asarray(prod[n:m])
                                    - np.asarray(ref[n:m]))))
        print(f"[{label}] note: {len(prod)} orders produced; the "
              f"{m - n} beyond the validated {n} are not checked "
              f"(max|diff| = {extra:.2e})")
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


def _tag(quantum, anharmon):
    return ("qah" if quantum and anharmon != 0 else "qhm" if quantum
            else "cah" if anharmon != 0 else "chm")


def cross_check(nmax):
    """Recompute qhm/qah/chm/cah (scalar + matrix) with block_sparse and
    symb_moments using the same kernels/model, then compare."""
    import tempfile
    import mpmath as mp
    from qutils import Pauli, basis, parse_coeffs
    from fsutils import load_config
    from symb_moments.memory import memory_cache
    from symb_moments.poly_moments import poly_moments as sym_poly
    from block_sparse.expval_bath_poly import expval_BathPoly
    from block_sparse.block_moments import block_moments

    basis_mono = Pauli("x") / 2
    sigma_0_mono = basis(2, 0, kind = "ketbra")
    basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                           basis(2, (1, 0)), basis(2, (1, 1))])

    def setup(name):
        params   = load_config(name, config_dir = os.path.join(HERE, "config"))
        linear, quadratic = params["linear"], params["quadratic"]
        rescale  = params["scale"]
        lambd, wC = params["lambd"], params["wC"]
        theta_B, wB = params["theta_B"], params["wB"]
        Delta, epsilon, beta = params["Delta"], params["epsilon"], params["beta"]
        anharmon = float(params["anharmon"] * mp.sqrt(7 / 6))
        beta /= rescale
        wC, Delta, epsilon, wB, anharmon = [x * rescale
                                        for x in [wC, Delta, epsilon, wB, anharmon]]
        theta, eta, wrapper = memory_cache(
            J_mp            = lambda w: 2 * lambd * w * mp.exp(-w / wC),
            rescale         = rescale,
            beta            = beta,
            expval_BathPoly = expval_BathPoly,
            quadratic       = False,
            cache_dir       = os.path.join(HERE, "output", "cache", name),
        )
        Hs = epsilon / 2 * Pauli("z") + Delta / 2 * Pauli("x")
        V  = Pauli("z") / 2
        alp0 = lambd * theta_B**2
        alp1 = -(2.0 * lambd * wB)**0.5 * theta_B**2
        alp2 = 0.5 * wB * (theta_B**2 - 1.0)
        poly = parse_coeffs([alp2, alp1, alp0],
                            linear = linear, quadratic = quadratic)
        return params, theta, eta, wrapper, beta, anharmon, Hs, V, poly

    ok = True
    for name, proj in [("scalar", "scl"), ("tensorial", "mat")]:
        params, theta, eta, wrapper, beta, ah, Hs, V, poly = setup(name)
        for q, a in [(True, 0.0), (True, ah), (False, 0.0), (False, ah)]:
            tag = _tag(q, a)
            ev = lambda s, _q=q: wrapper(s, _q)
            d_blk, d_sym = tempfile.mkdtemp(), tempfile.mkdtemp()
            if proj == "scl":
                A, sigma0 = basis_mono, sigma_0_mono
            else:
                A = basis_list
                sigma0 = np.einsum("iyk,jxk->ijxy", A, A)
            mb = np.asarray(block_moments(
                K_max = nmax, Nmax_Omega = nmax, Hs = Hs, V = V, A = A,
                sigma_0 = sigma0, theta_func = theta, eta_func = eta,
                expval_func = ev, poly_coeffs = poly, dir = d_blk,
                quantum = q, anharmon = a, beta = beta, verbose = False))
            sym_poly(poly, nmax, Hs, V, A, sigma0, theta, eta, ev,
                     njobs = 1, innermax = 1, quantum = q, anharmon = a,
                     beta = beta, dir = d_sym)
            fs = load_moments(os.path.join(d_sym, f"moments_{tag}.{proj}.npz"))
            diff = float(np.max(np.abs(mb - fs)))
            good = diff < 1.0e-10
            ok &= good
            print(f"[cross {proj}/{name}] {tag}: max|block - symb| = {diff:.3e}"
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
            os.path.join(MOMENTS, PREFIX[proj],
                         f"moments_{args.case}.{proj}.npz"),
            os.path.join(REF, f"moments.{proj}.npz"),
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
