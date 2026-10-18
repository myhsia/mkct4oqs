#!/usr/bin/env python
"""Compare the produced moments against the reference, npz against npz.

Both sides use the canonical ``fsutils`` moments schema (key ``moments``,
native shape ``(N,)`` for the scalar projection and ``(N, d, d)`` for the
matrix one):

- produced: ``moments_<case>.{scl,mat}.npz`` from ``run_scl.py`` / ``run_mat.py``;
- reference: ``reference/moments.{scl,mat}.npz``, converted from the validated
  text ``reference/moments.{scl,mat}.dat`` (1. Tensor: 17-matrix_mkct_formalism/
  main, 27 orders of 4x4 matrix units; 2. Scalar: 99-production/00-spin_boson_linear,
  27 orders).

The first N orders are compared, N = number of orders produced. The reference
was stored with 10 significant decimals, so the tolerance has an absolute floor
of 1e-11 to absorb the print quantisation.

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
        # relative error over the entries the reference actually constrains
        # (structural zeros would otherwise give a meaningless ratio)
        mask = np.abs(ri) > ATOL
        rel = float((d[mask] / np.abs(ri)[mask]).max()) if mask.any() else 0.0
        max_abs = max(max_abs, float(d.max()))
        max_rel = max(max_rel, rel)
        ok &= not bad.any()
        print(f"  order {i + 1:3d}: max|d| = {d.max():.3e}  "
              f"max rel = {rel:.3e}{'   <-- FAIL' if bad.any() else ''}")

    print(f"[{label}] max abs diff = {max_abs:.3e}, "
          f"max rel diff (|ref|>1e-11) = {max_rel:.3e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description = "Compare moments vs reference.")
    ap.add_argument("--case", type = str, default = "qhm",
                    help = "case tag of the produced npz (default: qhm)")
    ap.add_argument("--projection", choices = ["scl", "mat", "both"],
                    default = "both",
                    help = "which projection(s) to check (default: both)")
    args = ap.parse_args()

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
