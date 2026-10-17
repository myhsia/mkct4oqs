#!/usr/bin/env python
"""Compare the produced moments.dat against reference/moments.dat.

Reference:
1. Tensor: 17-matrix_mkct_formalism/main (27 orders, each a dim x dim matrix
flattened to dim*dim complex numbers; the first N orders are compared,
N = number of orders in the produced file).
2. Scalar: 99-production/00-spin_boson_linear (27 orders; the first N are
compared, N = number of orders in the produced file).

The reference is stored with 10 significant decimals, so the tolerance has an
absolute floor of 1e-11 to absorb the print quantisation.

Exit code 0 on PASS, 1 on FAIL.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RTOL, ATOL = 1.0e-8, 1.0e-11


def load(path):
    return np.atleast_2d(np.loadtxt(path))


def main():
    prod_path = os.path.join(HERE, "moments.dat")
    ref_path = os.path.join(HERE, "reference", "moments.dat")
    if not os.path.exists(prod_path):
        print(f"missing {prod_path}; run `python run.py` first")
        return 1

    prod, ref = load(prod_path), load(ref_path)
    if prod.shape[1] != ref.shape[1]:
        print(f"shape mismatch: moments.dat {prod.shape} vs reference {ref.shape}")
        return 1

    n = min(len(prod), len(ref))
    print(f"comparing {n} orders against {ref_path}")
    ok = True
    max_abs = max_rel = 0.0
    for i in range(n):
        d = np.abs(prod[i] - ref[i])
        tol = ATOL + RTOL * np.abs(ref[i])
        bad = d > tol
        # relative error over the entries the reference actually constrains
        # (structural zeros would otherwise give a meaningless ratio)
        mask = np.abs(ref[i]) > ATOL
        rel = float((d[mask] / np.abs(ref[i])[mask]).max()) if mask.any() else 0.0
        max_abs = max(max_abs, float(d.max()))
        max_rel = max(max_rel, rel)
        ok &= not bad.any()
        print(f"  order {i + 1:3d}: max|d| = {d.max():.3e}  "
              f"max rel = {rel:.3e}{'   <-- FAIL' if bad.any() else ''}")

    print(f"max abs diff = {max_abs:.3e}, "
          f"max rel diff (|ref|>1e-11) = {max_rel:.3e}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
