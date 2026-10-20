#!/usr/bin/env python
"""Compare the block-sparse moments with the symbolic (old) method.

For a given prefix (default ``A_base_line``), compare each produced
``output/data/<prefix>/moments.{scl,mat}.npz`` (from ``moments.py
-method block_sp``, the block-sparse Liouvillian) with the corresponding
archive in ``output/data/moments.backup/<prefix>/`` (the symbolic method), for
the four cases qhm/qah/chm/cah and both projections.  Each archive holds one
moments array per case under its case name.

The two are independent implementations of the same moments.  Their agreement
is measured by the scale-invariant (Frobenius) relative error per order,
``||new - ref|| / ||ref||``; this is the meaningful metric for the matrix
moments, whose individual entries can be dominated by cancellation (a small
entry may differ a lot while the order as a whole matches).  An order passes
when that relative error is below ``--rtol`` (default 1e-5); the largest
observed is ~1.4e-7 for the harmonic cases.

Exit code 0 on PASS, 1 on FAIL.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "library"))

from fsutils import load_moments, moments_filename  # noqa: E402

MOMENTS = os.path.join(HERE, "output", "data")
BACKUP = os.path.join(HERE, "output", "data", "moments.backup")
CASES = ["qhm", "qah", "chm", "cah"]
PROJS = ["scalar", "matrix"]
RTOL = 1.0e-5


def _col(a):
    return np.asarray(a, dtype = np.complex128).ravel()


def compare(prod, ref, label, rtol):
    if prod.shape[1:] != ref.shape[1:]:
        print(f"[{label}] shape mismatch: {prod.shape} vs {ref.shape}")
        return False

    n = min(len(prod), len(ref))
    ok = True
    worst_rel, worst_ord = 0.0, 0
    max_abs = 0.0
    for i in range(n):
        pi, ri = _col(prod[i]), _col(ref[i])
        d = np.linalg.norm(pi - ri)
        r = np.linalg.norm(ri)
        rel = d / r if r > 0 else (0.0 if d == 0 else np.inf)
        max_abs = max(max_abs, float(np.max(np.abs(pi - ri))))
        if rel > worst_rel:
            worst_rel, worst_ord = rel, i + 1
        ok &= rel <= rtol

    d_all = np.linalg.norm((prod[:n] - ref[:n]).reshape(n, -1))
    r_all = np.linalg.norm(ref[:n].reshape(n, -1))
    glob = d_all / r_all if r_all > 0 else np.inf

    print(f"[{label}] {n} orders, max per-order rel = {worst_rel:.3e} "
          f"(order {worst_ord}), global rel = {glob:.3e}, "
          f"max abs = {max_abs:.3e} -> {'PASS' if ok and glob <= rtol else 'FAIL'}")
    return ok and glob <= rtol


def main():
    ap = argparse.ArgumentParser(
        description = "Compare block-sparse moments with the symbolic method.")
    ap.add_argument("--prefix", type = str, default = "A-base_line",
                    help = "config prefix to compare (default: A_base_line)")
    ap.add_argument("--rtol", type = float, default = RTOL,
                    help = f"relative tolerance on ||new-ref||/||ref|| (default {RTOL:g})")
    args = ap.parse_args()

    new = os.path.join(MOMENTS, args.prefix)
    old = os.path.join(BACKUP, args.prefix)
    print(f"comparing {new}\n      vs  {old}  (rtol={args.rtol:g})")
    results = []
    for proj in PROJS:
        fname = moments_filename(proj)
        new_path, old_path = os.path.join(new, fname), os.path.join(old, fname)
        if not os.path.exists(new_path):
            print(f"[{proj}] skipped: missing {new_path}")
            continue
        if not os.path.exists(old_path):
            print(f"[{proj}] skipped: missing {old_path}")
            continue
        prod, ref = load_moments(new_path), load_moments(old_path)
        for case in CASES:
            label = f"{case}.{'scl' if proj == 'scalar' else 'mat'}"
            if case not in prod or case not in ref:
                print(f"[{label}] skipped: missing case")
                results.append(None)
                continue
            results.append(compare(prod[case], ref[case], label, args.rtol))
    checked = [r for r in results if r is not None]
    if not checked:
        print("nothing to compare; run `python moments.py -method block_sp` first")
        return 1
    ok = all(checked)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
