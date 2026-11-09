#!/usr/bin/env python
"""Compare the block-sparse moments with the symbolic (old) method.

For a given prefix (default ``A-base_line``), compare each produced
``output/data/<prefix>/moments.block_sp.{scl,mat}.npz`` (the block-sparse
Liouvillian) with the corresponding ``moments.symbolic.{scl,mat}.npz`` (the
symbolic method) in the same directory, for the four cases qhm/qah/chm/cah and
both projections.  Each archive holds one moments array per case under its case
name (plus the optional ``timing_*`` arrays, ignored here).

The two are independent implementations of the same moments.  Their agreement
is measured by the scale-invariant (Frobenius) relative error per order,
``||new - ref|| / ||ref||``; this is the meaningful metric for the matrix
moments, whose individual entries can be dominated by cancellation (a small
entry may differ a lot while the order as a whole matches).  An order passes
when that relative error is below ``--rtol`` (default 1e-5); the largest
observed is ~1.4e-7 for the harmonic cases.

Each archive is also checked for a native dtype: a stored moment array must be
``float64`` or ``complex128``, so an ``mpf`` that leaked out of ``mpmath`` and
made it ``dtype=object`` fails here instead of at load time in a figure driver.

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


def check_dtypes(path, label):
    """Every stored moment array must be float64 or complex128, never object.

    An ``mpf`` that escapes ``mpmath`` makes the array ``dtype=object``; numpy
    then refuses to reload it without ``allow_pickle``, and the failure surfaces
    far from its cause (a casting error in the solver, a format string in a
    writer).  Checking the dtype here makes the leak fail where it happens.
    """
    expected = (np.dtype(np.float64), np.dtype(np.complex128))
    try:
        with np.load(path) as f:
            arrays = {k: f[k] for k in f.files if not k.startswith("timing_")}
    except ValueError as error:
        print(f"[{label}] dtype FAIL: {error}")
        return False
    bad = [(k, a.dtype) for k, a in arrays.items() if a.dtype not in expected]
    for key, dtype in bad:
        print(f"[{label}] dtype FAIL: {key} is {dtype}, expected float64 or complex128")
    if not bad:
        dtypes = sorted({str(a.dtype) for a in arrays.values()})
        print(f"[{label}] dtype ok ({len(arrays)} arrays: {', '.join(dtypes) or 'none'})")
    return not bad


def main():
    ap = argparse.ArgumentParser(
        description = "Compare block-sparse moments with the symbolic method.")
    ap.add_argument("--prefix", type = str, default = "A-base_line",
                    help = "config prefix to compare (default: A-base_line)")
    ap.add_argument("--rtol", type = float, default = RTOL,
                    help = f"relative tolerance on ||new-ref||/||ref|| (default {RTOL:g})")
    args = ap.parse_args()

    d = os.path.join(MOMENTS, args.prefix)
    print(f"comparing {d}/moments.block_sp.*  vs  {d}/moments.symbolic.*  "
          f"(rtol={args.rtol:g})")
    results = []
    compared = 0
    for proj in PROJS:
        new_path = os.path.join(d, moments_filename("block_sp", proj))
        old_path = os.path.join(d, moments_filename("symbolic", proj))
        if not os.path.exists(new_path):
            print(f"[{proj}] skipped: missing {new_path}")
            continue
        results.append(check_dtypes(new_path, f"{proj}.new"))
        if not os.path.exists(old_path):
            print(f"[{proj}] skipped: missing {old_path}")
            continue
        results.append(check_dtypes(old_path, f"{proj}.ref"))
        prod, ref = load_moments(new_path), load_moments(old_path)
        for case in CASES:
            label = f"{case}.{'scl' if proj == 'scalar' else 'mat'}"
            if case not in prod or case not in ref:
                print(f"[{label}] skipped: missing case")
                results.append(None)
                continue
            results.append(compare(prod[case], ref[case], label, args.rtol))
            compared += 1
    checked = [r for r in results if r is not None]
    if compared == 0:
        print("nothing to compare; run `python moments.py -method block_sp` first")
        return 1
    ok = all(checked)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
