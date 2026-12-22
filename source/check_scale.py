#!/usr/bin/env python
"""Local regression for the numerical ``scale`` rule and Padé feasibility.

The ``scale`` in each config is a pure numerical device (``library/moment/params.py``
is its owner), and it must be **parameter-only** -- changing the Padé pair or the
moment count must reuse the same archived moments and the same unit.  The shipped
rule is ``scale = 0.04 / wC`` (``0.01`` at the ``wC = 4`` base line; scenarios
that change ``wC`` carry the relative YAML factor).

This script checks a checkout's local ``output/data``:

- every production config resolves to the parameter-only rule (relative error
  below 1e-3, covering the rounded YAML value and the relative ``*x``/``/x``);
- the stored moment growth at the production order lies in ``[0.2, 2.0]``;
- the elementwise Padé kernel builds for every admissible pair with ``m, n >= 3``
  and every case (production pairs are all in this range; the old N-dependent
  scale made the classical channel singular at the production pairs too);
- Padé is invariant under rescaling the moments (``s`` is a unit, not physics):
  the stored kernel ``K_s(t/s)/s**2`` agrees at ``s`` and ``0.5 s``;
- the archive length equals ``Nmax_Omega`` and is fully used by the selected
  reconstructions: ``N = max(Pade_m + Pade_n + 2, Bary_nmax or N)``.

It reads the gitignored data archives, so it is local only (not part of CI).
Run from ``./source`` with the ``mkct`` environment active.
"""
# %%
import argparse
import os
import sys
import warnings

import numpy as np
from scipy.interpolate import pade as sp_pade

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import load_config, load_moments, moments_filename, parse_xlims
from mkct_pade import core

CASES = ("qhm", "qah", "chm", "cah")
BASE_SCALE = 0.01
BASE_WC = 4.0


def _rescale(mom, s0, s):
    idx = np.arange(mom.shape[0]) + 1
    return mom * ((s / s0) ** idx)[:, None, None]


def _pade_element(Om, pair, i, j, ts):
    """Stored Pade kernel element ``(i, j)`` evaluated at stored times ``ts``."""
    m1, m2 = pair
    M = m1 + m2
    tilde = core.tilde_Omega_from_Omega_recursive(Om)
    Kn0 = core.get_Kn_initial(Om)
    poly = core.deriv_Kn_recursive(Om, tilde, Kn0, 1, M)
    c = poly[:, i, j]
    if np.allclose(c, 0, rtol = 1e-12, atol = 1e-12):
        return np.zeros_like(ts, dtype = np.complex128)
    p, q = sp_pade(c.astype(np.complex128), m2, m1)
    return p(ts) / q(ts)


def _check_timing(path):
    """Every case of a moments archive carries host/start timing rows 0..N."""
    bad = []
    rel = os.path.relpath(path)
    with np.load(path) as f:
        keys = set(f.files)
        for meta in ("timing_host", "timing_start"):
            if meta not in keys:
                bad.append(f"{rel}: missing {meta}")
        for case in sorted(k for k in keys if not k.startswith("timing_")):
            key = f"timing_{case}"
            if key not in keys:
                bad.append(f"{rel}: missing {key}")
                continue
            arr = np.asarray(f[key], dtype = float)
            n = len(f[case])
            if arr.shape != (n + 1, 3):
                bad.append(f"{rel}: {key} has shape {arr.shape}, expected {(n + 1, 3)}")
                continue
            if not np.array_equal(arr[:, 0], np.arange(n + 1)):
                bad.append(f"{rel}: {key} orders are not 0..{n}")
            if not np.all(np.isfinite(arr[:, 1:])) or np.any(arr[:, 1:] < 0):
                bad.append(f"{rel}: {key} has non-finite or negative times")
    return bad


def check(prefix):
    params = load_config(prefix)
    s0 = float(params["scale"])
    rule = BASE_SCALE * BASE_WC / float(params["wC"])
    pair = (int(params["Pade_m"]), int(params["Pade_n"]))
    tf = float(parse_xlims(params["xlims_calc"], reorder = True)[0][1])
    path = os.path.join("./output/data", prefix,
                        moments_filename("block_sp", "matrix"))
    mom = load_moments(path)
    N = mom["qhm"].shape[0]
    bad = []
    for method in ("block_sp", "symbolic"):
        for projection in ("matrix", "scalar"):
            mpath = os.path.join("./output/data", prefix,
                                 moments_filename(method, projection))
            if os.path.exists(mpath):
                bad += _check_timing(mpath)
    if abs(s0 / rule - 1.0) > 1e-3:
        bad.append(f"{prefix}: scale {s0:.6g} != 0.04/wC {rule:.6g}")
    if N < pair[0] + pair[1] + 2:
        return [f"{prefix}: N={N} short of Pade pair {pair}"]
    if params.get("Nmax_Omega") is not None and int(params["Nmax_Omega"]) != N:
        bad.append(f"{prefix}: archive N={N} != Nmax_Omega "
                   f"{int(params['Nmax_Omega'])}")
    pade_n = pair[0] + pair[1] + 2
    bary_n = int(params.get("Bary_nmax") or N)
    used = max(pade_n, bary_n)
    if bary_n > N:
        bad.append(f"{prefix}: Bary_nmax {bary_n} exceeds archive N={N}")
    if used != N:
        bad.append(f"{prefix}: N={N} has {N - used} unused moments "
                   f"(Pade needs {pade_n}, bary {bary_n})")
    rates = {}
    for case in CASES:
        if case not in mom:
            continue
        v = mom[case]
        rates[case] = float(np.abs(v[N - 1]).max() ** (1.0 / N))
    worst = max(rates.values())
    if not (0.2 <= worst <= 2.0):
        bad.append(f"{prefix}: stored moment rate {worst:.3g} outside [0.2, 2.0]")
    # admissible pairs with m, n >= 3 (production range), every case, every live
    # element must build; the extreme m=2, m+n >= 21 qah tail can be singular
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for case in CASES:
            if case not in mom:
                continue
            Om = np.asarray(mom[case], dtype = np.complex128)
            tilde = core.tilde_Omega_from_Omega_recursive(Om)
            Kn0 = core.get_Kn_initial(Om)
            for m in range(3, N - 3):
                for n in range(3, N - 1 - m):
                    poly = core.deriv_Kn_recursive(Om, tilde, Kn0, 1, m + n)
                    for i in range(4):
                        for j in range(4):
                            c = poly[:, i, j]
                            if np.allclose(c, 0, rtol = 1e-12, atol = 1e-12):
                                continue
                            try:
                                sp_pade(c.astype(np.complex128), n, m)
                            except Exception as exc:
                                bad.append(f"{prefix} {case} ({m},{n}) "
                                           f"({i},{j}): {type(exc).__name__}")
    # scale invariance of the kernel itself (qhm, element (1,1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts_phys = np.array([0.1 * tf, 0.5 * tf, tf])
        Om = np.asarray(mom["qhm"], dtype = np.complex128)
        s2 = 0.5 * s0
        Om2 = _rescale(Om, s0, s2)
        K1 = _pade_element(Om, pair, 1, 1, ts_phys / s0) / s0 ** 2
        K2 = _pade_element(Om2, pair, 1, 1, ts_phys / s2) / s2 ** 2
        rel = float(np.abs(K1 - K2).max() / max(np.abs(K1).max(), 1e-300))
        if rel > 1e-4:
            bad.append(f"{prefix}: Pade kernel moves with scale ({rel:.2e})")
    if not bad:
        print(f"{prefix:15s} N={N:2d} pair={pair[0]}/{pair[1]} "
              f"scale={s0:.6g} rate={worst:.3f} pade=all-pairs ok "
              f"invariant={rel:.1e}")
    return bad


def main():
    ap = argparse.ArgumentParser(description = "Check the numerical scale rule.")
    ap.add_argument("-prefix", type = str, default = None,
                    help = "one config (default: the production runlist)")
    args = ap.parse_args()
    runlist = [args.prefix] if args.prefix else [
        "A-base_line", "B-no_bias", "C-fast_bath", "D-slow_bath",
        "E-lowT", "F-highT", "G-linear_quad"]
    bad = []
    for prefix in runlist:
        bad += check(prefix)
    for line in bad:
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
