#!/usr/bin/env python
"""Cayley moments and their physical-time reconstruction, from a moments archive.

Reads ``output/data/<prefix>/moments.<method>.{scl,mat}.npz`` and reconstructs
the correlation function by the two Cayley routes of the derivation:

- ``reduced``: the reduced operator ``T_M`` from the Jacobi coefficients of the
  moment sequence, then ``G_M = gamma (T_M + I)(T_M - I)^{-1}`` and
  ``C(t) = e_1^T exp(G_M t) e_1``;
- ``laguerre``: ``C(t) = exp(-gamma t) sum_n [L_n(2 gamma t)
  - L_{n-1}(2 gamma t)] mu_n``.

For ``-method cayley`` the archive already holds the Cayley moments and both
routes are a reconstruction.  For the ordinary moment engines
(``block_sp``/``symbolic``) the Cayley moments are first obtained from the
``[M-1/M]`` Pade resolvent (the "moments only" route of the derivation), which
is why the report distinguishes the two.

Outputs (per prefix):

- ``output/data/<prefix>/cayley_red.npz``: one ``(t, C)`` pair per case for
  each route (``save_group`` schema, keys ``red_<case>``/``lag_<case>``);
- ``output/cayley_report.{json,md}``: errors against the HEOM reference
  (``qhm``) and against the existing Padé MKCT matrix
  (``corrmat_mkct.npz``), plus the reconstruction diagnostics.

Run from ``./source`` with the ``mkct`` environment active, for example

    python cayley.py -prefix A-base_line -method cayley
    python cayley.py -prefix A-base_line -method block_sp -gamma 1.0
"""
# %%
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from mkct_cayley import (
    prepend_unit,
    cayley_from_omega,
    block_cayley_from_moments,
    laguerre_reconstruct,
    reduced_dynamics,
)
from fsutils import (ensure_dir, load_config, load_group, load_moments,
                     moments_filename, save_group)
from pltools import parse_xlims
from corrmat import CASES


DT = 1e-3
DAMPING = 1.0
LAGUERRE_DAMPING = 1.0


# 1. Moments -> Cayley moments
def cayley_from_moments(moments, gamma, N: int = None, M: int = None,
                        convention: str = "U"):
    """Cayley moments of a scalar or matrix moment array.

    A scalar sequence uses the scalar Pade resolvent; a ``(N, d, d)`` operator
    basis uses the block (matrix) Pade, which handles the vanishing off-diagonal
    ``Omega_0`` correctly.
    """
    moments = np.asarray(moments, dtype = np.complex128)
    if moments.ndim == 1:
        N = (moments.size - 1) if N is None else N
        mu, info = cayley_from_omega(moments, gamma, N, M = M,
                                     convention = convention)
        return mu, info
    N = (moments.shape[0] - 1) if N is None else N
    return block_cayley_from_moments(moments, gamma, N, M = M,
                                     convention = convention)


def to_U(mu, convention: str):
    """Convert moments of ``W_tau = -U_gamma`` to moments of ``U_gamma``."""
    if str(convention).upper() == "W":
        return mu * np.array([(-1) ** n for n in range(mu.shape[0])]
                             ).reshape((-1,) + (1,) * (mu.ndim - 1))
    return mu


# 2. Error metrics (the shared definition of library/mre.py)
def _rnorm(y):
    return float(np.sqrt(np.sum(np.abs(y) ** 2)))


def _interp_mat(C, th, t):
    flat = np.asarray(C).reshape(len(th), -1)
    out = np.stack([np.interp(t, th, flat[:, k].real)
                    + 1j * np.interp(t, th, flat[:, k].imag)
                    for k in range(flat.shape[1])], axis = 1)
    return out.reshape((len(t),) + np.shape(C)[1:])


def corrmat_error(C, t, C_ref, t_ref):
    C_int = _interp_mat(C_ref, t_ref, t)
    den = _rnorm(C_int)
    return 100.0 * _rnorm(np.asarray(C) - C_int) / den if den > 0 else np.nan


# 3. Reconstruction of one case
def solve_case(moments, t, gamma, convention, M: int = None,
               method: str = "cayley", gamma_moments: float = None):
    """Both Cayley routes.

    ``gamma`` is the physical shift used by the reconstruction; for the
    ordinary-moment engines the conversion from Omega to the Cayley moments is
    done in the rescaled units of the stored moments, with
    ``gamma_moments = gamma * scale``.
    """
    mu = prepend_unit(moments)
    info = None
    if method != "cayley":
        g_in = gamma if gamma_moments is None else gamma_moments
        mu, info = cayley_from_moments(mu, g_in, M = M, convention = "U")
        convention_used = "U"
    else:
        convention_used = convention
    mu_U = to_U(mu, convention_used)
    red = reduced_dynamics(mu_U, t, M = M, gamma = gamma, convention = "U")
    lag = laguerre_reconstruct(mu_U, t, gamma, damping = LAGUERRE_DAMPING)
    return {"mu": mu_U, "red": red, "laguerre": lag, "pade_info": info}


def _c0_error(curve):
    """``|C(0) - 1|`` for a scalar series, ``max|C(0) - I|`` for a matrix."""
    c0 = curve[0]
    if np.ndim(c0) == 0:
        return float(np.abs(c0 - 1.0))
    return float(np.max(np.abs(c0 - np.eye(np.shape(c0)[0]))))


def _case_error(curve, t, ref):
    if ref is None:
        return np.nan
    t_ref, C_ref = ref
    return corrmat_error(curve, t, C_ref, t_ref)


def main():
    ap = argparse.ArgumentParser(description = "Cayley reconstruction.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-method", type = str, default = "cayley",
                    choices = ["cayley", "block_sp", "symbolic"])
    ap.add_argument("-gamma", type = float, default = None,
                    help = "physical Cayley scale (default: config or meta)")
    ap.add_argument("-M", type = int, default = None,
                    help = "reduced/Pade order (default: half the moments)")
    ap.add_argument("-orders", type = int, default = None,
                    help = "Cayley moments for the ordinary-moment route")
    ap.add_argument("-dt", type = float, default = DT)
    args = ap.parse_args()

    prefix = args.prefix
    params = load_config(prefix)
    T_end = parse_xlims(params["xlims"], reorder = True)[0][1]
    t = np.arange(0.0, T_end + args.dt / 2, args.dt)

    meta_path = f"./output/data/{prefix}/cayley_meta.json"
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    gamma = args.gamma
    if gamma is None:
        gamma = float(meta.get("gamma_physical",
                               params.get("Cayley_gamma", 1.0)))
    convention = str(meta.get("convention", "U")) if args.method == "cayley" \
        else "U"
    # the stored ordinary moments belong to the rescaled generator s*L, so the
    # shift must be rescaled too; the Cayley moments themselves are invariant
    gamma_moments = gamma if args.method == "cayley" else gamma * params["scale"]

    # load both projections (matrix is canonical, scalar a fallback)
    data = {}
    for projection in ("matrix", "scalar"):
        path = f"./output/data/{prefix}/" + moments_filename(args.method,
                                                             projection)
        if os.path.exists(path):
            data[projection] = load_moments(path)

    # references
    refs = {}
    heom_path = f"./output/data/{prefix}/corrmat_heom.npz"
    if os.path.exists(heom_path):
        refs["heom"] = load_group(heom_path)[0]
    mkct_path = f"./output/data/{prefix}/corrmat_mkct.npz"
    if os.path.exists(mkct_path):
        refs["mkct"] = load_group(mkct_path)[0]

    report = {"prefix": prefix, "method": args.method, "gamma": gamma,
              "convention": convention, "M": args.M, "dt": args.dt,
              "tf": T_end, "cases": {}}
    curves = {}
    for case in CASES:
        projection = "matrix" if ("matrix" in data and case in data["matrix"]) \
            else ("scalar" if ("scalar" in data and case in data["scalar"])
                  else None)
        if projection is None:
            continue
        moments = data[projection][case]
        M = args.M
        if M is None:
            M = (moments.shape[0] - 1) // 2
        out = solve_case(moments, t, gamma, convention, M = M,
                         method = args.method, gamma_moments = gamma_moments)
        row = {
            "projection": projection,
            "n_moments": int(moments.shape[0]),
            "M": int(M),
            "C0_err_red": _c0_error(out["red"]),
            "C0_err_lag": _c0_error(out["laguerre"]),
            "max_abs_red": float(np.max(np.abs(out["red"]))),
            "max_abs_lag": float(np.max(np.abs(out["laguerre"]))),
            "pade_condition": (None if out["pade_info"] is None else
                               float(np.min(out["pade_info"]["condition"]))
                               if np.ndim(out["pade_info"]["condition"]) == 0
                               else float(np.min(
                                   [i["condition"] for i in
                                    out["pade_info"].ravel()]))),
            "mu_max": float(np.max(np.abs(out["mu"]))),
            "err_heom_red": _case_error(
                out["red"], t, refs.get("heom", {}).get(case)),
            "err_heom_lag": _case_error(
                out["laguerre"], t, refs.get("heom", {}).get(case)),
            "err_mkct_red": _case_error(
                out["red"], t, refs.get("mkct", {}).get(case)),
            "err_mkct_lag": _case_error(
                out["laguerre"], t, refs.get("mkct", {}).get(case)),
        }
        report["cases"][case] = row
        curves[f"red_{case}"] = (t, out["red"])
        curves[f"lag_{case}"] = (t, out["laguerre"])

    outdir = f"./output/data/{prefix}"
    ensure_dir(outdir)
    if curves:
        save_group(curves, outdir, "cayley_red.npz",
                   identifier = "Cayley reconstruction", compress = True)
    ensure_dir("./output")
    with open("./output/cayley_report.json", "w") as f:
        json.dump(report, f, indent = 2)
    write_markdown(report)
    print(json.dumps(report, indent = 2))
    return 0


def write_markdown(report):
    lines = [
        "# Cayley reconstruction",
        "",
        f"prefix `{report['prefix']}`, method `{report['method']}`, "
        f"gamma = {report['gamma']:.6g}, convention {report['convention']}, "
        f"window [0, {report['tf']:g}]",
        "",
        "| case | proj | N | M | max abs mu | Pade cond | C0 red | C0 lag | "
        "err HEOM red | err HEOM lag | err MKCT red | err MKCT lag |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, r in report["cases"].items():
        def fmt(x):
            return "—" if x is None or not np.isfinite(x) else f"{x:.3e}"
        cond = "—" if r["pade_condition"] is None else f"{r['pade_condition']:.1e}"
        lines.append(
            f"| {case} | {r['projection']} | {r['n_moments']} | {r['M']} | "
            f"{r['mu_max']:.1e} | {cond} | "
            f"{r['C0_err_red']:.1e} | {r['C0_err_lag']:.1e} | "
            f"{fmt(r['err_heom_red'])} | {fmt(r['err_heom_lag'])} | "
            f"{fmt(r['err_mkct_red'])} | {fmt(r['err_mkct_lag'])} |")
    lines.append("")
    lines.append("Errors are the relative Frobenius error in percent over the "
                 "full correlation matrix, as in the Padé scan.")
    bad = [c for c, r in report["cases"].items()
           if any((r[k] is not None and np.isfinite(r[k]) and r[k] > 1e6)
                  for k in ("err_heom_red", "err_mkct_red"))]
    if bad:
        lines.append("")
        lines.append(
            "Cases " + ", ".join(bad) + " have catastrophic errors: the "
            "moment-to-resolvent route is exponentially ill conditioned on "
            "the spin-boson moment sequences (see the Padé condition column "
            "and the `max abs mu` magnitude).  This route is a diagnostic only; "
            "the direct Cayley engine (`-method cayley`) and the dressed "
            "hierarchy are the usable realizations.")
    with open("./output/cayley_report.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())

# %%
