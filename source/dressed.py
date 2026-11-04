#!/usr/bin/env python
"""Thermally dressed Cayley hierarchy for the quantum harmonic bath.

Builds the Hilbert-Schmidt orthonormal (Gaussian-dressed) hierarchy of a
Gauss-Legendre discretization of the Ohmic bath and reports, for a sequence of
truncation degrees ``K``,

- the direct propagation of the dressed generator,
- the Cayley moments and their reduced-generator reconstruction,
- the Laguerre reconstruction,

against HEOM (``corrmat_heom.npz``, quantum harmonic case) and against the
existing Pade MKCT (``corrmat_mkct.npz``).

The truncation must be converged in **both** the number of bath nodes and the
degree, as the source benchmark records: at fixed ``K``, refining the bath does
not converge.  The table therefore shows the degree scan at fixed ``N``; the
direct and reconstructed columns use the same hierarchy, so their difference is
the moment reconstruction alone, while the residual against HEOM contains the
bath-quadrature and degree errors.

The scalar path computes the ``sigma_x`` autocorrelation of the quantum
harmonic case (``-corrmat`` instead builds the full 4x4 basis correlation
matrix, in the ``reference.py`` convention and normalised to ``C(0) = I``, and
writes it as the ``cayley_dressed`` method for ``FIG0``).  The anharmonic and
classical cases are not Gaussian and are not supported by the dressed engine.

Writes ``output/data/<prefix>/corr_cayley_dressed.npz`` or
``corrmat_cayley_dressed.npz`` (``qhm``, ``t`` and ``y`` of the largest ``K``)
and ``output/dressed_report@<prefix>.{json,md}``.

Run from ``./source`` with the ``mkct`` environment active:

    python dressed.py -prefix A-base_line
    python dressed.py -prefix A-base_line -N 8 -K 4 -gamma 2
"""
# %%
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import ensure_dir, load_config, load_group, save_group
from pltools import parse_xlims
from qutils import Pauli, discretize, ohmic_J, spin_boson
from moment.dressed.dressed import build_dressed, cayley_moments, propagate
from mkct_cayley import (generator_from_reduced, jacobi_coeffs,
                         laguerre_reconstruct, tridiagonal)


# 1. The reference observable: the sigma_x autocorrelation of the basis matrix
def auto_corr(series, case: str = "qhm"):
    """``<sigma_x(t) sigma_x(0)>`` from a ``corrmat`` archive, normalised to 1."""
    if case not in series:
        return None
    t, C = series[case]
    curve = (C[:, 0, 0] - C[:, 0, 1] - C[:, 1, 0] + C[:, 1, 1]).real
    if abs(curve[0]) < 1e-14:
        return None
    return t, curve / curve[0]


def _resample(t, curve):
    if curve is None:
        return None
    if isinstance(curve, tuple):
        tc, yc = curve
        return (np.interp(t, tc, np.asarray(yc).real)
                + 1j * np.interp(t, tc, np.asarray(yc).imag))
    return np.asarray(curve)


def _compare(t, curve, ref):
    a, b = _resample(t, curve), _resample(t, ref)
    if a is None or b is None:
        return None
    scale = float(np.sqrt(np.mean(np.abs(b) ** 2)))
    if scale < 1e-30:
        return None
    return float(100.0 * np.sqrt(np.mean(np.abs(a - b) ** 2)) / scale)


def reduced_curve(mu, t, gamma: float):
    """Reduced-generator curve with a growth guard.

    The Jacobi coefficients of a *biorthogonal* moment sequence (``ell != b``)
    do not guarantee a contractive reduced Cayley operator, so the reduced
    generator may acquire eigenvalues with a positive real part.  When it does,
    the curve is discarded (``None``) and the growth exponent is reported.
    """
    M = mu.size // 2
    if M < 1:
        return None, np.nan
    T = tridiagonal(*jacobi_coeffs(mu, M)[:2])
    G = generator_from_reduced(T, gamma, convention = "U")
    growth = float(np.max(np.linalg.eigvals(G).real))
    if growth > 1e-8:
        return None, growth
    from mkct_cayley import reduced_dynamics
    return reduced_dynamics(mu, t, M = M, gamma = gamma), growth


def _rnorm(y):
    return float(np.sqrt(np.sum(np.abs(y) ** 2)))


def _corrmat_error(C, t, ref):
    """Relative Frobenius error (%) of a correlation matrix against ``ref``."""
    if ref is None:
        return None
    th, Cr = ref
    flat = np.asarray(Cr).reshape(len(th), -1)
    on_t = np.stack([np.interp(t, th, flat[:, k].real)
                     + 1j * np.interp(t, th, flat[:, k].imag)
                     for k in range(flat.shape[1])], axis = 1)
    den = _rnorm(on_t)
    return None if den == 0 else 100.0 * _rnorm(
        np.asarray(C).reshape(len(t), -1) - on_t) / den


def _continuum_dephasing(lam, wC, beta, eps, times):
    """Exact pure-dephasing ``C_xx(t)`` of the continuum Ohmic bath.

    ``Q(t) = (4/pi) int J(w)/w^2 coth(beta w/2) [1 - cos(w t)] dw``, because the
    library convention gives ``sum_j g_j^2 f = (1/pi) int J f``.
    """
    from scipy.integrate import quad

    def Q(ti):
        f = lambda w: (ohmic_J(w, lam, wC) / np.tanh(beta * w / 2)
                       * (1.0 - np.cos(w * ti)) / w ** 2)
        return (4.0 / np.pi) * quad(f, 0.0, 60.0 * wC, limit = 800,
                                    epsabs = 1e-12, epsrel = 1e-10)[0]
    return np.array([np.cos(eps * ti) * np.exp(-Q(ti)) for ti in times])


def _pop_at(t, C, t_end):
    """Thermal-population vector of ``C`` interpolated to ``t_end``."""
    from corrmat import observables
    obs = observables(C)["pop"].real
    return np.array([np.interp(t_end, t, obs[:, k]) for k in range(2)])


def _corrmat_main(args, params, t, Hs, V, omega, c, prefix):
    """The full basis correlation matrix of the dressed hierarchy (qhm)."""
    from corrmat import BASIS
    from moment.dressed.dressed import (build_dressed_matrix, corrmat_dressed,
                                        discrete_dephasing)

    ref = None
    path = f"./output/data/{prefix}/corrmat_heom.npz"
    if os.path.exists(path):
        ref = load_group(path)[0].get("qhm")
    # pure-dephasing reference: the discrete bath vs the exact continuum
    deph_ref = _continuum_dephasing(params["lambd"], params["wC"],
                                    params["beta"], params["epsilon"], t)
    deph_disc = discrete_dephasing(omega, c, params["beta"],
                                   params["epsilon"], t)
    report = {"prefix": prefix, "bath_nodes": int(args.N),
              "cutoff_factor": float(args.factor), "tf": float(t[-1]),
              "quadrature_error": float(np.max(np.abs(deph_disc - deph_ref))),
              "pop_final_ref": (list(_pop_at(*ref, t[-1])) if ref else None),
              "cases": {}}
    last = None
    for K in range(2, args.K + 1):
        H = build_dressed_matrix(omega, c, Hs, V, params["beta"], K)
        C = corrmat_dressed(H["G"], H["B"], H["E"], t, alpha = H["alpha"])
        report["cases"][str(K)] = {
            "K": int(K), "dimension": int(H["dim"]), "nnz": int(H["nnz"]),
            "alpha": float(np.real(H["alpha"])),
            "C0_err": float(np.max(np.abs(C[0] - np.eye(4)))),
            "max_abs": float(np.max(np.abs(C))),
            "err_heom": _corrmat_error(C, t, ref),
            "err_heom_4": _corrmat_error(C[t <= 4.0], t[t <= 4.0], ref),
            "pop_final": list(_pop_at(t, C, t[-1])),
        }
        last = C
    outdir = f"./output/data/{prefix}"
    save_group({"qhm": (t, last)}, outdir, "corrmat_cayley_dressed.npz",
               identifier = r"$\mathcal{C}(t)$",
               branch = BASIS, component = BASIS, compress = True)
    ensure_dir("./output")
    with open(f"./output/dressed_report@{prefix}.json", "w") as f:
        json.dump(report, f, indent = 2)
    _write_corrmat_markdown(report)
    print(json.dumps(report, indent = 2))
    return 0


def _write_corrmat_markdown(r):
    def f(x):
        return "—" if x is None or not np.isfinite(x) else f"{x:.3e}"

    lines = [
        "# Thermally dressed basis correlation matrix (qhm)",
        "",
        f"prefix `{r['prefix']}`, {r['bath_nodes']} bath nodes, cutoff "
        f"{r['cutoff_factor']:g} omega_C",
        "",
        "The dressed hierarchy is exact for the Gaussian bath; the residual "
        "against HEOM is dominated by the total-degree truncation (the "
        "discrete-bath pure-dephasing error is given separately).  Relative "
        "Frobenius error (%) over the full 4x4 matrix:",
        "",
        "| K | dim | alpha | C0 err | max abs C | vs HEOM | vs HEOM "
        "(t<=4) | pop(tf) |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for K, row in r["cases"].items():
        pop = row["pop_final"]
        lines.append(
            f"| {K} | {row['dimension']} | {row['alpha']:.3f} | "
            f"{row['C0_err']:.1e} | {row['max_abs']:.2f} | "
            f"{f(row['err_heom'])} | {f(row['err_heom_4'])} | "
            f"({pop[0]:.3f}, {pop[1]:.3f}) |")
    ref_pop = r.get("pop_final_ref")
    lines += [
        "",
        f"- discrete-bath pure-dephasing error vs the exact continuum (max "
        f"over the window): {r['quadrature_error']:.3e}; it is small at short "
        f"times and recoils at long times (N modes alias the continuum), while "
        f"the row errors above are dominated by the degree truncation;",
        "- HEOM population at the window end: "
        + ("—" if ref_pop is None else f"({ref_pop[0]:.3f}, {ref_pop[1]:.3f})")
        + "; a truncated hierarchy relaxes to a non-thermal stationary state,",
        "  so the long-time population is the clearest signature of the "
        "degree wall;",
        "- domain of validity measured on the two-mode model: "
        "2.4e-2 / 4.4e-3 / 7.9e-4 at K = 4 / 6 / 8 (`check_cayley.py --dressed`);",
        "- the anharmonic and classical cases are not Gaussian and are not "
        "covered; only `qhm` is written.",
    ]
    with open(f"./output/dressed_report@{r['prefix']}.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description = "Dressed Cayley hierarchy.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-N", type = int, default = 6, help = "bath quadrature nodes")
    ap.add_argument("-K", type = int, default = 4, help = "largest degree")
    ap.add_argument("-factor", type = float, default = 12.0,
                    help = "quadrature cutoff in units of omega_C")
    ap.add_argument("-gamma", type = float, default = 2.0,
                    help = "physical Cayley scale")
    ap.add_argument("-orders", type = int, default = 30,
                    help = "Cayley moments")
    ap.add_argument("-dt", type = float, default = 1e-2)
    ap.add_argument("-solver", type = str, default = "splu",
                    choices = ["splu", "gmres"])
    ap.add_argument("-corrmat", action = "store_true",
                    help = "build the full 4x4 basis correlation matrix "
                           "(qhm) and write corrmat_cayley_dressed.npz")
    args = ap.parse_args()

    prefix = args.prefix
    params = load_config(prefix)
    tf = parse_xlims(params["xlims"], reorder = True)[0][1]
    t = np.arange(0.0, tf + args.dt / 2, args.dt)

    # the library convention (nohalf = True): H_sys = eps sz + Delta sx, V = sz
    Hs = spin_boson(model = "LSBM", epsilon = params["epsilon"],
                    Delta = params["Delta"], nohalf = True)[0]
    V = Pauli("z")
    omega, c = discretize(lambda w: ohmic_J(w, params["lambd"], params["wC"]),
                          args.N, args.factor * params["wC"])

    if args.corrmat:
        return _corrmat_main(args, params, t, Hs, V, omega, c, prefix)

    refs = {}
    heom = f"./output/data/{prefix}/corrmat_heom.npz"
    if os.path.exists(heom):
        refs["heom"] = auto_corr(load_group(heom)[0])
    mkct = f"./output/data/{prefix}/corrmat_mkct.npz"
    if os.path.exists(mkct):
        refs["mkct"] = auto_corr(load_group(mkct)[0])

    report = {
        "prefix": prefix, "bath_nodes": int(args.N),
        "cutoff_factor": float(args.factor), "gamma": float(args.gamma),
        "orders": int(args.orders), "solver": args.solver,
        "tf": float(tf), "cases": {},
        "error_heom_mkct": _compare(t, refs.get("mkct"), refs.get("heom")),
    }
    curves = {}
    for K in range(2, args.K + 1):
        H = build_dressed(omega, c, Hs, V, params["beta"], K, obs = "x")
        direct = propagate(H["G"], H["b"], H["ell"], t).real
        mu, diag = cayley_moments(H["G"], H["b"], H["ell"], args.gamma,
                                  args.orders, solver = args.solver)
        lag = laguerre_reconstruct(mu, t, args.gamma).real
        red, growth = reduced_curve(mu, t, args.gamma)
        row = {
            "K": int(K), "dimension": int(H["dim"]), "nnz": int(H["nnz"]),
            "mustar_max": float(np.max(np.abs(mu))),
            "norm_defect": diag["norm_defect"],
            "residual": diag["residual"],
            "reduced_growth": growth,
            "err_heom": {
                "direct":   _compare(t, direct, refs.get("heom")),
                "reduced":  _compare(t, red, refs.get("heom")),
                "laguerre": _compare(t, lag, refs.get("heom")),
            },
            "err_mkct": {
                "direct":   _compare(t, direct, refs.get("mkct")),
                "reduced":  _compare(t, red, refs.get("mkct")),
                "laguerre": _compare(t, lag, refs.get("mkct")),
            },
            # reconstruction alone: against the direct propagation of the
            # same hierarchy
            "err_reconstruction": {
                "laguerre": _compare(t, lag, direct),
                "reduced":  _compare(t, red, direct),
            },
        }
        report["cases"][str(K)] = row
        curves[K] = (direct, lag, red)

    K = args.K
    direct, lag, red = curves[K]
    outdir = f"./output/data/{prefix}"
    ensure_dir(outdir)
    save_group({"qhm": (t, red if red is not None else lag)}, outdir,
               "corr_cayley_dressed.npz",
               identifier = r"$\langle\sigma_x(t)\sigma_x(0)\rangle$",
               compress = True)
    ensure_dir("./output")
    with open(f"./output/dressed_report@{prefix}.json", "w") as f:
        json.dump(report, f, indent = 2)
    write_markdown(report)
    print(json.dumps(report, indent = 2))
    return 0


def write_markdown(r):
    def f(x):
        return "—" if x is None or not np.isfinite(x) else f"{x:.2e}"

    lines = [
        "# Thermally dressed Cayley hierarchy",
        "",
        f"prefix `{r['prefix']}`, {r['bath_nodes']} bath nodes, cutoff "
        f"{r['cutoff_factor']:g} omega_C, gamma = {r['gamma']:g}, "
        f"{r['orders']} Cayley moments",
        "",
        "The truncation must be converged in both the bath resolution and the "
        "degree; the table is the degree scan at fixed resolution, and the "
        "columns share the same hierarchy (their difference is the moment "
        "reconstruction alone).  Relative error (%) of the sigma_x "
        "autocorrelation over the config window:",
        "",
        "| K | dim | max abs mu | norm defect | reconstruct Laguerre | "
        "vs HEOM direct | vs HEOM reduced | vs HEOM Laguerre | "
        "vs MKCT direct |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for K, row in r["cases"].items():
        lines.append(
            f"| {K} | {row['dimension']} | {row['mustar_max']:.2f} | "
            f"{row['norm_defect']:.1e} | "
            f"{f(row['err_reconstruction']['laguerre'])} | "
            f"{f(row['err_heom']['direct'])} | "
            f"{f(row['err_heom']['reduced'])} | "
            f"{f(row['err_heom']['laguerre'])} | "
            f"{f(row['err_mkct']['direct'])} |")
    lines += [
        "",
        f"- Pade MKCT against HEOM: {f(r['error_heom_mkct'])} %",
        "- a dash in the reduced column means the reduced generator of that "
        "biorthogonal moment sequence has a growing mode (reported as "
        "`reduced_growth` in the JSON) and the curve is discarded;",
        "- the dressed engine is exact for the Gaussian bath, but the anharmonic "
        "and classical branches are not Gaussian and are not implemented.",
    ]
    with open(f"./output/dressed_report@{r['prefix']}.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())

# %%
