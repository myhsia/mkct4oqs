# %%
"""MKCT driver: the basis correlation matrix when the matrix moments exist,
otherwise the scalar autocorrelation when only the scalar moments exist.

For each prefix the mode is chosen by ``resolve_mode``: the matrix GQME when
``moments.<method>.mat.npz`` holds any case (matrix, or both), otherwise the
scalar path when only ``moments.<method>.scl.npz`` holds any case.  With
neither, the mode falls back to matrix so the moment load raises naturally.
``-method`` selects the moment engine (default ``block_sp``); ``cdfit`` keeps the
default engine's moments and replaces the Pade kernel by the common-denominator
fraction of ``library/mkct_cdfit`` (one shared pole set for the whole matrix), which
is what ``cdfit.py`` drives.

Only the correlation matrix is stored (``corrmat_mkct.npz``, or
``corrmat_cdfit.npz`` for those workers, one ``(t, C)``
pair per case with ``C(0) = I``); the populations, coherences and
auto-/cross-correlations are contractions of ``C`` and are rebuilt by the
plotting and comparison scripts from ``library/corrmat.py``.  A scalar-only
prefix keeps its single autocorrelation in ``corr_mkct.npz``.
"""
# 1. Requirements
import numpy as np
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from mkct_pade.mkct_solver import MKCT_solver
from mkct_cdfit.baryfit import fraction_from_moments as bary_from_moments
from mkct_cdfit.solver import CDFConvolution
from corrmat import BASIS
from pltools import parse_xlims
from fsutils import load_config, save_group, load_moments, moments_filename


# 2. Common configurations
## 2.1 Solver settings: a shared time step and calculation-time factor, plus the
## per-projection engine kwargs.
DT = 1e-3
TF = 20
METHOD = "block_sp"    # moment engine read by default; -method overrides
## The moment engine whose archive the CF kernel consumes ('cf' is a kernel
## construction, not a moment engine).
CDFIT_MOMENTS = "block_sp"
## The moment archive the shared barycentric kernel consumes (also a kernel
## construction, not a moment engine).
BARY_MOMENTS = "block_sp"
##: Shallowest CF depth that still leaves a denominator degree to choose.
MIN_NMOM = 6
MATRIX_SOLVE = dict(conv_domain = "time", pade_backend = "scipy", rtol = 1e-8)
SCALAR_SOLVE = dict(conv_domain = "frequency")


def load_and_solve_cdfit(params, prefix, name, projection, tf, tfout, dt,
                      moments_method = CDFIT_MOMENTS, nmax = None):
    """Solve with the CF kernel: one common-denominator fraction for the kernel.

    The moments are the default engine's archive -- ``cf`` replaces the
    Pade per-element kernel, not the moment calculation -- and the march is the
    same ``MoriGQMESolver`` through ``mkct_cdfit.solver.CDFConvolution``.  The matrix
    projection is required: the fraction reconstructs the 4x4 kernel.

    ``nmax`` is the single CF parameter: consume the first ``nmax`` moments
    (default: the whole archive).  The denominator degree is chosen inside the
    family, so this is the only order knob.
    """
    if projection != "matrix":
        raise ValueError("the CF kernel reconstructs the matrix memory kernel "
                         "only; a scalar-only prefix has no CF path")
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(moments_method, projection))[name]
    if nmax is not None:
        nmax = int(nmax)
        if nmax < MIN_NMOM or nmax > moments.shape[0]:
            raise ValueError(f"-nmax must lie in [{MIN_NMOM}, "
                             f"{moments.shape[0]}] for {prefix}, got {nmax}")
        moments = moments[:nmax]
    solver = MKCT_solver.init(moments, rescale = params["scale"],
                              engine = CDFConvolution())
    return solver.solve_pade(
        tf = tf, tfout = tfout, dt = dt, kernel_order = 1,
        pade_order = solver.max_pade_order(1), conv_domain = "time",
        rtol = MATRIX_SOLVE["rtol"])


def load_and_solve_bary(params, prefix, name, projection, tf, tfout, dt,
                        moments_method = BARY_MOMENTS, nmax = None,
                        degree = None):
    """Solve with the shared barycentric kernel: one denominator for the matrix.

    Identical pipeline to :func:`load_and_solve_cdfit` -- same moments, same
    ``MoriGQMESolver`` march, same ``CDFConvolution`` -- but the shared denominator
    comes from ``mkct_cdfit.baryfit`` (vector AAA in barycentric form) instead of
    the fitted family.  The matrix projection is required: the fraction
    reconstructs the 4x4 kernel.
    """
    if projection != "matrix":
        raise ValueError("the barycentric kernel reconstructs the matrix memory "
                         "kernel only; a scalar-only prefix has no bary path")
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(moments_method, projection))[name]
    if nmax is not None:
        nmax = int(nmax)
        if nmax < MIN_NMOM or nmax > moments.shape[0]:
            raise ValueError(f"-nmax must lie in [{MIN_NMOM}, "
                             f"{moments.shape[0]}] for {prefix}, got {nmax}")
        moments = moments[:nmax]
    scale = params["scale"]
    fraction = bary_from_moments(moments, rescale = scale,
                                 tau_ref = tfout / scale, degree = degree)
    solver = MKCT_solver.init(moments, rescale = scale,
                              engine = CDFConvolution(fraction))
    return solver.solve_pade(
        tf = tf, tfout = tfout, dt = dt, kernel_order = 1,
        pade_order = solver.max_pade_order(1), conv_domain = "time",
        rtol = MATRIX_SOLVE["rtol"])


def load_and_solve(params, prefix, name, projection, tf, tfout, dt, method,
                   **solve_kwargs):
    """Load the ``projection`` moments for ``name`` and solve the MKCT GQME.

    ``tf`` is the calculation end (the solver runs through it so the result can
    settle) and ``tfout`` the output end; both are handed to ``solve_pade``,
    whose engine truncates the returned ``(t, C)`` to ``t <= tfout``.
    """
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename(method, projection))[name]
    solver = MKCT_solver.init(moments, rescale = params["scale"])
    t, C = solver.solve_pade(
        tf           = tf,
        tfout        = tfout,
        dt           = dt,
        kernel_order = 1,
        pade_order   = (params["Pade_m"], params["Pade_n"]),
        **solve_kwargs,
    )
    return t, C


def cases_present(prefix: str, moments_method: str = METHOD,
                  projection: str = "matrix") -> set:
    """The case names an archive actually holds.

    The four cases are not always present: the verification config ships only
    ``qhm`` with symbolic moments, so a driver that iterates the full run list
    raises ``KeyError`` on the second case.  Filter the list through this.
    """
    path = ("./output/data/" + prefix + "/" +
            moments_filename(moments_method, projection))
    if not os.path.exists(path):
        return set()
    with np.load(path) as f:
        return set(f.files)


def resolve_mode(prefix: str, cases, method: str = METHOD) -> str:
    """Return ``"matrix"`` if any matrix moments exist, else ``"scalar"``.

    Both projections of ``method`` live in ``moments.<method>.mat.npz`` /
    ``moments.<method>.scl.npz`` keyed by case.  With neither projection
    present, return ``"matrix"`` so the moment load raises ``FileNotFoundError``.
    """
    dirname = "./output/data/" + prefix
    for projection in ("matrix", "scalar"):
        path = dirname + "/" + moments_filename(method, projection)
        if os.path.exists(path):
            with np.load(path) as f:
                if any(c in f.files for c in cases):
                    return projection
    return "matrix"


def run(prefix: str, names: list, params: dict, T: float, projection: str,
        method: str = METHOD, moments_method: str = CDFIT_MOMENTS, nmax = None):
    """Solve each case and save its correlation archive.

    The matrix projection writes ``corrmat_mkct.npz``: one ``(t, C)`` pair per
    case under the case name, with ``C`` the ``(nt, 4, 4)`` basis correlation
    matrix in the ``basis_list`` order and its two axes labelled by ``BASIS``.
    The scalar projection writes its autocorrelation in ``corr_mkct.npz``.
    """
    solve = MATRIX_SOLVE if projection == "matrix" else SCALAR_SOLVE
    tag = method if method in ("cdfit", "bary") else "mkct"
    corr, cmat = {}, {}
    for name in names:
        if method == "cdfit":
            t, C = load_and_solve_cdfit(params, prefix, name, projection,
                                     TF * T, T, DT, moments_method, nmax)
        elif method == "bary":
            t, C = load_and_solve_bary(params, prefix, name, projection,
                                       TF * T, T, DT, moments_method, nmax)
        else:
            t, C = load_and_solve(params, prefix, name, projection,
                                  TF * T, T, DT, method, **solve)
        if projection == "matrix":
            cmat[name] = (t, C)
        else:
            corr[name] = (t, C)
    d = "./output/data/" + prefix
    if projection == "matrix":
        save_group(cmat, d, f"corrmat_{tag}.npz",
                   identifier = r"$\mathcal{C}(t)$",
                   branch = BASIS, component = BASIS, compress = True)
    else:
        save_group(corr, d, f"corr_{tag}.npz", identifier = "⟨μ(t)μ(0)⟩",
                   compress = True)


def main(prefix: str, variants: np.array, method: str = METHOD,
         moments_method: str = CDFIT_MOMENTS, nmax = None):
    names  = list(variants)
    params = load_config(prefix)
    T      = parse_xlims(params["xlims"], reorder = True)[0][1]
    mode_method = moments_method if method in ("cdfit", "bary") else method
    run(prefix, names, params, T, resolve_mode(prefix, names, mode_method),
        method, moments_method, nmax)


# Define the running demo list
VARIANTS = {
    "qhm": ("C3", "-", 1.5, 1.0),
    "qah": ("C0", ":", 1.5, 1.0),
    "chm": ("C4", "-", 1.8, 0.5),
    "cah": ("C2", ":", 1.8, 0.5),
}
RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-strong_tunneling",
    "E-fast_bath",
    "F-slow_bath",
    "G-lowT",
    "H-highT",
    "I-weak_coupling",
    "J-strong_coupling",
    "K-linear_quad",
]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "MKCT solver.")
    ap.add_argument("-method", type = str, default = METHOD,
                    choices = ["symbolic", "block_sp", "cdfit",
                               "bary"],
                    help = "moment engine to read, 'cdfit' for the "
                           "common-denominator kernel or 'bary' for the shared "
                           "barycentric one (default: %(default)s)")
    ap.add_argument("-prefix", type = str, default = None,
                    help = "run a single config (default: the whole RUNLIST)")
    ap.add_argument("-moments", type = str, default = CDFIT_MOMENTS,
                    choices = ["symbolic", "block_sp"],
                    help = "moment archive the CF kernel reads "
                           "(default: %(default)s)")
    ap.add_argument("-nmax", type = int, default = None,
                    help = "CF depth: consume the first N moments "
                           "(default: the whole archive)")
    args = ap.parse_args()
    for prefix in ([args.prefix] if args.prefix else RUNLIST):
        main(prefix = prefix, variants = VARIANTS, method = args.method,
             moments_method = args.moments, nmax = args.nmax)

# %%
