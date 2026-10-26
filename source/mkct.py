# %%
"""MKCT driver: the basis correlation matrix when the matrix moments exist,
otherwise the scalar autocorrelation when only the scalar moments exist.

For each prefix the mode is chosen by ``resolve_mode``: the matrix GQME when
``moments.<method>.mat.npz`` holds any case (matrix, or both), otherwise the
scalar path when only ``moments.<method>.scl.npz`` holds any case.  With
neither, the mode falls back to matrix so the moment load raises naturally.
``-method`` selects the moment engine (default ``block_sp``).

Only the correlation matrix is stored (``corrmat_mkct.npz``, one ``(t, C)``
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
from corrmat import BASIS
from pltools import parse_xlims
from fsutils import load_config, save_group, load_moments, moments_filename


# 2. Common configurations
## 2.1 Solver settings: a shared time step and calculation-time factor, plus the
## per-projection engine kwargs.
DT = 1e-3
TF = 20
METHOD = "block_sp"    # moment engine read by default; -method overrides
MATRIX_SOLVE = dict(conv_domain = "time", pade_backend = "scipy", rtol = 1e-8)
SCALAR_SOLVE = dict(conv_domain = "frequency")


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
        method: str = METHOD):
    """Solve each case and save its correlation archive.

    The matrix projection writes ``corrmat_mkct.npz``: one ``(t, C)`` pair per
    case under the case name, with ``C`` the ``(nt, 4, 4)`` basis correlation
    matrix in the ``basis_list`` order and its two axes labelled by ``BASIS``.
    The scalar projection writes its autocorrelation in ``corr_mkct.npz``.
    """
    solve = MATRIX_SOLVE if projection == "matrix" else SCALAR_SOLVE
    corr, cmat = {}, {}
    for name in names:
        t, C = load_and_solve(params, prefix, name, projection,
                              TF * T, T, DT, method, **solve)
        if projection == "matrix":
            cmat[name] = (t, C)
        else:
            corr[name] = (t, C)
    d = "./output/data/" + prefix
    if projection == "matrix":
        save_group(cmat, d, "corrmat_mkct.npz",
                   identifier = r"$\mathcal{C}(t)$",
                   branch = BASIS, component = BASIS, compress = True)
    else:
        save_group(corr, d, "corr_mkct.npz", identifier = "⟨μ(t)μ(0)⟩",
                   compress = True)


def main(prefix: str, variants: np.array, method: str = METHOD):
    names  = list(variants)
    params = load_config(prefix)
    T      = parse_xlims(params["xlims"], reorder = True)[0][1]
    run(prefix, names, params, T, resolve_mode(prefix, names, method), method)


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
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    args = ap.parse_args()
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS, method = args.method)

# %%
