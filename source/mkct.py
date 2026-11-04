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
import os, sys, argparse, json
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from mkct_pade.mkct_solver import MKCT_solver
from mkct_cayley import (laguerre_reconstruct, prepend_unit,
                         reduced_dynamics)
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


def load_cayley_meta(prefix: str) -> dict:
    """The ``cayley_meta.json`` diagnostics of a prefix (empty if absent)."""
    path = "./output/data/" + prefix + "/cayley_meta.json"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_and_solve_cayley(params, prefix, name, projection, tfout, dt):
    """Reconstruct the correlation from the Cayley moments of ``name``.

    The Cayley moments are scale invariant (the shift scales with the
    generator), so the physical ``gamma`` and the stored moments are used
    without any rescaling.  The primary route is the reduced generator
    (``G_M = gamma (T_M + I)(T_M - I)^{-1}``).  The Jacobi coefficients of a
    biorthogonal moment sequence do not guarantee a contractive reduced
    operator, so when ``G_M`` has a growing mode the Laguerre reconstruction is
    used instead; the route is logged.
    """
    moments = load_moments("./output/data/" + prefix + "/" +
                           moments_filename("cayley", projection))[name]
    meta = load_cayley_meta(prefix)
    gamma = float(meta.get("gamma_physical", params.get("Cayley_gamma", 1.0)))
    convention = str(meta.get("convention", "U"))
    t = np.arange(0.0, tfout + dt / 2, dt)
    mu = prepend_unit(moments)
    if convention == "W":
        mu = mu * np.array([(-1) ** n for n in range(mu.shape[0])]
                           ).reshape((-1,) + (1,) * (mu.ndim - 1))

    route = "reduced"
    growth = _reduced_growth(mu, gamma)
    if growth is not None and growth > 1e-8:
        route = "laguerre"
    if route == "reduced":
        C = reduced_dynamics(mu, t, gamma = gamma, convention = "U")
    else:
        C = laguerre_reconstruct(mu, t, gamma)
    print(f"  cayley {name}: route={route}, reduced growth={growth}")
    return t, C


def _reduced_growth(mu, gamma):
    """``max Re eig(G_M)`` of the reduced Cayley generator(s).

    For the operator basis the reduced generator is built per matrix element;
    the largest real part over all elements is returned (``nan`` if none can be
    built).
    """
    from mkct_cayley import (generator_from_reduced, jacobi_coeffs,
                             reduced_representation, tridiagonal)

    mu = np.asarray(mu, dtype = np.complex128)
    if mu.ndim == 1:
        M = mu.size // 2
        if M < 1:
            return None
        T = tridiagonal(*jacobi_coeffs(mu, M)[:2])
        G = generator_from_reduced(T, gamma, convention = "U")
        return float(np.max(np.linalg.eigvals(G).real))
    rep = reduced_representation(mu, gamma = gamma, convention = "U")
    growth = [float(np.max(np.linalg.eigvals(r["G"]).real))
              for r in rep.ravel() if r is not None]
    return max(growth) if growth else None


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
    tag = "cayley" if method == "cayley" else "mkct"
    corr, cmat = {}, {}
    for name in names:
        if method == "cayley":
            t, C = load_and_solve_cayley(params, prefix, name, projection,
                                         T, DT)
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
                    choices = ["symbolic", "block_sp", "cayley"],
                    help = "moment engine to read (default: %(default)s)")
    ap.add_argument("-prefix", type = str, default = None,
                    help = "run a single config (default: the whole RUNLIST)")
    args = ap.parse_args()
    for prefix in ([args.prefix] if args.prefix else RUNLIST):
        main(prefix = prefix, variants = VARIANTS, method = args.method)

# %%
